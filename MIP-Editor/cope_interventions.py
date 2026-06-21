from collections import defaultdict

import torch

from utils import ffn_at_layer, get_language_model_num_layers, get_vision_model_num_layers, vb_at_layer


class PathIntervention:
    def __init__(
        self,
        model,
        candidates,
        mode="zero",
        alpha=0.0,
        token_policy="first",
    ):
        self.model = model
        self.candidates = candidates
        self.mode = mode
        self.alpha = alpha
        self.token_policy = token_policy
        self.hooks = []

        if self.mode not in ("zero", "dampen"):
            raise ValueError(f"Unsupported intervention mode: {self.mode}")
        if self.token_policy not in ("first", "all", "answer_tokens"):
            raise ValueError(f"Unsupported token policy: {self.token_policy}")

    def __enter__(self):
        by_layer = self._group_candidates_by_layer()
        for (modality, layer), neuron_ids in by_layer.items():
            module = self._module_for(modality, layer)
            hook = module.register_forward_pre_hook(
                lambda module, inputs, neuron_ids=neuron_ids: self._hook_fn(inputs, neuron_ids)
            )
            self.hooks.append(hook)
        return self

    def __exit__(self, *args):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def _group_candidates_by_layer(self):
        by_layer = defaultdict(set)
        for candidate in self.candidates:
            modality = _candidate_value(candidate, "modality")
            layer = int(_candidate_value(candidate, "layer"))
            neuron_ids = _candidate_value(candidate, "neuron_ids")
            by_layer[(modality, layer)].update(int(neuron_id) for neuron_id in neuron_ids)
        return {
            key: sorted(neuron_ids)
            for key, neuron_ids in by_layer.items()
            if len(neuron_ids) > 0
        }

    def _module_for(self, modality, layer):
        if modality == "text":
            if layer < 0 or layer >= get_language_model_num_layers(self.model):
                raise IndexError(f"Text layer {layer} is out of range")
            return ffn_at_layer(self.model, layer).down_proj

        if modality == "visual":
            if layer < 0 or layer >= get_vision_model_num_layers(self.model):
                raise IndexError(f"Visual layer {layer} is out of range")
            visual_block = self._visual_block_at(layer)
            if hasattr(visual_block, "down_proj"):
                return visual_block.down_proj
            if hasattr(visual_block, "fc2"):
                return visual_block.fc2
            raise AttributeError(f"Could not find visual output projection for layer {layer}")

        raise ValueError(f"Unsupported candidate modality: {modality}")

    def _visual_block_at(self, layer):
        try:
            return vb_at_layer(self.model, layer)
        except Exception:
            pass
        if hasattr(self.model, "model") and hasattr(self.model.model, "visual"):
            return self.model.model.visual.blocks[layer].mlp
        if hasattr(self.model, "visual"):
            return self.model.visual.blocks[layer].mlp
        if hasattr(self.model, "vision_tower"):
            return self.model.vision_tower.vision_model.encoder.layers[layer].mlp
        raise AttributeError("Could not locate visual blocks on model")

    def _hook_fn(self, inputs, neuron_ids):
        if not inputs:
            return inputs
        activation = inputs[0]
        if not torch.is_tensor(activation):
            return inputs
        updated_activation = self._apply_intervention(activation, neuron_ids)
        return (updated_activation, *inputs[1:])

    def _apply_intervention(self, activation, neuron_ids):
        if len(neuron_ids) == 0:
            return activation

        updated = activation.clone()
        indices = torch.tensor(neuron_ids, dtype=torch.long, device=updated.device)
        policy = "all" if self.token_policy == "answer_tokens" else self.token_policy

        if updated.dim() == 3:
            if policy == "first":
                target = updated[:, 0, indices]
                updated[:, 0, indices] = self._intervene_values(target)
            else:
                target = updated.index_select(-1, indices)
                updated[..., indices] = self._intervene_values(target)
        elif updated.dim() == 2:
            if policy == "first":
                target = updated[0, indices]
                updated[0, indices] = self._intervene_values(target)
            else:
                target = updated[:, indices]
                updated[:, indices] = self._intervene_values(target)
        elif updated.dim() == 1:
            target = updated[indices]
            updated[indices] = self._intervene_values(target)
        else:
            target = updated.index_select(-1, indices)
            updated[..., indices] = self._intervene_values(target)

        return updated

    def _intervene_values(self, values):
        if self.mode == "zero":
            return torch.zeros_like(values)
        if self.mode == "dampen":
            return values * self.alpha
        raise ValueError(f"Unsupported intervention mode: {self.mode}")


def _candidate_value(candidate, field):
    if isinstance(candidate, dict):
        return candidate[field]
    return getattr(candidate, field)
