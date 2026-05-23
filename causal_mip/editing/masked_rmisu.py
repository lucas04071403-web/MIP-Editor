from __future__ import annotations

import json
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from transformers import get_scheduler

from causal_mip.interventions.hooks import get_module
from causal_mip.path_localization.path_schema import CandidatePath
from partial_linear import PartialLinear


@dataclass
class PathNeuronMask:
    module: str
    layer: int | None = None
    module_kind: str = "llm"
    forget_neurons: set[int] = field(default_factory=set)
    shared_neurons: set[int] = field(default_factory=set)
    retain_neurons: set[int] = field(default_factory=set)
    forget_path_ids: set[str] = field(default_factory=set)
    shared_path_ids: set[str] = field(default_factory=set)
    retain_path_ids: set[str] = field(default_factory=set)
    unlearn_weights: dict[int, float] = field(default_factory=dict)
    preserve_weights: dict[int, float] = field(default_factory=dict)

    @property
    def editable_neurons(self) -> set[int]:
        return set(self.forget_neurons) - set(self.shared_neurons) - set(self.retain_neurons)

    @property
    def preserve_neurons(self) -> set[int]:
        return (
            set(self.forget_neurons)
            | set(self.shared_neurons)
            | set(self.retain_neurons)
            | set(self.preserve_weights)
        )

    def unlearn_weight_for(self, neuron: int) -> float:
        if self.unlearn_weights:
            return float(self.unlearn_weights.get(int(neuron), 0.0))
        return 1.0 if int(neuron) in self.editable_neurons else 0.0

    def preserve_weight_for(self, neuron: int) -> float:
        if self.preserve_weights:
            return float(self.preserve_weights.get(int(neuron), 0.0))
        return 1.0 if int(neuron) in self.preserve_neurons else 0.0

    def to_summary(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "layer": self.layer,
            "module_kind": self.module_kind,
            "num_forget_neurons": len(self.forget_neurons),
            "num_shared_neurons": len(self.shared_neurons),
            "num_retain_neurons": len(self.retain_neurons),
            "num_editable_neurons": len(self.editable_neurons),
            "num_preserve_neurons": len(self.preserve_neurons),
            "forget_path_ids": sorted(self.forget_path_ids),
            "shared_path_ids": sorted(self.shared_path_ids),
            "retain_path_ids": sorted(self.retain_path_ids),
            "unlearn_weights": {str(key): value for key, value in sorted(self.unlearn_weights.items())},
            "preserve_weights": {str(key): value for key, value in sorted(self.preserve_weights.items())},
        }


@dataclass
class MaskedRMisUConfig:
    candidate_paths_path: str
    p_forget_path: str
    weighted_paths_path: str | None = None
    use_weighted_mask: bool = False
    p_shared_path: str | None = None
    p_retain_path: str | None = None
    alpha: float = 2.0
    beta: float = 0.5
    llm_beta: float | None = None
    vision_beta: float = 0.05
    vision_unlearn_mode: str = "dampen"
    vision_damp_factor: float = 0.2
    shared_alpha: float = 2.0
    forget_ce_alpha: float = 0.0
    forget_name_ce_alpha: float = 0.1
    forget_name_margin_alpha: float = 0.0
    forget_name_margin: float = 1.0
    forget_non_name_kl_alpha: float = 0.0
    npo_alpha: float = 0.0
    npo_beta: float = 0.1
    npo_generic_answer: str = "The image shows a person, but I cannot identify them."
    npo_mode: str = "token_replace"
    unlearn_target_mode: str = "random"
    retain_kl_alpha: float = 1.0
    retain_ce_alpha: float = 0.1
    kl_temperature: float = 1.0
    steering_coeff: float = 6.5
    coeffs: float = 1.0
    learning_rate: float = 1e-5
    epochs: int = 1
    tokenizer: Any | None = None
    processor: Any | None = None
    use_shared_preserve: bool = True
    use_retain_preserve: bool = True
    output_path: str | None = None
    checkpoint_dir: str | None = None
    save: bool = True
    max_steps: int | None = None
    editable_module_kinds: tuple[str, ...] | None = None
    intermediate_checkpoint_interval: int | None = None
    intermediate_checkpoint_root: str | None = None


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_step6_path_ids(path: str | None) -> set[str]:
    if path is None:
        return set()
    return {record["path_id"] for record in _read_jsonl(path) if record.get("path_id") is not None}


def load_weighted_path_records(path: str | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    return {
        record["path_id"]: record
        for record in _read_jsonl(path)
        if record.get("path_id") is not None
    }


def _normalize_module_kinds(module_kinds: Iterable[str] | str | None) -> set[str] | None:
    if module_kinds is None:
        return None
    if isinstance(module_kinds, str):
        items = [item.strip() for item in module_kinds.split(",")]
    else:
        items = [str(item).strip() for item in module_kinds]
    normalized = {item for item in items if item}
    if not normalized or "all" in normalized:
        return None
    allowed = {"llm", "vision"}
    unknown = sorted(normalized - allowed)
    if unknown:
        raise ValueError(f"Unsupported editable module kinds: {unknown}")
    return normalized


def load_candidate_paths_by_id(path: str) -> dict[str, CandidatePath]:
    candidates: dict[str, CandidatePath] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                candidate = CandidatePath.from_dict(json.loads(line))
                candidates[candidate.path_id] = candidate
    return candidates


def _is_patchable_llm_down_proj(module_name: str) -> bool:
    allowed_prefixes = (
        "model.language_model.layers.",
        "base_model.model.language_model.layers.",
        "language_model.layers.",
        "model.layers.",
    )
    return module_name.startswith(allowed_prefixes) and module_name.endswith(".mlp.down_proj")


def _is_patchable_vision_down_proj(module_name: str) -> bool:
    allowed_prefixes = (
        "model.visual.blocks.",
        "base_model.model.visual.blocks.",
        "visual.blocks.",
    )
    return module_name.startswith(allowed_prefixes) and module_name.endswith(".mlp.down_proj")


def _patchable_down_proj_kind(module_name: str) -> str | None:
    if _is_patchable_llm_down_proj(module_name):
        return "llm"
    if _is_patchable_vision_down_proj(module_name):
        return "vision"
    return None


def build_path_neuron_masks(
    candidate_paths_path: str,
    p_forget_path: str,
    p_shared_path: str | None = None,
    p_retain_path: str | None = None,
    strict: bool = False,
    editable_module_kinds: Iterable[str] | str | None = None,
    weighted_paths_path: str | None = None,
    use_weighted_mask: bool = False,
) -> dict[str, PathNeuronMask]:
    candidates = load_candidate_paths_by_id(candidate_paths_path)
    weighted_records = load_weighted_path_records(weighted_paths_path) if use_weighted_mask else {}
    selected_forget_ids = load_step6_path_ids(p_forget_path)
    forget_ids = (
        {
            path_id
            for path_id, record in weighted_records.items()
            if float(record.get("editable_score", 0.0)) > 0.0 and float(record.get("forget_weight", 0.0)) > 0.0
            and (not selected_forget_ids or path_id in selected_forget_ids)
        }
        if weighted_records
        else selected_forget_ids
    )
    shared_ids = load_step6_path_ids(p_shared_path)
    retain_ids = load_step6_path_ids(p_retain_path)
    preserve_weight_ids = {
        path_id
        for path_id, record in weighted_records.items()
        if float(record.get("preserve_weight", 0.0)) > 0.0
    }
    editable_kinds = _normalize_module_kinds(editable_module_kinds)
    masks: dict[str, PathNeuronMask] = {}
    missing_ids = sorted((forget_ids | shared_ids | retain_ids | preserve_weight_ids) - set(candidates))
    if missing_ids and strict:
        raise KeyError(f"Step 6 path ids not found in candidate paths: {missing_ids[:10]}")

    def ensure_mask(module: str, layer: int | None, module_kind: str) -> PathNeuronMask:
        if module not in masks:
            masks[module] = PathNeuronMask(module=module, layer=layer, module_kind=module_kind)
        return masks[module]

    for path_id in sorted(forget_ids):
        candidate = candidates.get(path_id)
        if candidate is None:
            continue
        weighted_record = weighted_records.get(path_id, {})
        forget_weight = float(weighted_record.get("forget_weight", 1.0))
        editable_score = float(weighted_record.get("editable_score", forget_weight))
        for node in candidate.nodes:
            module_kind = _patchable_down_proj_kind(node.module)
            if module_kind is None:
                continue
            if editable_kinds is not None and module_kind not in editable_kinds:
                continue
            mask = ensure_mask(node.module, node.layer, module_kind)
            mask.forget_neurons.add(int(node.neuron))
            mask.forget_path_ids.add(path_id)
            if use_weighted_mask:
                current = mask.unlearn_weights.get(int(node.neuron), 0.0)
                mask.unlearn_weights[int(node.neuron)] = max(current, max(0.0, editable_score, forget_weight))

    for path_id in sorted(preserve_weight_ids):
        candidate = candidates.get(path_id)
        if candidate is None:
            continue
        weighted_record = weighted_records.get(path_id, {})
        preserve_weight = float(weighted_record.get("preserve_weight", 0.0))
        for node in candidate.nodes:
            module_kind = _patchable_down_proj_kind(node.module)
            if module_kind is None:
                continue
            if editable_kinds is not None and module_kind not in editable_kinds:
                continue
            mask = ensure_mask(node.module, node.layer, module_kind)
            current = mask.preserve_weights.get(int(node.neuron), 0.0)
            mask.preserve_weights[int(node.neuron)] = max(current, max(0.0, preserve_weight))

    for path_id in sorted(shared_ids):
        candidate = candidates.get(path_id)
        if candidate is None:
            continue
        for node in candidate.nodes:
            module_kind = _patchable_down_proj_kind(node.module)
            if module_kind is None:
                continue
            if editable_kinds is not None and module_kind not in editable_kinds:
                continue
            mask = ensure_mask(node.module, node.layer, module_kind)
            mask.shared_neurons.add(int(node.neuron))
            mask.shared_path_ids.add(path_id)
            if use_weighted_mask:
                current = mask.preserve_weights.get(int(node.neuron), 0.0)
                mask.preserve_weights[int(node.neuron)] = max(current, 1.0)

    for path_id in sorted(retain_ids):
        candidate = candidates.get(path_id)
        if candidate is None:
            continue
        for node in candidate.nodes:
            module_kind = _patchable_down_proj_kind(node.module)
            if module_kind is None:
                continue
            if editable_kinds is not None and module_kind not in editable_kinds:
                continue
            mask = ensure_mask(node.module, node.layer, module_kind)
            mask.retain_neurons.add(int(node.neuron))
            mask.retain_path_ids.add(path_id)
            if use_weighted_mask:
                current = mask.preserve_weights.get(int(node.neuron), 0.0)
                mask.preserve_weights[int(node.neuron)] = max(current, 1.0)

    return masks


def _parent_module_name(module_name: str) -> str:
    suffix = ".down_proj"
    if not module_name.endswith(suffix):
        raise ValueError(f"Expected down_proj module, got: {module_name}")
    return module_name[: -len(suffix)]


def _replace_child_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parent_name, child_name = dotted_name.rsplit(".", 1)
    parent = get_module(root, parent_name)
    setattr(parent, child_name, new_module)


def _wrap_linear_with_partial(linear: nn.Module, trainable_cols: list[int]) -> PartialLinear:
    if isinstance(linear, PartialLinear):
        linear = linear.merge_to_linear()
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"Expected nn.Linear or PartialLinear, got {type(linear)}")
    if not trainable_cols:
        raise ValueError("trainable_cols must not be empty")
    max_col = max(trainable_cols)
    if max_col >= linear.out_features:
        raise IndexError(
            f"Trainable neuron index {max_col} is out of range for linear out_features={linear.out_features}"
        )
    return PartialLinear(linear, trainable_cols=trainable_cols)


def apply_masked_rmisu_parameter_mask(
    model: nn.Module,
    masks: dict[str, PathNeuronMask],
    strict: bool = False,
) -> dict[str, Any]:
    model.requires_grad_(False)
    summary = {
        "num_modules": 0,
        "num_editable_neurons": 0,
        "modules": [],
        "skipped_modules": [],
    }

    for down_proj_name, mask in sorted(masks.items()):
        editable = sorted(mask.editable_neurons)
        if not editable:
            summary["skipped_modules"].append(
                {"module": down_proj_name, "reason": "no_editable_neurons"}
            )
            continue
        mlp_name = _parent_module_name(down_proj_name)
        try:
            mlp = get_module(model, mlp_name)
        except KeyError:
            if strict:
                raise
            summary["skipped_modules"].append(
                {"module": down_proj_name, "reason": "module_not_found"}
            )
            continue

        for proj_name in ("up_proj", "gate_proj"):
            if not hasattr(mlp, proj_name):
                if strict:
                    raise KeyError(f"{mlp_name}.{proj_name} not found")
                continue
            wrapped = _wrap_linear_with_partial(getattr(mlp, proj_name), editable)
            _replace_child_module(model, f"{mlp_name}.{proj_name}", wrapped)

        summary["num_modules"] += 1
        summary["num_editable_neurons"] += len(editable)
        summary["modules"].append(
            {
                **mask.to_summary(),
                "editable_neurons": editable,
            }
        )

    return summary


def merge_partial_linear_modules(model: nn.Module) -> int:
    merged = 0

    def visit(module: nn.Module) -> None:
        nonlocal merged
        for child_name, child in list(module.named_children()):
            if isinstance(child, PartialLinear):
                setattr(module, child_name, child.merge_to_linear())
                merged += 1
            else:
                visit(child)

    visit(model)
    return merged


def merged_partial_linear_state_dict(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    partials = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, PartialLinear)
    }
    if not partials:
        return OrderedDict(model.state_dict())

    skip_prefixes = tuple(
        prefix
        for name in partials
        for prefix in (
            f"{name}.original_linear.",
            f"{name}.trainable_linear.",
        )
    )
    merged_state: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in model.state_dict().items():
        if not key.startswith(skip_prefixes):
            merged_state[key] = value

    for name, module in partials.items():
        with torch.no_grad():
            weight = module.original_linear.weight.detach().clone()
            weight[module.trainable_cols, :] = module.trainable_linear.weight.detach()
            merged_state[f"{name}.weight"] = weight
            if module.original_linear.bias is not None:
                merged_state[f"{name}.bias"] = module.original_linear.bias.detach().clone()
    return merged_state


class DownProjInputTracer:
    def __init__(
        self,
        model: nn.Module,
        masks: dict[str, PathNeuronMask],
        neuron_kind: str = "editable",
        detach: bool = False,
    ):
        self.model = model
        self.masks = masks
        self.neuron_kind = neuron_kind
        self.detach = detach
        self.handles = []
        self.activations: dict[str, torch.Tensor] = {}

    @staticmethod
    def neurons_for_mask(mask: PathNeuronMask, neuron_kind: str) -> list[int]:
        if neuron_kind == "editable":
            return sorted(mask.editable_neurons)
        if neuron_kind == "shared":
            return sorted(mask.shared_neurons)
        if neuron_kind == "retain":
            return sorted(mask.retain_neurons)
        if neuron_kind == "preserve":
            return sorted(mask.preserve_neurons)
        raise ValueError(f"Unsupported neuron_kind: {neuron_kind}")

    def __enter__(self):
        for module_name, mask in sorted(self.masks.items()):
            neurons = self.neurons_for_mask(mask, self.neuron_kind)
            if not neurons:
                continue
            module = get_module(self.model, module_name)

            def hook(current_module, inputs, module_name=module_name, neurons=neurons):
                tensor = inputs[0] if isinstance(inputs, tuple) else inputs
                selected = tensor[..., neurons]
                if self.detach:
                    selected = selected.detach()
                self.activations[module_name] = selected
                return None

            self.handles.append(module.register_forward_pre_hook(hook))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return None


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _batch_item_list(batch) -> list[dict[str, Any]]:
    if isinstance(batch, (list, tuple)) and batch:
        maybe_items = batch[-1]
        if isinstance(maybe_items, list):
            return maybe_items
    return []


def _prepare_batch_inputs(model: nn.Module, batch) -> dict[str, torch.Tensor | None]:
    device = _model_device(model)
    arch = getattr(model.config, "architectures", [""])[0]
    if "Qwen" in arch:
        return {
            "input_ids": batch[0].to(device),
            "attention_mask": batch[1].to(device),
            "pixel_values": batch[2].to(device) if batch[2] is not None else None,
            "image_grid_thw": batch[3].to(device) if batch[3] is not None else None,
            "labels": batch[4].to(device),
        }
    if "Llava" in arch:
        return {
            "input_ids": batch[0].to(device),
            "attention_mask": batch[1].to(device),
            "pixel_values": batch[2].to(device),
            "labels": batch[3].to(device),
        }
    if "Gemma" in arch:
        inputs = batch[0]
        return {
            "input_ids": inputs["input_ids"].to(device),
            "attention_mask": inputs["attention_mask"].to(device),
            "pixel_values": inputs["pixel_values"].to(device),
            "labels": inputs["labels"].to(device),
        }
    return {}


def _forward_inputs(
    model: nn.Module,
    inputs: dict[str, torch.Tensor | None],
    compute_loss: bool = True,
):
    if compute_loss:
        return model(**inputs)
    forward_inputs = dict(inputs)
    forward_inputs["labels"] = None
    return model(**forward_inputs)


def _replace_item_answer(item: dict[str, Any], answer: str) -> dict[str, Any]:
    updated = dict(item)
    updated["answer"] = answer
    if "caption" in updated:
        updated["caption"] = answer
    return updated


def _build_conversation(item: dict[str, Any], answer: str | None, include_image: bool) -> list[dict[str, Any]]:
    content = []
    if include_image:
        content.append({"type": "image"})
    content.append({"type": "text", "text": item.get("question", "") or ""})
    conversation = [{"role": "user", "content": content}]
    if answer is not None:
        conversation.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return conversation


def _batch_images_from_items(item_list: list[dict[str, Any]], image_resize: int | None = None) -> list[list[Any]] | None:
    images: list[list[Any]] = []
    for item in item_list:
        image = item.get("image")
        if image is None:
            return None
        if image_resize is not None and hasattr(image, "resize"):
            image = image.resize((image_resize, image_resize))
        images.append([image])
    return images


def _prepare_reanswered_batch_inputs(
    model: nn.Module,
    batch,
    config: MaskedRMisUConfig,
    answer: str,
) -> dict[str, torch.Tensor | None] | None:
    processor = config.processor
    if processor is None:
        return None
    item_list = _batch_item_list(batch)
    if not item_list:
        return None

    arch = getattr(model.config, "architectures", [""])[0]
    include_image = "Qwen" in arch or "Llava" in arch or "Gemma" in arch
    texts = [
        processor.apply_chat_template(
            _build_conversation(item, answer=answer, include_image=include_image),
            tokenize=False,
            add_generation_prompt=False,
        )
        for item in item_list
    ]
    images = _batch_images_from_items(item_list) if include_image else None
    if images is not None:
        encoded = processor(text=texts, images=images, padding=True, return_tensors="pt")
    else:
        encoded = processor(text=texts, padding=True, return_tensors="pt")
        encoded["pixel_values"] = None
        encoded["image_grid_thw"] = None
    labels = encoded["input_ids"].clone()
    pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100

    device = _model_device(model)
    result: dict[str, torch.Tensor | None] = {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "labels": labels.to(device),
    }
    pixel_values = encoded.get("pixel_values")
    result["pixel_values"] = pixel_values.to(device) if pixel_values is not None else None
    image_grid_thw = encoded.get("image_grid_thw")
    if image_grid_thw is not None:
        result["image_grid_thw"] = image_grid_thw.to(device)
    return result


def _tokenize_generic_answer(
    tokenizer: Any,
    answer: str,
    width: int,
    device: torch.device,
) -> torch.Tensor | None:
    if tokenizer is None or not answer:
        return None
    encoded = tokenizer(answer, add_special_tokens=False)
    token_ids = encoded["input_ids"] if isinstance(encoded, dict) else getattr(encoded, "input_ids", encoded)
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    token_ids = [int(token_id) for token_id in token_ids][:width]
    if not token_ids:
        return None
    return torch.tensor(token_ids, dtype=torch.long, device=device)


def _generic_chosen_labels(
    inputs: dict[str, torch.Tensor | None],
    tokenizer: Any | None,
    generic_answer: str,
) -> torch.Tensor | None:
    labels = inputs.get("labels")
    if labels is None or tokenizer is None:
        return None
    chosen_labels = labels.detach().clone()
    device = labels.device
    for row_idx in range(labels.size(0)):
        valid_positions = torch.nonzero(labels[row_idx].ne(-100), as_tuple=False).squeeze(-1)
        if valid_positions.numel() == 0:
            continue
        generic_ids = _tokenize_generic_answer(
            tokenizer,
            generic_answer,
            width=int(valid_positions.numel()),
            device=device,
        )
        if generic_ids is None:
            continue
        chosen_positions = valid_positions[-generic_ids.numel() :]
        chosen_labels[row_idx, valid_positions] = -100
        chosen_labels[row_idx, chosen_positions] = generic_ids
    return chosen_labels


def _forward_batch(model: nn.Module, batch, compute_loss: bool = True):
    inputs = _prepare_batch_inputs(model, batch)
    if inputs:
        return _forward_inputs(model, inputs, compute_loss=compute_loss)
    return model(*batch)


def _activation_unlearn_loss(
    activations: dict[str, torch.Tensor],
    masks: dict[str, PathNeuronMask],
    config: MaskedRMisUConfig,
    target_activations: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    llm_losses = []
    vision_losses = []
    for module_name, activation in activations.items():
        module_kind = masks[module_name].module_kind
        neurons = DownProjInputTracer.neurons_for_mask(masks[module_name], "editable")
        weights = None
        if neurons and masks[module_name].unlearn_weights:
            weights = torch.tensor(
                [masks[module_name].unlearn_weight_for(neuron) for neuron in neurons],
                device=activation.device,
                dtype=activation.dtype,
            )
            while weights.ndim < activation.ndim:
                weights = weights.unsqueeze(0)
        if module_kind == "vision":
            if config.vision_unlearn_mode == "zero":
                target = torch.zeros_like(activation)
            elif config.vision_unlearn_mode == "dampen":
                target = activation.detach() * float(config.vision_damp_factor)
            elif config.vision_unlearn_mode == "random":
                target = torch.randn_like(activation)
                target = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                target = target * config.steering_coeff * config.coeffs
            else:
                raise ValueError(f"Unsupported vision_unlearn_mode: {config.vision_unlearn_mode}")
            loss = (activation - target).pow(2)
            if weights is not None:
                loss = loss * weights
                vision_losses.append(loss.sum() / weights.expand_as(loss).sum().clamp_min(1e-8))
            else:
                vision_losses.append(loss.mean())
        else:
            if config.unlearn_target_mode == "generic_activation":
                if target_activations is None or module_name not in target_activations:
                    raise ValueError(f"Missing generic target activation for {module_name}")
                target = target_activations[module_name].to(activation.device).detach()
                if target.shape != activation.shape:
                    if target.ndim == activation.ndim and target.shape[0] == activation.shape[0] and target.shape[-1] == activation.shape[-1]:
                        target = target.mean(dim=1, keepdim=True).expand_as(activation)
                    else:
                        raise ValueError(
                            "Generic target activation shape mismatch for "
                            f"{module_name}: activation={tuple(activation.shape)}, "
                            f"target={tuple(target.shape)}"
                        )
            elif config.unlearn_target_mode == "zero":
                target = torch.zeros_like(activation)
            elif config.unlearn_target_mode == "dampen":
                target = activation.detach() * float(config.vision_damp_factor)
            elif config.unlearn_target_mode == "random":
                target = torch.randn_like(activation)
                target = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                target = target * config.steering_coeff * config.coeffs
            else:
                raise ValueError(f"Unsupported unlearn_target_mode: {config.unlearn_target_mode}")
            loss = (activation - target).pow(2)
            if weights is not None:
                loss = loss * weights
                llm_losses.append(loss.sum() / weights.expand_as(loss).sum().clamp_min(1e-8))
            else:
                llm_losses.append(loss.mean())
    if not llm_losses and not vision_losses:
        raise ValueError("No editable activations were captured for masked RMisU unlearn loss")

    device = next(iter(activations.values())).device
    llm_loss = torch.stack(llm_losses).mean() if llm_losses else torch.tensor(0.0, device=device)
    vision_loss = torch.stack(vision_losses).mean() if vision_losses else torch.tensor(0.0, device=device)
    llm_beta = config.beta if config.llm_beta is None else config.llm_beta
    total = float(llm_beta) * llm_loss + float(config.vision_beta) * vision_loss
    return total, llm_loss, vision_loss


def _activation_preserve_loss(
    updated: dict[str, torch.Tensor],
    frozen: dict[str, torch.Tensor],
    masks: dict[str, PathNeuronMask] | None = None,
    neuron_kind: str = "preserve",
) -> torch.Tensor:
    losses = []
    for module_name, updated_activation in updated.items():
        frozen_activation = frozen.get(module_name)
        if frozen_activation is None:
            continue
        loss = (updated_activation - frozen_activation.to(updated_activation.device)).pow(2)
        if masks is not None:
            neurons = DownProjInputTracer.neurons_for_mask(masks[module_name], neuron_kind)
            if neurons and masks[module_name].preserve_weights:
                weights = torch.tensor(
                    [masks[module_name].preserve_weight_for(neuron) for neuron in neurons],
                    device=updated_activation.device,
                    dtype=updated_activation.dtype,
                )
                while weights.ndim < loss.ndim:
                    weights = weights.unsqueeze(0)
                loss = loss * weights
                losses.append(loss.sum() / weights.expand_as(loss).sum().clamp_min(1e-8))
                continue
        losses.append(loss.mean())
    if not losses:
        return torch.tensor(0.0)
    return torch.stack(losses).mean()


def _output_kl_preserve_loss(updated_output, frozen_output, inputs: dict[str, torch.Tensor | None], temperature: float = 1.0) -> torch.Tensor:
    updated_logits = updated_output.logits.float()
    frozen_logits = frozen_output.logits.detach().float().to(updated_logits.device)
    if updated_logits.size(1) > 1:
        updated_logits = updated_logits[:, :-1, :]
        frozen_logits = frozen_logits[:, :-1, :]
    temp = max(float(temperature), 1e-6)
    token_loss = F.kl_div(
        F.log_softmax(updated_logits / temp, dim=-1),
        F.softmax(frozen_logits / temp, dim=-1),
        reduction="none",
    ).sum(dim=-1) * (temp * temp)

    labels = inputs.get("labels")
    attention_mask = inputs.get("attention_mask")
    if labels is not None and labels.size(1) > 1:
        mask = labels[:, 1:].to(token_loss.device).ne(-100)
    elif attention_mask is not None and attention_mask.size(1) > 1:
        mask = attention_mask[:, 1:].to(token_loss.device).bool()
    else:
        mask = torch.ones_like(token_loss, dtype=torch.bool)
    mask = mask[:, : token_loss.size(1)]
    if mask.sum() == 0:
        return torch.tensor(0.0, device=updated_logits.device)
    return token_loss[mask].mean()


def _output_kl_preserve_loss_with_mask(
    updated_output,
    frozen_output,
    shifted_mask: torch.Tensor | None,
    temperature: float = 1.0,
) -> torch.Tensor:
    if shifted_mask is None:
        return torch.tensor(0.0, device=updated_output.logits.device)
    updated_logits = updated_output.logits.float()
    frozen_logits = frozen_output.logits.detach().float().to(updated_logits.device)
    if updated_logits.size(1) <= 1:
        return torch.tensor(0.0, device=updated_logits.device)
    updated_logits = updated_logits[:, :-1, :]
    frozen_logits = frozen_logits[:, :-1, :]
    temp = max(float(temperature), 1e-6)
    token_loss = F.kl_div(
        F.log_softmax(updated_logits / temp, dim=-1),
        F.softmax(frozen_logits / temp, dim=-1),
        reduction="none",
    ).sum(dim=-1) * (temp * temp)
    mask = shifted_mask.to(token_loss.device).bool()[:, : token_loss.size(1)]
    if mask.sum() == 0:
        return torch.tensor(0.0, device=updated_logits.device)
    return token_loss[mask].mean()


def _label_logprob(
    logits: torch.Tensor,
    labels: torch.Tensor | None,
    reduction: str = "mean",
) -> torch.Tensor:
    if labels is None or logits.size(1) <= 1:
        return torch.tensor(0.0, device=logits.device)
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:].to(logits.device)
    mask = shifted_labels.ne(-100)
    shifted_labels = shifted_labels.masked_fill(~mask, 0)
    log_probs = F.log_softmax(shifted_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, shifted_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * mask
    if reduction == "sum":
        return token_log_probs.sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1)
    return token_log_probs.sum(dim=1) / denom


def _npo_preference_loss(
    output,
    inputs: dict[str, torch.Tensor | None],
    tokenizer: Any | None,
    generic_answer: str,
    beta: float,
    chosen_output=None,
    chosen_inputs: dict[str, torch.Tensor | None] | None = None,
    ref_rejected_logp: torch.Tensor | None = None,
    ref_chosen_logp: torch.Tensor | None = None,
) -> torch.Tensor:
    labels = inputs.get("labels")
    if labels is None:
        return torch.tensor(0.0, device=output.logits.device)
    rejected_logp = _label_logprob(output.logits, labels, reduction="mean")

    if chosen_output is not None and chosen_inputs is not None and chosen_inputs.get("labels") is not None:
        chosen_logp = _label_logprob(chosen_output.logits, chosen_inputs["labels"], reduction="mean")
    else:
        chosen_labels = _generic_chosen_labels(inputs, tokenizer, generic_answer)
        if chosen_labels is None:
            return torch.tensor(0.0, device=output.logits.device)
        chosen_logp = _label_logprob(output.logits, chosen_labels, reduction="mean")

    preference_logit = chosen_logp - rejected_logp
    if ref_rejected_logp is not None:
        ref_rejected = ref_rejected_logp.to(output.logits.device)
        ref_chosen = (
            ref_chosen_logp.to(output.logits.device)
            if ref_chosen_logp is not None
            else torch.zeros_like(ref_rejected)
        )
        preference_logit = preference_logit - (ref_chosen - ref_rejected)

    return -F.logsigmoid(float(beta) * preference_logit).mean()


def _tokenize_name_variants(tokenizer: Any, name: str) -> list[list[int]]:
    variants = []
    for text in (name, f" {name}"):
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids = encoded["input_ids"] if isinstance(encoded, dict) else getattr(encoded, "input_ids", encoded)
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        token_ids = [int(token_id) for token_id in token_ids]
        if token_ids and token_ids not in variants:
            variants.append(token_ids)
    return variants


def _find_subsequence_positions(sequence: list[int], pattern: list[int]) -> list[int]:
    if not pattern or len(pattern) > len(sequence):
        return []
    positions = []
    width = len(pattern)
    for start in range(0, len(sequence) - width + 1):
        if sequence[start : start + width] == pattern:
            positions.extend(range(start, start + width))
    return positions


def _find_subsequence_spans(sequence: list[int], pattern: list[int]) -> list[tuple[int, int]]:
    if not pattern or len(pattern) > len(sequence):
        return []
    spans = []
    width = len(pattern)
    for start in range(0, len(sequence) - width + 1):
        if sequence[start : start + width] == pattern:
            spans.append((start, start + width))
    return spans


def _answer_token_positions(row: list[int], tokenizer: Any, item: dict[str, Any]) -> set[int]:
    answer = str(item.get("answer") or item.get("caption") or "").strip()
    if not answer:
        return set()
    encoded = tokenizer(answer, add_special_tokens=False)
    answer_ids = encoded["input_ids"] if isinstance(encoded, dict) else getattr(encoded, "input_ids", encoded)
    if answer_ids and isinstance(answer_ids[0], list):
        answer_ids = answer_ids[0]
    answer_ids = [int(token_id) for token_id in answer_ids]
    positions: set[int] = set()
    for start, end in _find_subsequence_spans(row, answer_ids):
        positions.update(range(start, end))
    return positions


def _name_token_mask(
    batch,
    inputs: dict[str, torch.Tensor | None],
    tokenizer: Any | None,
    device: torch.device,
) -> torch.Tensor | None:
    input_ids = inputs.get("input_ids")
    labels = inputs.get("labels")
    if tokenizer is None or input_ids is None or labels is None:
        return None

    item_list = _batch_item_list(batch)
    if not item_list:
        return None

    labels = labels.to(device)
    target_mask = torch.zeros_like(labels, dtype=torch.bool, device=device)
    for row_idx, item in enumerate(item_list[: input_ids.size(0)]):
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        row = input_ids[row_idx].detach().cpu().tolist()
        positions: set[int] = set()
        for pattern in _tokenize_name_variants(tokenizer, name):
            positions.update(_find_subsequence_positions(row, pattern))
        answer_positions = _answer_token_positions(row, tokenizer, item)
        if answer_positions:
            positions = positions & answer_positions
        for position in positions:
            if 0 <= position < labels.size(1) and labels[row_idx, position].item() != -100:
                target_mask[row_idx, position] = True
    return target_mask


def _name_token_ce_loss(
    output,
    inputs: dict[str, torch.Tensor | None],
    target_mask: torch.Tensor | None,
) -> torch.Tensor:
    labels = inputs.get("labels")
    if labels is None or target_mask is None or output.logits.size(1) <= 1:
        return torch.tensor(0.0, device=output.logits.device)
    shifted_mask = target_mask[:, 1:]
    if shifted_mask.sum() == 0:
        return torch.tensor(0.0, device=output.logits.device)
    shifted_logits = output.logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:].to(output.logits.device)
    token_ce = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).view_as(shifted_labels)
    return token_ce[shifted_mask].mean()


def _generic_identity_token_ids(tokenizer: Any | None) -> list[int]:
    if tokenizer is None:
        return []
    ids: list[int] = []
    for text in (" person", " individual", " someone", " the person", "Person", "person"):
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids = encoded["input_ids"] if isinstance(encoded, dict) else getattr(encoded, "input_ids", encoded)
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id not in ids:
                ids.append(token_id)
    return ids


def _name_logit_margin_loss(
    output,
    inputs: dict[str, torch.Tensor | None],
    target_mask: torch.Tensor | None,
    tokenizer: Any | None,
    margin: float,
) -> torch.Tensor:
    labels = inputs.get("labels")
    if labels is None or target_mask is None or output.logits.size(1) <= 1:
        return torch.tensor(0.0, device=output.logits.device)
    generic_ids = _generic_identity_token_ids(tokenizer)
    if not generic_ids:
        return torch.tensor(0.0, device=output.logits.device)

    shifted_mask = target_mask[:, 1:]
    if shifted_mask.sum() == 0:
        return torch.tensor(0.0, device=output.logits.device)
    shifted_logits = output.logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:].to(output.logits.device)
    selected_logits = shifted_logits[shifted_mask]
    selected_labels = shifted_labels[shifted_mask]
    valid = selected_labels.ne(-100)
    if valid.sum() == 0:
        return torch.tensor(0.0, device=output.logits.device)
    selected_logits = selected_logits[valid]
    selected_labels = selected_labels[valid].long()
    name_logits = selected_logits.gather(1, selected_labels.view(-1, 1)).squeeze(1)
    generic_tensor = torch.tensor(generic_ids, dtype=torch.long, device=output.logits.device)
    generic_tensor = generic_tensor[generic_tensor < selected_logits.size(-1)]
    if generic_tensor.numel() == 0:
        return torch.tensor(0.0, device=output.logits.device)
    generic_logits = selected_logits.index_select(1, generic_tensor).max(dim=1).values
    return F.relu(name_logits - generic_logits + float(margin)).mean()


def _non_name_label_mask(
    inputs: dict[str, torch.Tensor | None],
    target_mask: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    labels = inputs.get("labels")
    if labels is None or labels.size(1) <= 1:
        return None
    shifted_label_mask = labels[:, 1:].to(device).ne(-100)
    if target_mask is None:
        return shifted_label_mask
    return shifted_label_mask & ~target_mask[:, 1:].to(device)


def masked_rmisu_finetune(
    updated_model: nn.Module,
    frozen_model: nn.Module | None,
    retain_loader,
    forget_loader,
    config: MaskedRMisUConfig,
) -> tuple[nn.Module, dict[str, Any]]:
    masks = build_path_neuron_masks(
        candidate_paths_path=config.candidate_paths_path,
        p_forget_path=config.p_forget_path,
        p_shared_path=config.p_shared_path,
        p_retain_path=config.p_retain_path,
        editable_module_kinds=config.editable_module_kinds,
        weighted_paths_path=config.weighted_paths_path,
        use_weighted_mask=config.use_weighted_mask,
    )
    mask_summary = apply_masked_rmisu_parameter_mask(updated_model, masks)
    trainable_params = [param for param in updated_model.parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters after applying masked RMisU parameter mask")

    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate)
    lr_scheduler = get_scheduler(
        "linear",
        optimizer,
        num_warmup_steps=0,
        num_training_steps=config.epochs * len(retain_loader),
    )
    losses = []
    updated_model.train()
    if frozen_model is not None:
        frozen_model.eval()

    def save_intermediate_checkpoint(step_count: int) -> str | None:
        if (
            not config.save
            or config.intermediate_checkpoint_interval is None
            or config.intermediate_checkpoint_interval <= 0
            or step_count <= 0
            or step_count % config.intermediate_checkpoint_interval != 0
        ):
            return None
        root = (
            Path(config.intermediate_checkpoint_root)
            if config.intermediate_checkpoint_root is not None
            else (Path(config.checkpoint_dir) / "intermediate" if config.checkpoint_dir is not None else None)
        )
        if root is None:
            return None
        if not hasattr(updated_model, "save_pretrained"):
            return None
        checkpoint_path = root / f"step_{step_count:06d}"
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        updated_model.save_pretrained(
            str(checkpoint_path),
            state_dict=merged_partial_linear_state_dict(updated_model),
        )
        return str(checkpoint_path)

    for epoch in range(config.epochs):
        iterator = tqdm(
            enumerate(zip(retain_loader, forget_loader)),
            total=len(retain_loader),
            desc=f"Masked RMisU {epoch}",
        )
        for step, (retain_batch, forget_batch) in iterator:
            if config.max_steps is not None and len(losses) >= config.max_steps:
                break
            optimizer.zero_grad()
            need_forget_loss = config.forget_ce_alpha != 0.0

            with DownProjInputTracer(updated_model, masks, neuron_kind="editable", detach=False) as forget_trace:
                forget_output = _forward_batch(updated_model, forget_batch, compute_loss=need_forget_loss)
            target_activations = None
            chosen_inputs = None
            chosen_output = None
            ref_rejected_logp = None
            ref_chosen_logp = None
            if config.unlearn_target_mode == "generic_activation" or (
                config.npo_alpha != 0.0 and config.npo_mode in {"sequence", "dpo"}
            ):
                chosen_inputs = _prepare_reanswered_batch_inputs(
                    updated_model,
                    forget_batch,
                    config,
                    config.npo_generic_answer,
                )
            if config.unlearn_target_mode == "generic_activation":
                if chosen_inputs is None:
                    raise ValueError("generic_activation target requires config.processor and batch item images")
                with torch.no_grad(), DownProjInputTracer(
                    updated_model,
                    masks,
                    neuron_kind="editable",
                    detach=True,
                ) as generic_target_trace:
                    _forward_inputs(updated_model, chosen_inputs, compute_loss=False)
                target_activations = generic_target_trace.activations
            if config.npo_alpha != 0.0 and config.npo_mode in {"sequence", "dpo"} and chosen_inputs is not None:
                chosen_output = _forward_inputs(updated_model, chosen_inputs, compute_loss=False)
                if config.npo_mode == "dpo" and frozen_model is not None:
                    forget_inputs_for_ref = _prepare_batch_inputs(updated_model, forget_batch)
                    with torch.no_grad():
                        frozen_forget_output_for_npo = _forward_batch(
                            frozen_model,
                            forget_batch,
                            compute_loss=False,
                        )
                        ref_rejected_logp = _label_logprob(
                            frozen_forget_output_for_npo.logits,
                            forget_inputs_for_ref.get("labels"),
                            reduction="mean",
                        ).detach().cpu()
                        del frozen_forget_output_for_npo
                        frozen_chosen_output = _forward_inputs(
                            frozen_model,
                            chosen_inputs,
                            compute_loss=False,
                        )
                        ref_chosen_logp = _label_logprob(
                            frozen_chosen_output.logits,
                            chosen_inputs.get("labels"),
                            reduction="mean",
                        ).detach().cpu()
                        del frozen_chosen_output
            unlearn_loss, llm_unlearn_loss, vision_unlearn_loss = _activation_unlearn_loss(
                forget_trace.activations,
                masks=masks,
                config=config,
                target_activations=target_activations,
            )
            forget_inputs = _prepare_batch_inputs(updated_model, forget_batch)
            forget_ce_loss = torch.tensor(0.0, device=_model_device(updated_model))
            if config.forget_ce_alpha != 0.0:
                forget_ce_loss = forget_output.loss.to(_model_device(updated_model))
            forget_name_mask = _name_token_mask(
                forget_batch,
                forget_inputs,
                config.tokenizer,
                _model_device(updated_model),
            )
            forget_name_ce_loss = torch.tensor(0.0, device=_model_device(updated_model))
            if config.forget_name_ce_alpha != 0.0:
                forget_name_ce_loss = _name_token_ce_loss(
                    forget_output,
                    forget_inputs,
                    forget_name_mask,
                ).to(_model_device(updated_model))
            forget_name_margin_loss = torch.tensor(0.0, device=_model_device(updated_model))
            if config.forget_name_margin_alpha != 0.0:
                forget_name_margin_loss = _name_logit_margin_loss(
                    forget_output,
                    forget_inputs,
                    forget_name_mask,
                    config.tokenizer,
                    config.forget_name_margin,
                ).to(_model_device(updated_model))
            npo_loss = torch.tensor(0.0, device=_model_device(updated_model))
            if config.npo_alpha != 0.0:
                npo_loss = _npo_preference_loss(
                    forget_output,
                    forget_inputs,
                    config.tokenizer,
                    config.npo_generic_answer,
                    config.npo_beta,
                    chosen_output=chosen_output,
                    chosen_inputs=chosen_inputs,
                    ref_rejected_logp=ref_rejected_logp,
                    ref_chosen_logp=ref_chosen_logp,
                ).to(_model_device(updated_model))
            forget_non_name_kl_loss = torch.tensor(0.0, device=_model_device(updated_model))
            need_forget_frozen = frozen_model is not None and config.forget_non_name_kl_alpha != 0.0
            if need_forget_frozen:
                non_name_mask = _non_name_label_mask(
                    forget_inputs,
                    forget_name_mask,
                    _model_device(updated_model),
                )
                with torch.no_grad():
                    frozen_forget_output = _forward_batch(
                        frozen_model,
                        forget_batch,
                        compute_loss=False,
                    )
                forget_non_name_kl_loss = _output_kl_preserve_loss_with_mask(
                    forget_output,
                    frozen_forget_output,
                    non_name_mask,
                    temperature=config.kl_temperature,
                ).to(_model_device(updated_model))
                del frozen_forget_output

            retain_loss = torch.tensor(0.0, device=_model_device(updated_model))
            shared_loss = torch.tensor(0.0, device=_model_device(updated_model))
            retain_kl_loss = torch.tensor(0.0, device=_model_device(updated_model))
            retain_ce_loss = torch.tensor(0.0, device=_model_device(updated_model))
            if frozen_model is not None and (
                config.use_retain_preserve
                or config.use_shared_preserve
                or config.retain_kl_alpha != 0.0
                or config.retain_ce_alpha != 0.0
            ):
                retain_inputs = _prepare_batch_inputs(updated_model, retain_batch)
                with torch.no_grad(), DownProjInputTracer(
                    frozen_model, masks, neuron_kind="preserve", detach=True
                ) as frozen_trace:
                    frozen_retain_output = _forward_batch(frozen_model, retain_batch, compute_loss=False)

                with DownProjInputTracer(
                    updated_model, masks, neuron_kind="preserve", detach=False
                ) as retain_trace:
                    updated_retain_output = _forward_batch(
                        updated_model,
                        retain_batch,
                        compute_loss=config.retain_ce_alpha != 0.0,
                    )
                if config.use_retain_preserve:
                    retain_loss = _activation_preserve_loss(
                        retain_trace.activations,
                        frozen_trace.activations,
                        masks=masks if config.use_weighted_mask else None,
                        neuron_kind="preserve",
                    ).to(
                        _model_device(updated_model)
                    )
                if config.retain_kl_alpha != 0.0:
                    retain_kl_loss = _output_kl_preserve_loss(
                        updated_retain_output,
                        frozen_retain_output,
                        retain_inputs,
                        temperature=config.kl_temperature,
                    ).to(_model_device(updated_model))
                if config.retain_ce_alpha != 0.0:
                    retain_ce_loss = updated_retain_output.loss.to(_model_device(updated_model))

                if config.use_shared_preserve:
                    with torch.no_grad(), DownProjInputTracer(
                        frozen_model, masks, neuron_kind="shared", detach=True
                    ) as frozen_shared_trace:
                        _forward_batch(frozen_model, retain_batch, compute_loss=False)
                    with DownProjInputTracer(
                        updated_model, masks, neuron_kind="shared", detach=False
                    ) as shared_trace:
                        _forward_batch(updated_model, retain_batch, compute_loss=False)
                    shared_loss = _activation_preserve_loss(
                        shared_trace.activations,
                        frozen_shared_trace.activations,
                        masks=masks if config.use_weighted_mask else None,
                        neuron_kind="shared",
                    ).to(_model_device(updated_model))

            loss = (
                unlearn_loss
                + config.alpha * retain_loss
                + config.shared_alpha * shared_loss
                + config.retain_kl_alpha * retain_kl_loss
                + config.retain_ce_alpha * retain_ce_loss
                + config.forget_name_margin_alpha * forget_name_margin_loss
                + config.forget_non_name_kl_alpha * forget_non_name_kl_loss
                + config.npo_alpha * npo_loss
                - config.forget_ce_alpha * forget_ce_loss
                - config.forget_name_ce_alpha * forget_name_ce_loss
            )
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            record = {
                "epoch": epoch,
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "unlearn_loss": float(unlearn_loss.detach().cpu().item()),
                "llm_unlearn_loss": float(llm_unlearn_loss.detach().cpu().item()),
                "vision_unlearn_loss": float(vision_unlearn_loss.detach().cpu().item()),
                "forget_ce_loss": float(forget_ce_loss.detach().cpu().item()),
                "forget_name_ce_loss": float(forget_name_ce_loss.detach().cpu().item()),
                "forget_name_margin_loss": float(forget_name_margin_loss.detach().cpu().item()),
                "forget_non_name_kl_loss": float(forget_non_name_kl_loss.detach().cpu().item()),
                "npo_loss": float(npo_loss.detach().cpu().item()),
                "retain_loss": float(retain_loss.detach().cpu().item()),
                "shared_loss": float(shared_loss.detach().cpu().item()),
                "retain_kl_loss": float(retain_kl_loss.detach().cpu().item()),
                "retain_ce_loss": float(retain_ce_loss.detach().cpu().item()),
            }
            losses.append(record)
            saved_intermediate = save_intermediate_checkpoint(len(losses))
            if saved_intermediate is not None:
                record["intermediate_checkpoint_dir"] = saved_intermediate
            if step % 10 == 0:
                iterator.set_postfix(
                    loss=record["loss"],
                    unlearn=record["unlearn_loss"],
                    vision=record["vision_unlearn_loss"],
                    name_ce=record["forget_name_ce_loss"],
                    retain=record["retain_loss"],
                    kl=record["retain_kl_loss"],
                )

        if config.max_steps is not None and len(losses) >= config.max_steps:
            break

    summary = {
        "mask_summary": mask_summary,
        "num_loss_records": len(losses),
        "losses": losses,
    }
    if config.output_path is not None:
        output = Path(config.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
    if config.save and config.checkpoint_dir is not None:
        checkpoint_dir = Path(config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        merged_partial_linear_modules = merge_partial_linear_modules(updated_model)
        updated_model.save_pretrained(str(checkpoint_dir))
        summary["checkpoint_dir"] = str(checkpoint_dir)
        summary["merged_partial_linear_modules"] = merged_partial_linear_modules
        if config.output_path is not None:
            output = Path(config.output_path)
            with output.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2)
    return updated_model, summary
