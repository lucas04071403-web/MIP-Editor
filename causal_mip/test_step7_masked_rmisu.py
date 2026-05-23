import copy
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from causal_mip.editing.masked_rmisu import (
    MaskedRMisUConfig,
    PathNeuronMask,
    _activation_unlearn_loss,
    _name_logit_margin_loss,
    _name_token_ce_loss,
    _name_token_mask,
    _npo_preference_loss,
    _non_name_label_mask,
    _label_logprob,
    apply_masked_rmisu_parameter_mask,
    build_path_neuron_masks,
    masked_rmisu_finetune,
)
from causal_mip.editing.masked_ssd import MaskedSSDConfig, masked_ssd_dampen
from partial_linear import PartialLinear


class ToyMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = nn.SiLU()

    def forward(self, hidden_states):
        return self.down_proj(self.act(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class ToyLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.mlp = ToyMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states):
        return hidden_states + self.mlp(hidden_states)


class ToyLanguageModel(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [ToyLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class ToyVisionModel(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ToyLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )

    def forward(self, hidden_states):
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class ToyWrapper(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_layers: int):
        super().__init__()
        self.language_model = ToyLanguageModel(hidden_size, intermediate_size, num_layers)
        self.visual = ToyVisionModel(hidden_size, intermediate_size, num_layers)

    def forward(self, hidden_states, pixel_values=None):
        if pixel_values is not None and pixel_values.ndim == 2:
            visual_states = self.visual(pixel_values)
            hidden_states = hidden_states + visual_states.mean(dim=0).view(1, 1, -1)
        return self.language_model(hidden_states)


class ToyModel(nn.Module):
    def __init__(self, vocab_size=32, hidden_size=8, intermediate_size=12, num_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = ToyWrapper(hidden_size, intermediate_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.config = SimpleNamespace(
            architectures=["Qwen2.5-VLForConditionalGeneration"],
            _name_or_path="Qwen2.5-VL-3B-Instruct",
        )

    def forward(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None, labels=None):
        hidden_states = self.embed(input_ids)
        hidden_states = self.model(hidden_states, pixel_values=pixel_values)
        logits = self.lm_head(hidden_states)
        loss = logits.float().mean()
        return SimpleNamespace(logits=logits, loss=loss)

    def save_pretrained(self, path, **kwargs):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "toy_model.txt").write_text("ok", encoding="utf-8")
        if kwargs.get("state_dict") is not None:
            (path / "toy_state_dict.txt").write_text(str(len(kwargs["state_dict"])), encoding="utf-8")


def _write_jsonl(path: Path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _candidate(path_id, nodes):
    return {
        "path_id": path_id,
        "source": "test",
        "modality": "text",
        "mip_score": 1.0,
        "nodes": nodes,
    }


def _node(layer, neuron):
    return {
        "module": f"model.language_model.layers.{layer}.mlp.down_proj",
        "layer": layer,
        "neuron": neuron,
        "token_selector": "answer_tokens",
    }


def _vision_node(layer, neuron):
    return {
        "module": f"model.visual.blocks.{layer}.mlp.down_proj",
        "layer": layer,
        "neuron": neuron,
        "token_selector": "image_tokens",
    }


def _batch(offset=0):
    input_ids = torch.tensor([[1 + offset, 2 + offset, 3 + offset, 4 + offset]]) % 20
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    pixel_values = torch.zeros(1, 3, 2, 2)
    image_grid_thw = torch.ones(1, 3, dtype=torch.long)
    return input_ids, attention_mask, pixel_values, image_grid_thw, labels, [{"name": "Alice"}]


def _vision_batch(offset=0):
    input_ids = torch.tensor([[1 + offset, 2 + offset, 3 + offset, 4 + offset]]) % 20
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    pixel_values = torch.randn(5, 8)
    image_grid_thw = torch.ones(1, 3, dtype=torch.long)
    return input_ids, attention_mask, pixel_values, image_grid_thw, labels, [{"name": "Alice"}]


class ToyTokenizer:
    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        token_map = {
            "Alice": [3],
            " Alice": [3],
            "answer with Alice": [2, 3, 4],
            " person": [6],
            " individual": [7],
            " someone": [8],
            " the person": [9],
            "Person": [6],
            "person": [6],
        }
        return {"input_ids": token_map.get(text, [])}


def test_mask_build_and_parameter_wrap():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        p_shared_path = temp / "P_shared.jsonl"
        _write_jsonl(
            candidates_path,
            [
                _candidate("forget_path", [_node(0, 2), _node(1, 3)]),
                _candidate("shared_path", [_node(0, 2), _node(1, 5)]),
            ],
        )
        _write_jsonl(p_forget_path, [{"path_id": "forget_path"}])
        _write_jsonl(p_shared_path, [{"path_id": "shared_path"}])

        masks = build_path_neuron_masks(str(candidates_path), str(p_forget_path), str(p_shared_path))
        assert masks["model.language_model.layers.0.mlp.down_proj"].editable_neurons == set()
        assert masks["model.language_model.layers.1.mlp.down_proj"].editable_neurons == {3}
        assert masks["model.language_model.layers.1.mlp.down_proj"].shared_neurons == {5}

        model = ToyModel()
        summary = apply_masked_rmisu_parameter_mask(model, masks)
        assert summary["num_modules"] == 1
        layer_1_mlp = model.model.language_model.layers[1].mlp
        assert isinstance(layer_1_mlp.up_proj, PartialLinear)
        assert isinstance(layer_1_mlp.gate_proj, PartialLinear)
        assert layer_1_mlp.up_proj.trainable_cols == [3]


def test_p_retain_excludes_editable_and_is_preserved():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        p_shared_path = temp / "P_shared.jsonl"
        p_retain_path = temp / "P_retain.jsonl"
        _write_jsonl(
            candidates_path,
            [
                _candidate("forget_path", [_node(0, 2), _node(0, 3), _node(0, 4)]),
                _candidate("shared_path", [_node(0, 3)]),
                _candidate("retain_path", [_node(0, 4)]),
            ],
        )
        _write_jsonl(p_forget_path, [{"path_id": "forget_path"}])
        _write_jsonl(p_shared_path, [{"path_id": "shared_path"}])
        _write_jsonl(p_retain_path, [{"path_id": "retain_path"}])

        masks = build_path_neuron_masks(
            str(candidates_path),
            str(p_forget_path),
            str(p_shared_path),
            p_retain_path=str(p_retain_path),
        )
        mask = masks["model.language_model.layers.0.mlp.down_proj"]
        assert mask.editable_neurons == {2}
        assert mask.preserve_neurons == {2, 3, 4}
        assert mask.retain_neurons == {4}


def test_weighted_mask_builds_neuron_weights():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        weighted_path = temp / "P_weighted.jsonl"
        _write_jsonl(
            candidates_path,
            [
                _candidate("weighted_forget", [_node(0, 2), _node(0, 3)]),
                _candidate("weighted_retain", [_node(0, 4)]),
            ],
        )
        _write_jsonl(p_forget_path, [])
        _write_jsonl(
            weighted_path,
            [
                {
                    "path_id": "weighted_forget",
                    "forget_weight": 0.8,
                    "preserve_weight": 0.2,
                    "editable_score": 0.6,
                },
                {
                    "path_id": "weighted_retain",
                    "forget_weight": 0.1,
                    "preserve_weight": 0.9,
                    "editable_score": -0.3,
                },
            ],
        )

        masks = build_path_neuron_masks(
            str(candidates_path),
            str(p_forget_path),
            weighted_paths_path=str(weighted_path),
            use_weighted_mask=True,
        )
        mask = masks["model.language_model.layers.0.mlp.down_proj"]
        assert mask.editable_neurons == {2, 3}
        assert mask.preserve_neurons == {2, 3, 4}
        assert mask.unlearn_weight_for(2) == 0.8
        assert mask.preserve_weight_for(4) == 0.9


def test_masked_ssd_dampens_weighted_llm_rows():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        weighted_path = temp / "P_weighted.jsonl"
        output_path = temp / "masked_ssd_summary.json"
        checkpoint_dir = temp / "masked_ssd_checkpoint"
        _write_jsonl(
            candidates_path,
            [
                _candidate("weighted_forget", [_node(0, 2), _node(0, 3), _vision_node(0, 5)]),
                _candidate("weighted_preserve", [_node(0, 4)]),
            ],
        )
        _write_jsonl(p_forget_path, [])
        _write_jsonl(
            weighted_path,
            [
                {
                    "path_id": "weighted_forget",
                    "forget_weight": 0.8,
                    "preserve_weight": 0.2,
                    "editable_score": 0.6,
                },
                {
                    "path_id": "weighted_preserve",
                    "forget_weight": 0.1,
                    "preserve_weight": 0.9,
                    "editable_score": -0.3,
                },
            ],
        )

        model = ToyModel()
        up_proj = model.model.language_model.layers[0].mlp.up_proj
        original_up = up_proj.weight.detach().clone()
        vision_up = model.model.visual.blocks[0].mlp.up_proj
        original_vision = vision_up.weight.detach().clone()
        config = MaskedSSDConfig(
            candidate_paths_path=str(candidates_path),
            p_forget_path=str(p_forget_path),
            weighted_paths_path=str(weighted_path),
            use_weighted_mask=True,
            gamma=0.2,
            min_damp=0.7,
            output_path=str(output_path),
            checkpoint_dir=str(checkpoint_dir),
            editable_module_kinds=("llm",),
        )

        _, summary = masked_ssd_dampen(model, config)
        damp = 1.0 - 0.2 * 0.8
        assert summary["num_modules"] == 1
        assert summary["num_dampened_neurons"] == 2
        assert torch.allclose(up_proj.weight[2], original_up[2] * damp)
        assert torch.allclose(up_proj.weight[3], original_up[3] * damp)
        assert torch.allclose(up_proj.weight[4], original_up[4])
        assert torch.allclose(vision_up.weight, original_vision)
        assert output_path.exists()
        assert (checkpoint_dir / "toy_model.txt").exists()


def test_masked_ssd_dampens_down_proj_columns():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        weighted_path = temp / "P_weighted.jsonl"
        _write_jsonl(candidates_path, [_candidate("weighted_forget", [_node(0, 2)])])
        _write_jsonl(p_forget_path, [])
        _write_jsonl(
            weighted_path,
            [{"path_id": "weighted_forget", "forget_weight": 0.5, "preserve_weight": 0.0, "editable_score": 0.5}],
        )

        model = ToyModel()
        down_proj = model.model.language_model.layers[0].mlp.down_proj
        original_down = down_proj.weight.detach().clone()
        config = MaskedSSDConfig(
            candidate_paths_path=str(candidates_path),
            p_forget_path=str(p_forget_path),
            weighted_paths_path=str(weighted_path),
            use_weighted_mask=True,
            gamma=0.2,
            min_damp=0.7,
            target_projections=("down_proj",),
            editable_module_kinds=("llm",),
        )

        _, summary = masked_ssd_dampen(model, config)
        damp = 1.0 - 0.2 * 0.5
        assert summary["modules"][0]["projections"][0]["axis"] == "column"
        assert torch.allclose(down_proj.weight[:, 2], original_down[:, 2] * damp)
        assert torch.allclose(down_proj.weight[:, 3], original_down[:, 3])


def test_vision_mask_build_and_parameter_wrap():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        p_shared_path = temp / "P_shared.jsonl"
        _write_jsonl(
            candidates_path,
            [
                _candidate("vision_forget_path", [_vision_node(0, 2), _node(1, 3)]),
                _candidate("vision_shared_path", [_vision_node(0, 4)]),
            ],
        )
        _write_jsonl(p_forget_path, [{"path_id": "vision_forget_path"}])
        _write_jsonl(p_shared_path, [{"path_id": "vision_shared_path"}])

        masks = build_path_neuron_masks(str(candidates_path), str(p_forget_path), str(p_shared_path))
        vision_mask = masks["model.visual.blocks.0.mlp.down_proj"]
        assert vision_mask.module_kind == "vision"
        assert vision_mask.editable_neurons == {2}
        assert vision_mask.shared_neurons == {4}

        model = ToyModel()
        summary = apply_masked_rmisu_parameter_mask(model, masks)
        assert summary["num_modules"] == 2
        vision_mlp = model.model.visual.blocks[0].mlp
        language_mlp = model.model.language_model.layers[1].mlp
        assert isinstance(vision_mlp.up_proj, PartialLinear)
        assert isinstance(vision_mlp.gate_proj, PartialLinear)
        assert vision_mlp.up_proj.trainable_cols == [2]
        assert isinstance(language_mlp.up_proj, PartialLinear)


def test_vision_unlearn_dampen_mode():
    activations = {
        "model.visual.blocks.0.mlp.down_proj": torch.ones(2, 3, 4),
        "model.language_model.layers.0.mlp.down_proj": torch.ones(2, 3, 4),
    }
    masks = {
        "model.visual.blocks.0.mlp.down_proj": PathNeuronMask(
            module="model.visual.blocks.0.mlp.down_proj",
            module_kind="vision",
            forget_neurons={0, 1, 2, 3},
        ),
        "model.language_model.layers.0.mlp.down_proj": PathNeuronMask(
            module="model.language_model.layers.0.mlp.down_proj",
            module_kind="llm",
            forget_neurons={0, 1, 2, 3},
        ),
    }
    config = MaskedRMisUConfig(
        candidate_paths_path="unused",
        p_forget_path="unused",
        llm_beta=0.0,
        vision_beta=1.0,
        vision_unlearn_mode="dampen",
        vision_damp_factor=0.25,
    )

    total, llm_loss, vision_loss = _activation_unlearn_loss(activations, masks, config)
    assert torch.isclose(vision_loss, torch.tensor(0.5625))
    assert torch.isclose(total, vision_loss)
    assert llm_loss.item() >= 0.0


def test_generic_activation_unlearn_mode():
    activations = {
        "model.language_model.layers.0.mlp.down_proj": torch.ones(2, 3, 4),
    }
    target_activations = {
        "model.language_model.layers.0.mlp.down_proj": torch.zeros(2, 3, 4),
    }
    masks = {
        "model.language_model.layers.0.mlp.down_proj": PathNeuronMask(
            module="model.language_model.layers.0.mlp.down_proj",
            module_kind="llm",
            forget_neurons={0, 1, 2, 3},
        ),
    }
    config = MaskedRMisUConfig(
        candidate_paths_path="unused",
        p_forget_path="unused",
        llm_beta=1.0,
        vision_beta=0.0,
        unlearn_target_mode="generic_activation",
    )

    total, llm_loss, vision_loss = _activation_unlearn_loss(
        activations,
        masks,
        config,
        target_activations=target_activations,
    )
    assert torch.isclose(llm_loss, torch.tensor(1.0))
    assert torch.isclose(total, llm_loss)
    assert torch.isclose(vision_loss, torch.tensor(0.0))


def test_name_margin_and_non_name_mask_helpers():
    tokenizer = ToyTokenizer()
    output = SimpleNamespace(
        logits=torch.zeros(1, 4, 12),
        loss=torch.tensor(0.0),
    )
    output.logits[0, 1, 3] = 5.0
    output.logits[0, 1, 6] = 1.0
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[1, 2, 3, 4]]),
    }
    batch = (
        inputs["input_ids"],
        torch.ones_like(inputs["input_ids"]),
        None,
        None,
        inputs["labels"],
        [{"name": "Alice", "answer": "answer with Alice"}],
    )
    name_mask = _name_token_mask(batch, inputs, tokenizer, torch.device("cpu"))
    assert name_mask is not None
    assert name_mask[0, 2]
    ce_loss = _name_token_ce_loss(output, inputs, name_mask)
    margin_loss = _name_logit_margin_loss(output, inputs, name_mask, tokenizer, margin=1.0)
    non_name_mask = _non_name_label_mask(inputs, name_mask, torch.device("cpu"))
    assert ce_loss.item() >= 0.0
    assert margin_loss.item() > 0.0
    assert non_name_mask is not None
    assert not non_name_mask[0, 1]


def test_sequence_dpo_preference_loss_helper():
    rejected_output = SimpleNamespace(logits=torch.zeros(1, 4, 12))
    chosen_output = SimpleNamespace(logits=torch.zeros(1, 4, 12))
    frozen_rejected_output = SimpleNamespace(logits=torch.zeros(1, 4, 12))
    frozen_chosen_output = SimpleNamespace(logits=torch.zeros(1, 4, 12))
    inputs = {"labels": torch.tensor([[1, 2, 3, 4]])}
    chosen_inputs = {"labels": torch.tensor([[1, 2, 6, 4]])}
    chosen_output.logits[0, 1, 6] = 3.0
    rejected_output.logits[0, 1, 3] = 3.0

    loss = _npo_preference_loss(
        rejected_output,
        inputs,
        ToyTokenizer(),
        "generic",
        beta=0.2,
        chosen_output=chosen_output,
        chosen_inputs=chosen_inputs,
        ref_rejected_logp=_label_logprob(
            frozen_rejected_output.logits,
            inputs["labels"],
            reduction="mean",
        ),
        ref_chosen_logp=_label_logprob(
            frozen_chosen_output.logits,
            chosen_inputs["labels"],
            reduction="mean",
        ),
    )
    assert loss.item() >= 0.0


def test_masked_rmisu_finetune_smoke():
    torch.manual_seed(7)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        p_shared_path = temp / "P_shared.jsonl"
        output_path = temp / "masked_rmisu_summary.json"
        _write_jsonl(
            candidates_path,
            [
                _candidate("forget_path", [_node(0, 2), _node(1, 3)]),
                _candidate("shared_path", [_node(0, 4), _node(1, 5)]),
            ],
        )
        _write_jsonl(p_forget_path, [{"path_id": "forget_path"}])
        _write_jsonl(p_shared_path, [{"path_id": "shared_path"}])

        updated_model = ToyModel()
        frozen_model = copy.deepcopy(updated_model)
        retain_loader = [_batch(0), _batch(1)]
        forget_loader = [_batch(2), _batch(3)]
        config = MaskedRMisUConfig(
            candidate_paths_path=str(candidates_path),
            p_forget_path=str(p_forget_path),
            p_shared_path=str(p_shared_path),
            alpha=0.1,
            beta=0.1,
            vision_beta=0.01,
            shared_alpha=0.1,
            forget_name_ce_alpha=0.1,
            retain_kl_alpha=0.1,
            retain_ce_alpha=0.1,
            tokenizer=ToyTokenizer(),
            learning_rate=1e-4,
            epochs=1,
            output_path=str(output_path),
        )

        _, summary = masked_rmisu_finetune(
            updated_model=updated_model,
            frozen_model=frozen_model,
            retain_loader=retain_loader,
            forget_loader=forget_loader,
            config=config,
        )
        assert summary["num_loss_records"] == 2
        assert "forget_name_ce_loss" in summary["losses"][0]
        assert "retain_kl_loss" in summary["losses"][0]
        assert "retain_ce_loss" in summary["losses"][0]
        assert output_path.exists()


def test_masked_rmisu_v2_llm_only_smoke():
    torch.manual_seed(11)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        p_shared_path = temp / "P_shared.jsonl"
        output_path = temp / "masked_rmisu_v2_summary.json"
        intermediate_root = temp / "intermediate"
        _write_jsonl(
            candidates_path,
            [
                _candidate("forget_path", [_vision_node(0, 2), _node(1, 3)]),
                _candidate("shared_path", [_vision_node(0, 4), _node(1, 5)]),
            ],
        )
        _write_jsonl(p_forget_path, [{"path_id": "forget_path"}])
        _write_jsonl(p_shared_path, [{"path_id": "shared_path"}])

        updated_model = ToyModel()
        frozen_model = copy.deepcopy(updated_model)
        retain_loader = [_batch(0), _batch(1)]
        forget_loader = [_batch(2), _batch(3)]
        config = MaskedRMisUConfig(
            candidate_paths_path=str(candidates_path),
            p_forget_path=str(p_forget_path),
            p_shared_path=str(p_shared_path),
            alpha=0.1,
            beta=0.1,
            llm_beta=0.1,
            vision_beta=0.0,
            shared_alpha=0.1,
            forget_name_ce_alpha=0.1,
            forget_name_margin_alpha=0.1,
            forget_non_name_kl_alpha=0.1,
            retain_kl_alpha=0.1,
            retain_ce_alpha=0.1,
            tokenizer=ToyTokenizer(),
            learning_rate=1e-4,
            epochs=1,
            output_path=str(output_path),
            editable_module_kinds=("llm",),
            intermediate_checkpoint_interval=1,
            intermediate_checkpoint_root=str(intermediate_root),
        )

        _, summary = masked_rmisu_finetune(
            updated_model=updated_model,
            frozen_model=frozen_model,
            retain_loader=retain_loader,
            forget_loader=forget_loader,
            config=config,
        )
        assert summary["num_loss_records"] == 2
        assert summary["mask_summary"]["num_modules"] == 1
        assert "forget_name_margin_loss" in summary["losses"][0]
        assert "forget_non_name_kl_loss" in summary["losses"][0]
        assert "intermediate_checkpoint_dir" in summary["losses"][0]
        assert output_path.exists()


def test_masked_rmisu_weighted_npo_smoke():
    torch.manual_seed(13)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        candidates_path = temp / "P_cand.jsonl"
        p_forget_path = temp / "P_forget.jsonl"
        weighted_path = temp / "P_weighted.jsonl"
        output_path = temp / "masked_rmisu_weighted_summary.json"
        _write_jsonl(
            candidates_path,
            [
                _candidate("weighted_forget", [_node(0, 2), _node(1, 3)]),
                _candidate("weighted_preserve", [_node(0, 4)]),
            ],
        )
        _write_jsonl(p_forget_path, [])
        _write_jsonl(
            weighted_path,
            [
                {
                    "path_id": "weighted_forget",
                    "forget_weight": 0.75,
                    "preserve_weight": 0.2,
                    "editable_score": 0.55,
                },
                {
                    "path_id": "weighted_preserve",
                    "forget_weight": 0.1,
                    "preserve_weight": 0.9,
                    "editable_score": -0.3,
                },
            ],
        )

        updated_model = ToyModel()
        frozen_model = copy.deepcopy(updated_model)
        retain_loader = [_batch(0), _batch(1)]
        forget_loader = [_batch(2), _batch(3)]
        config = MaskedRMisUConfig(
            candidate_paths_path=str(candidates_path),
            p_forget_path=str(p_forget_path),
            weighted_paths_path=str(weighted_path),
            use_weighted_mask=True,
            alpha=0.1,
            beta=0.1,
            llm_beta=0.1,
            vision_beta=0.0,
            shared_alpha=0.1,
            forget_name_ce_alpha=0.0,
            npo_alpha=0.1,
            npo_beta=0.2,
            retain_kl_alpha=0.1,
            retain_ce_alpha=0.1,
            tokenizer=ToyTokenizer(),
            learning_rate=1e-4,
            epochs=1,
            output_path=str(output_path),
            editable_module_kinds=("llm",),
        )

        _, summary = masked_rmisu_finetune(
            updated_model=updated_model,
            frozen_model=frozen_model,
            retain_loader=retain_loader,
            forget_loader=forget_loader,
            config=config,
        )
        assert summary["num_loss_records"] == 2
        assert summary["mask_summary"]["num_modules"] == 2
        assert summary["losses"][0]["npo_loss"] >= 0.0
        assert output_path.exists()


def main():
    test_mask_build_and_parameter_wrap()
    test_p_retain_excludes_editable_and_is_preserved()
    test_weighted_mask_builds_neuron_weights()
    test_masked_ssd_dampens_weighted_llm_rows()
    test_masked_ssd_dampens_down_proj_columns()
    test_vision_mask_build_and_parameter_wrap()
    test_vision_unlearn_dampen_mode()
    test_generic_activation_unlearn_mode()
    test_name_margin_and_non_name_mask_helpers()
    test_sequence_dpo_preference_loss_helper()
    test_masked_rmisu_finetune_smoke()
    test_masked_rmisu_v2_llm_only_smoke()
    test_masked_rmisu_weighted_npo_smoke()
    print("Step 7 masked RMisU tests passed.")


if __name__ == "__main__":
    main()
