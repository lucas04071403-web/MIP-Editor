from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from causal_mip.editing.masked_rmisu import (
    PathNeuronMask,
    _normalize_module_kinds,
    _parent_module_name,
    build_path_neuron_masks,
)
from causal_mip.interventions.hooks import get_module
from partial_linear import PartialLinear


@dataclass
class MaskedSSDConfig:
    candidate_paths_path: str
    p_forget_path: str
    weighted_paths_path: str | None = None
    use_weighted_mask: bool = False
    p_shared_path: str | None = None
    p_retain_path: str | None = None
    gamma: float = 0.2
    min_damp: float = 0.7
    gamma_vision: float = 0.05
    min_damp_vision: float = 0.9
    target_projections: tuple[str, ...] = ("up_proj", "gate_proj")
    editable_module_kinds: tuple[str, ...] | None = None
    output_path: str | None = None
    checkpoint_dir: str | None = None
    save: bool = True
    strict: bool = False


def _linear_for_dampening(module: nn.Module) -> nn.Module:
    if isinstance(module, PartialLinear):
        return module.merge_to_linear()
    if not hasattr(module, "weight"):
        raise TypeError(f"Expected a linear-like module with weight, got {type(module)}")
    weight = getattr(module, "weight")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise TypeError(f"Expected a 2D linear-like weight, got {type(module)}")
    return module


def _damp_factor(mask: PathNeuronMask, neuron: int, gamma: float, min_damp: float) -> float:
    score = max(0.0, float(mask.unlearn_weight_for(neuron)))
    damp = 1.0 - float(gamma) * score
    return max(float(min_damp), min(1.0, damp))


def _dampen_projection_rows(
    projection: nn.Module,
    neurons: list[int],
    damp_factors: dict[int, float],
) -> dict[str, Any]:
    projection = _linear_for_dampening(projection)
    weight = getattr(projection, "weight")
    out_features = int(weight.shape[0])
    valid_neurons = [int(neuron) for neuron in neurons if 0 <= int(neuron) < out_features]
    skipped_neurons = [int(neuron) for neuron in neurons if int(neuron) not in valid_neurons]
    if not valid_neurons:
        return {
            "num_dampened_neurons": 0,
            "dampened_neurons": [],
            "skipped_neurons": skipped_neurons,
            "min_factor": None,
            "max_factor": None,
        }

    factors = torch.tensor(
        [float(damp_factors[neuron]) for neuron in valid_neurons],
        device=weight.device,
        dtype=weight.dtype,
    )
    row_index = torch.tensor(valid_neurons, device=weight.device, dtype=torch.long)
    with torch.no_grad():
        weight.index_copy_(0, row_index, weight.index_select(0, row_index) * factors.unsqueeze(1))
        bias = getattr(projection, "bias", None)
        if bias is not None:
            bias.index_copy_(0, row_index, bias.index_select(0, row_index) * factors)

    return {
        "num_dampened_neurons": len(valid_neurons),
        "dampened_neurons": valid_neurons,
        "skipped_neurons": skipped_neurons,
        "min_factor": min(float(damp_factors[neuron]) for neuron in valid_neurons),
        "max_factor": max(float(damp_factors[neuron]) for neuron in valid_neurons),
    }


def _dampen_projection_columns(
    projection: nn.Module,
    neurons: list[int],
    damp_factors: dict[int, float],
) -> dict[str, Any]:
    projection = _linear_for_dampening(projection)
    weight = getattr(projection, "weight")
    in_features = int(weight.shape[1])
    valid_neurons = [int(neuron) for neuron in neurons if 0 <= int(neuron) < in_features]
    skipped_neurons = [int(neuron) for neuron in neurons if int(neuron) not in valid_neurons]
    if not valid_neurons:
        return {
            "num_dampened_neurons": 0,
            "dampened_neurons": [],
            "skipped_neurons": skipped_neurons,
            "min_factor": None,
            "max_factor": None,
        }

    factors = torch.tensor(
        [float(damp_factors[neuron]) for neuron in valid_neurons],
        device=weight.device,
        dtype=weight.dtype,
    )
    col_index = torch.tensor(valid_neurons, device=weight.device, dtype=torch.long)
    with torch.no_grad():
        weight.index_copy_(1, col_index, weight.index_select(1, col_index) * factors.unsqueeze(0))

    return {
        "num_dampened_neurons": len(valid_neurons),
        "dampened_neurons": valid_neurons,
        "skipped_neurons": skipped_neurons,
        "min_factor": min(float(damp_factors[neuron]) for neuron in valid_neurons),
        "max_factor": max(float(damp_factors[neuron]) for neuron in valid_neurons),
    }


def apply_masked_ssd_dampening(
    model: nn.Module,
    masks: dict[str, PathNeuronMask],
    config: MaskedSSDConfig,
) -> dict[str, Any]:
    editable_kinds = _normalize_module_kinds(config.editable_module_kinds)
    summary: dict[str, Any] = {
        "method": "masked_ssd",
        "gamma": float(config.gamma),
        "min_damp": float(config.min_damp),
        "gamma_vision": float(config.gamma_vision),
        "min_damp_vision": float(config.min_damp_vision),
        "target_projections": list(config.target_projections),
        "editable_module_kinds": sorted(editable_kinds) if editable_kinds is not None else ["all"],
        "num_modules": 0,
        "num_dampened_neurons": 0,
        "num_parameter_tensors": 0,
        "modules": [],
        "skipped_modules": [],
    }

    for down_proj_name, mask in sorted(masks.items()):
        if editable_kinds is not None and mask.module_kind not in editable_kinds:
            summary["skipped_modules"].append(
                {"module": down_proj_name, "reason": "module_kind_filtered", "module_kind": mask.module_kind}
            )
            continue

        editable = sorted(mask.editable_neurons)
        if not editable:
            summary["skipped_modules"].append({"module": down_proj_name, "reason": "no_editable_neurons"})
            continue

        gamma = float(config.gamma_vision) if mask.module_kind == "vision" else float(config.gamma)
        min_damp = float(config.min_damp_vision) if mask.module_kind == "vision" else float(config.min_damp)
        damp_factors = {neuron: _damp_factor(mask, neuron, gamma=gamma, min_damp=min_damp) for neuron in editable}

        mlp_name = _parent_module_name(down_proj_name)
        try:
            mlp = get_module(model, mlp_name)
        except KeyError:
            if config.strict:
                raise
            summary["skipped_modules"].append({"module": down_proj_name, "reason": "module_not_found"})
            continue

        projection_summaries = []
        module_neurons: set[int] = set()
        for projection_name in config.target_projections:
            if not hasattr(mlp, projection_name):
                if config.strict:
                    raise KeyError(f"{mlp_name}.{projection_name} not found")
                projection_summaries.append({"projection": projection_name, "reason": "projection_not_found"})
                continue
            projection = getattr(mlp, projection_name)
            if projection_name == "down_proj":
                projection_summary = _dampen_projection_columns(projection, editable, damp_factors)
                projection_summary["axis"] = "column"
            else:
                projection_summary = _dampen_projection_rows(projection, editable, damp_factors)
                projection_summary["axis"] = "row"
            projection_summary["projection"] = projection_name
            projection_summaries.append(projection_summary)
            if projection_summary["num_dampened_neurons"] > 0:
                summary["num_parameter_tensors"] += 1
                module_neurons.update(projection_summary["dampened_neurons"])

        if not module_neurons:
            summary["skipped_modules"].append({"module": down_proj_name, "reason": "no_valid_projection_rows"})
            continue

        summary["num_modules"] += 1
        summary["num_dampened_neurons"] += len(module_neurons)
        summary["modules"].append(
            {
                **mask.to_summary(),
                "editable_neurons": editable,
                "damp_factors": {str(key): value for key, value in sorted(damp_factors.items())},
                "projections": projection_summaries,
            }
        )

    return summary


def masked_ssd_dampen(
    model: nn.Module,
    config: MaskedSSDConfig,
) -> tuple[nn.Module, dict[str, Any]]:
    masks = build_path_neuron_masks(
        candidate_paths_path=config.candidate_paths_path,
        p_forget_path=config.p_forget_path,
        p_shared_path=config.p_shared_path,
        p_retain_path=config.p_retain_path,
        strict=config.strict,
        editable_module_kinds=config.editable_module_kinds,
        weighted_paths_path=config.weighted_paths_path,
        use_weighted_mask=config.use_weighted_mask,
    )
    summary = apply_masked_ssd_dampening(model, masks, config)
    if summary["num_dampened_neurons"] <= 0:
        raise ValueError("No parameters were dampened by masked SSD")

    if config.save and config.checkpoint_dir is not None:
        checkpoint_dir = Path(config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(checkpoint_dir))
        summary["checkpoint_dir"] = str(checkpoint_dir)

    if config.output_path is not None:
        output = Path(config.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

    return model, summary


def parse_target_projections(value: Iterable[str] | str | None) -> tuple[str, ...]:
    if value is None:
        return ("up_proj", "gate_proj")
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",")]
    else:
        items = [str(item).strip() for item in value]
    projections = tuple(item for item in items if item)
    return projections or ("up_proj", "gate_proj")
