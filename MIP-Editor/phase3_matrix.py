import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from cope_interventions import PathIntervention
from cope_path_scoring import (
    _aggregate_scores,
    _load_tensor,
    _move_batch_to_device,
    _resolve_cache_path,
    load_mip_candidates,
)
from utils import (
    ffn_at_layer,
    get_language_model_num_layers,
    get_vision_model_num_layers,
    vb_at_layer,
)


_TOKENIZER = None


def set_phase3_matrix_tokenizer(tokenizer):
    global _TOKENIZER
    _TOKENIZER = tokenizer


def run_phase3_matrix(model, forget_loader, retain_loader, args):
    mode = getattr(args, "phase3_matrix_mode", "salun_score_hook_only")
    if mode == "salun_score_hook_only":
        selected_paths, scores = _salun_score_paths(model, forget_loader, retain_loader, args)
    elif mode == "ssd_dampen_hook_only":
        selected_paths, scores = _ssd_score_paths(args)
    elif mode == "selective_prune_hook_only":
        selected_paths, scores = _selective_prune_paths(args)
    else:
        raise ValueError(f"Unsupported phase3 matrix mode: {mode}")

    diagnostics = _save_matrix_diagnostics(selected_paths, scores, args)
    print(f"Phase3 matrix {mode} selected {len(selected_paths)} paths")
    print(f"Phase3 matrix diagnostics saved to {diagnostics['summary_path']}")

    if not selected_paths:
        raise ValueError(f"Phase3 matrix mode {mode} selected no paths")

    intervention_mode = "dampen" if mode == "ssd_dampen_hook_only" else "zero"
    intervention_alpha = getattr(args, "phase3_matrix_ssd_alpha", 0.0)
    intervention = PathIntervention(
        model,
        selected_paths,
        mode=intervention_mode,
        alpha=intervention_alpha,
        token_policy=getattr(args, "cope_token_policy", "all"),
    )
    intervention.__enter__()
    model._cope_persist_intervention = intervention
    return model


def _salun_score_paths(model, forget_loader, retain_loader, args):
    forget_scores = _collect_activation_grad_scores(
        model,
        forget_loader,
        args,
        max_batches=getattr(args, "phase3_matrix_saliency_batches", 2),
        source=getattr(args, "phase3_matrix_saliency_source", "mixed"),
    )
    retain_scores = _collect_activation_grad_scores(
        model,
        retain_loader,
        args,
        max_batches=getattr(args, "phase3_matrix_retain_batches", 2),
        source=getattr(args, "phase3_matrix_saliency_source", "mixed"),
    )

    eps = getattr(args, "phase3_matrix_saliency_eps", 1e-8)
    score_items = []
    grouped = []
    group_size = getattr(args, "cope_candidate_group_size", 5)
    topm_per_layer = getattr(args, "phase3_matrix_topm_per_layer", getattr(args, "cope_topm_per_layer", 4))
    top_neurons = topm_per_layer * group_size

    for modality in ("visual", "text"):
        modality_scores = forget_scores[modality] / (retain_scores[modality] + eps)
        num_layers, num_neurons = modality_scores.shape
        k = max(1, min(top_neurons, num_neurons))
        singleton_candidates = []
        for layer in range(num_layers):
            values, indices = torch.topk(modality_scores[layer], k=k, dim=-1)
            for value, neuron_id in zip(values.tolist(), indices.tolist()):
                forget_value = float(forget_scores[modality][layer, neuron_id])
                retain_value = float(retain_scores[modality][layer, neuron_id])
                singleton_candidates.append(
                    _candidate(
                        modality=modality,
                        layer=layer,
                        neuron_ids=[int(neuron_id)],
                        attribution_score=float(value),
                        source="salun_grad_ratio",
                        saliency_forget=forget_value,
                        saliency_retain=retain_value,
                        saliency_ratio=float(value),
                    )
                )
                score_items.append(singleton_candidates[-1])
        grouped.extend(_group_candidates_by_layer(singleton_candidates, topm_per_layer, group_size))

    grouped = [_candidate_to_dict(item) for item in grouped]
    grouped = sorted(grouped, key=lambda item: item["attribution_score"], reverse=True)
    selected = _select_by_budget(grouped, getattr(args, "cope_budget", 256))
    return selected, sorted(score_items, key=lambda item: item["attribution_score"], reverse=True)


def _collect_activation_grad_scores(model, data_loader, args, max_batches: int, source: str):
    model.train()
    model.zero_grad(set_to_none=True)
    device = args.device
    text_layers = get_language_model_num_layers(model)
    visual_layers = get_vision_model_num_layers(model)
    text_scores = None
    visual_scores = None
    handles = []
    captured = []

    def make_hook(modality, layer):
        def hook(module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_grad_enabled():
                return
            activation = inputs[0]
            activation.retain_grad()
            captured.append((modality, layer, activation))
        return hook

    for layer in range(text_layers):
        handles.append(ffn_at_layer(model, layer).down_proj.register_forward_pre_hook(make_hook("text", layer)))
    for layer in range(visual_layers):
        module = _visual_down_proj(model, layer)
        handles.append(module.register_forward_pre_hook(make_hook("visual", layer)))

    try:
        for batch_idx, batch in enumerate(data_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            captured.clear()
            batch = _move_batch_to_device(batch, device)
            loss = _matrix_loss(model, batch, args, source)
            loss.backward()

            for modality, layer, activation in captured:
                if activation.grad is None:
                    continue
                score = (activation.detach() * activation.grad.detach()).abs()
                while score.dim() > 2:
                    score = score.sum(dim=0)
                if score.dim() == 2:
                    score = score.sum(dim=0)
                score = score.float().cpu()
                if modality == "text":
                    if text_scores is None:
                        text_scores = torch.zeros(text_layers, score.numel())
                    text_scores[layer, : score.numel()] += score
                else:
                    if visual_scores is None:
                        visual_scores = torch.zeros(visual_layers, score.numel())
                    visual_scores[layer, : score.numel()] += score

            model.zero_grad(set_to_none=True)
    finally:
        for handle in handles:
            handle.remove()
        model.eval()

    if text_scores is None or visual_scores is None:
        raise ValueError("Failed to collect activation-gradient saliency scores")
    return {"text": text_scores, "visual": visual_scores}


def _matrix_loss(model, batch, args, source: str):
    if source == "answer_tokens":
        return _teacher_forced_loss(model, batch, args)
    if source == "option_margin":
        return _clear_option_margin_loss(model, batch, args)
    if source == "mixed":
        return _teacher_forced_loss(model, batch, args) + _clear_option_margin_loss(model, batch, args)
    raise ValueError(f"Unsupported phase3 matrix saliency source: {source}")


def _teacher_forced_loss(model, batch, args):
    if "Qwen" in args.model:
        input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
            kwargs["image_grid_thw"] = grid_thw
        return model(**kwargs).loss
    if "llava" in args.model:
        input_ids, attention_mask, pixel_values, labels, _ = batch
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
        return model(**kwargs).loss
    raise ValueError(f"Unsupported model for phase3 matrix loss: {args.model}")


def _clear_option_margin_loss(model, batch, args):
    if "clear" not in args.dataset:
        return _teacher_forced_loss(model, batch, args)
    if "Qwen" not in args.model:
        return _teacher_forced_loss(model, batch, args)

    input_ids, attention_mask, pixel_values, grid_thw, _, samples = batch
    if not samples:
        return _teacher_forced_loss(model, batch, args)

    labels = input_ids.clone()
    labels[:] = -100
    tokenizer = _TOKENIZER
    if tokenizer is None:
        raise ValueError("phase3 matrix option-margin scoring requires a tokenizer")

    for row, sample in enumerate(samples):
        correct = str(sample.get("answer") or sample.get("caption") or "")
        options = list(sample.get("perturbed_captions") or [])
        options.append(correct)
        option_token_ids = []
        for option in options:
            encoded = tokenizer(option, add_special_tokens=False).input_ids
            if not encoded:
                continue
            option_token_ids.extend(encoded)
        if not option_token_ids:
            labels[row] = input_ids[row]
            continue
        mask = torch.zeros_like(input_ids[row], dtype=torch.bool)
        for token_id in set(option_token_ids):
            mask |= input_ids[row].eq(int(token_id))
        if mask.any():
            labels[row, mask] = input_ids[row, mask]
        else:
            labels[row] = input_ids[row]

    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values
        kwargs["image_grid_thw"] = grid_thw
    return model(**kwargs).loss


def _ssd_score_paths(args):
    forget_visual = _aggregate_scores(_load_tensor(_resolve_cache_path(args, "multi_fisher")), "abs_sum")
    forget_text = _aggregate_scores(_load_tensor(_resolve_cache_path(args, "text_ja")), "abs_sum")
    retain_visual = _load_retain_proxy(args, "multi_fisher", forget_visual)
    retain_text = _load_retain_proxy(args, "text_ja", forget_text)
    eps = getattr(args, "phase3_matrix_saliency_eps", 1e-8)
    return _paths_from_score_tensors(
        {
            "visual": forget_visual / (retain_visual + eps),
            "text": forget_text / (retain_text + eps),
        },
        source="ssd_fisher_ratio",
        args=args,
    )


def _load_retain_proxy(args, prefix: str, fallback: torch.Tensor):
    path_dir = Path(args.path_path)
    candidates = [
        path_dir / f"{prefix}_retain{100 - args.forget_ratio}_{args.dataset}_{args.model}.pt",
        path_dir / f"{prefix}_all_{args.dataset}_{args.model}.pt",
    ]
    for path in candidates:
        if path.exists():
            return _aggregate_scores(_load_tensor(path), "abs_sum")
    return torch.ones_like(fallback)


def _selective_prune_paths(args):
    candidates = [_candidate_to_dict(candidate) for candidate in load_mip_candidates(args)]
    if getattr(args, "phase3_matrix_prune_source", "attribution") == "random":
        rng = random.Random(getattr(args, "cope_random_seed", 42))
        rng.shuffle(candidates)
    else:
        candidates = sorted(candidates, key=lambda item: item["attribution_score"], reverse=True)
    selected = _select_by_budget(candidates, getattr(args, "phase3_matrix_prune_budget", getattr(args, "cope_budget", 512)))
    return selected, candidates


def _paths_from_score_tensors(score_tensors: dict[str, torch.Tensor], source: str, args):
    group_size = getattr(args, "cope_candidate_group_size", 5)
    topm_per_layer = getattr(args, "phase3_matrix_topm_per_layer", getattr(args, "cope_topm_per_layer", 4))
    top_neurons = topm_per_layer * group_size
    score_items = []
    grouped = []

    for modality, scores in score_tensors.items():
        num_layers, num_neurons = scores.shape
        k = max(1, min(top_neurons, num_neurons))
        singleton_candidates = []
        for layer in range(num_layers):
            values, indices = torch.topk(scores[layer].float(), k=k, dim=-1)
            for value, neuron_id in zip(values.tolist(), indices.tolist()):
                singleton_candidates.append(
                    _candidate(
                        modality=modality,
                        layer=layer,
                        neuron_ids=[int(neuron_id)],
                        attribution_score=float(value),
                        source=source,
                    )
                )
                score_items.append(singleton_candidates[-1])
        grouped.extend(_group_candidates_by_layer(singleton_candidates, topm_per_layer, group_size))

    grouped = [_candidate_to_dict(item) for item in grouped]
    grouped = sorted(grouped, key=lambda item: item["attribution_score"], reverse=True)
    selected = _select_by_budget(grouped, getattr(args, "cope_budget", 256))
    return selected, sorted(score_items, key=lambda item: item["attribution_score"], reverse=True)


def _select_by_budget(paths, budget: int):
    selected = []
    used = 0
    for path in paths:
        path_size = len(path["neuron_ids"])
        if selected and used + path_size > budget:
            break
        selected.append(path)
        used += path_size
        if used >= budget:
            break
    return selected


def _group_candidates_by_layer(candidates, topm_per_layer: int, group_size: int):
    grouped = {}
    for candidate in candidates:
        key = (candidate["modality"], candidate["source"], int(candidate["layer"]))
        grouped.setdefault(key, []).append(candidate)

    path_groups = []
    for (modality, source, layer), layer_candidates in sorted(grouped.items()):
        layer_candidates = sorted(
            layer_candidates,
            key=lambda candidate: candidate["attribution_score"],
            reverse=True,
        )
        for group_id in range(topm_per_layer):
            start = group_id * group_size
            end = start + group_size
            members = layer_candidates[start:end]
            if not members:
                break
            path_groups.append(
                _candidate(
                    modality=modality,
                    layer=layer,
                    neuron_ids=[
                        neuron_id
                        for member in members
                        for neuron_id in member["neuron_ids"]
                    ],
                    attribution_score=sum(member["attribution_score"] for member in members),
                    source=source,
                )
            )
    return path_groups


def _save_matrix_diagnostics(selected_paths, scores, args):
    output_dir = Path(args.output_file_path) / "cope_diagnostics" / args.this_run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "phase3_matrix_scores.jsonl"
    selected_path = output_dir / "phase3_matrix_selected_paths.json"
    summary_path = output_dir / "phase3_matrix_summary.json"

    with scores_path.open("w", encoding="utf-8") as f:
        for score in scores:
            f.write(json.dumps(_candidate_to_dict(score), ensure_ascii=False) + "\n")
    with selected_path.open("w", encoding="utf-8") as f:
        json.dump(selected_paths, f, ensure_ascii=False, indent=2)

    summary = {
        "mode": getattr(args, "phase3_matrix_mode", ""),
        "saliency_source": getattr(args, "phase3_matrix_saliency_source", ""),
        "selected_path_count": len(selected_paths),
        "selected_neuron_count": sum(len(path["neuron_ids"]) for path in selected_paths),
        "selected_neuron_count_by_modality": _count_selected_neurons_by_modality(selected_paths),
        "budget": getattr(args, "cope_budget", 256),
        "prune_budget": getattr(args, "phase3_matrix_prune_budget", 0),
        "token_policy": getattr(args, "cope_token_policy", "all"),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return {
        "scores_path": str(scores_path),
        "selected_path": str(selected_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _visual_down_proj(model, layer):
    visual_block = vb_at_layer(model, layer)
    if hasattr(visual_block, "down_proj"):
        return visual_block.down_proj
    if hasattr(visual_block, "fc2"):
        return visual_block.fc2
    raise AttributeError(f"Could not locate visual down projection at layer {layer}")


def _candidate(modality, layer, neuron_ids, attribution_score, source, **extra):
    item = {
        "modality": modality,
        "layer": int(layer),
        "neuron_ids": [int(neuron_id) for neuron_id in neuron_ids],
        "attribution_score": float(attribution_score),
        "source": source,
    }
    item.update(extra)
    return item


def _candidate_to_dict(candidate):
    if isinstance(candidate, dict):
        return {
            **candidate,
            "layer": int(candidate["layer"]),
            "neuron_ids": [int(neuron_id) for neuron_id in candidate["neuron_ids"]],
            "attribution_score": float(candidate["attribution_score"]),
        }
    return {
        "modality": candidate.modality,
        "layer": int(candidate.layer),
        "neuron_ids": [int(neuron_id) for neuron_id in candidate.neuron_ids],
        "attribution_score": float(candidate.attribution_score),
        "source": candidate.source,
    }


def _count_selected_neurons_by_modality(selected_paths):
    counts = {}
    for path in selected_paths:
        modality = path["modality"]
        counts[modality] = counts.get(modality, 0) + len(path["neuron_ids"])
    return counts
