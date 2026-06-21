import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from cope_interventions import PathIntervention


@dataclass
class PathCandidate:
    modality: str
    layer: int
    neuron_ids: list[int]
    attribution_score: float
    source: str


def _load_tensor(path: Path) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Influential path cache not found: {path}")
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a torch.Tensor in {path}, got {type(tensor)}")
    if tensor.ndim != 3:
        raise ValueError(f"Expected a 3D tensor in {path}, got shape {tuple(tensor.shape)}")
    return tensor


def _resolve_cache_path(args, prefix: str) -> Path:
    path_dir = Path(args.path_path)
    forget_path = path_dir / f"{prefix}_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt"
    if forget_path.exists():
        return forget_path

    all_path = path_dir / f"{prefix}_all_{args.dataset}_{args.model}.pt"
    if all_path.exists():
        return all_path

    raise FileNotFoundError(
        f"Could not find {prefix} cache for dataset={args.dataset}, "
        f"forget_ratio={args.forget_ratio}, model={args.model} under {path_dir}"
    )


def _aggregate_scores(score_tensor: torch.Tensor, aggregation: str) -> torch.Tensor:
    score_tensor = score_tensor.float()
    if aggregation == "sum":
        return score_tensor.sum(dim=0)
    if aggregation == "mean":
        return score_tensor.mean(dim=0)
    if aggregation == "abs_sum":
        return score_tensor.abs().sum(dim=0)
    if aggregation == "abs_mean":
        return score_tensor.abs().mean(dim=0)
    raise ValueError(f"Unknown score aggregation: {aggregation}")


def _top_neuron_candidates(
    layer_scores: torch.Tensor,
    modality: str,
    source: str,
    top_neurons_per_layer: int,
) -> list[PathCandidate]:
    candidates = []
    num_layers, num_neurons = layer_scores.shape
    k = max(1, min(top_neurons_per_layer, num_neurons))

    for layer in range(num_layers):
        values, indices = torch.topk(layer_scores[layer], k=k, dim=-1)
        for value, neuron_id in zip(values.tolist(), indices.tolist()):
            candidates.append(
                PathCandidate(
                    modality=modality,
                    layer=layer,
                    neuron_ids=[int(neuron_id)],
                    attribution_score=float(value),
                    source=source,
                )
            )
    return candidates


def group_candidates_by_layer(
    candidates: list[PathCandidate],
    topm_per_layer: int,
    group_size: int = 5,
) -> list[PathCandidate]:
    grouped: dict[tuple[str, str, int], list[PathCandidate]] = {}
    for candidate in candidates:
        key = (candidate.modality, candidate.source, candidate.layer)
        grouped.setdefault(key, []).append(candidate)

    path_groups = []
    for (modality, source, layer), layer_candidates in sorted(grouped.items()):
        layer_candidates = sorted(
            layer_candidates,
            key=lambda candidate: candidate.attribution_score,
            reverse=True,
        )
        for group_id in range(topm_per_layer):
            start = group_id * group_size
            end = start + group_size
            members = layer_candidates[start:end]
            if not members:
                break
            path_groups.append(
                PathCandidate(
                    modality=modality,
                    layer=layer,
                    neuron_ids=[neuron_id for member in members for neuron_id in member.neuron_ids],
                    attribution_score=float(sum(member.attribution_score for member in members)),
                    source=source,
                )
            )
    return path_groups


def sample_random_candidates_like(
    candidates: list[PathCandidate],
    neuron_counts: dict[tuple[str, int], int] | None = None,
    seed: int = 42,
) -> list[PathCandidate]:
    rng = random.Random(seed)
    fallback_counts: dict[tuple[str, int], int] = {}
    for candidate in candidates:
        key = (candidate.modality, candidate.layer)
        fallback_counts[key] = max(
            fallback_counts.get(key, 0),
            max(candidate.neuron_ids, default=-1) + 1,
        )

    random_candidates = []
    for candidate in candidates:
        key = (candidate.modality, candidate.layer)
        neuron_count = None if neuron_counts is None else neuron_counts.get(key)
        if neuron_count is None:
            neuron_count = fallback_counts[key]
        group_size = len(candidate.neuron_ids)
        if group_size <= neuron_count:
            neuron_ids = rng.sample(range(neuron_count), group_size)
        else:
            neuron_ids = [rng.randrange(neuron_count) for _ in range(group_size)]

        random_candidates.append(
            PathCandidate(
                modality=candidate.modality,
                layer=candidate.layer,
                neuron_ids=[int(neuron_id) for neuron_id in neuron_ids],
                attribution_score=0.0,
                source="random",
            )
        )
    return random_candidates


def _build_candidates(args):
    topm_per_layer = getattr(args, "cope_topm_per_layer", 2)
    group_size = getattr(args, "cope_candidate_group_size", 5)
    aggregation = getattr(args, "cope_candidate_score_aggregation", "sum")
    top_neurons_per_layer = topm_per_layer * group_size

    source_specs = [
        ("visual", "fisher", "multi_fisher"),
        ("text", "ig", "text_ja"),
    ]
    candidates = []
    source_files = {}
    neuron_counts = {}

    for modality, source, prefix in source_specs:
        path = _resolve_cache_path(args, prefix)
        score_tensor = _load_tensor(path)
        layer_scores = _aggregate_scores(score_tensor, aggregation)
        if layer_scores.ndim != 2:
            raise ValueError(f"Expected aggregated scores to be 2D, got {tuple(layer_scores.shape)}")

        num_layers, num_neurons = layer_scores.shape
        for layer in range(num_layers):
            neuron_counts[(modality, layer)] = num_neurons

        singleton_candidates = _top_neuron_candidates(
            layer_scores=layer_scores,
            modality=modality,
            source=source,
            top_neurons_per_layer=top_neurons_per_layer,
        )
        candidates.extend(
            group_candidates_by_layer(
                singleton_candidates,
                topm_per_layer=topm_per_layer,
                group_size=group_size,
            )
        )
        source_files[modality] = {
            "source": source,
            "path": str(path),
            "shape": list(score_tensor.shape),
        }

    return candidates, source_files, neuron_counts


def _candidate_from_dict(data: dict) -> PathCandidate:
    return PathCandidate(
        modality=data["modality"],
        layer=int(data["layer"]),
        neuron_ids=[int(neuron_id) for neuron_id in data["neuron_ids"]],
        attribution_score=float(data["attribution_score"]),
        source=data["source"],
    )


def _candidate_to_dict(candidate: PathCandidate | dict) -> dict:
    if isinstance(candidate, dict):
        return {
            "modality": candidate["modality"],
            "layer": int(candidate["layer"]),
            "neuron_ids": [int(neuron_id) for neuron_id in candidate["neuron_ids"]],
            "attribution_score": float(candidate["attribution_score"]),
            "source": candidate["source"],
        }
    return asdict(candidate)


def load_candidates_json(path: str | Path, include_random: bool = False) -> list[PathCandidate]:
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    candidates = [_candidate_from_dict(item) for item in payload.get("candidates", [])]
    if include_random:
        candidates.extend(_candidate_from_dict(item) for item in payload.get("random_candidates", []))
    return candidates


def _move_batch_to_device(batch, device):
    moved = []
    for item in batch:
        if torch.is_tensor(item):
            moved.append(item.to(device))
        else:
            moved.append(item)
    return tuple(moved)


def _forward_loss(model, batch, args):
    batch = _move_batch_to_device(batch, args.device)
    if "Qwen" in args.model:
        input_ids, attention_mask, pixel_values, grid_thw, labels, _ = batch
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
            kwargs["image_grid_thw"] = grid_thw
        output = model(**kwargs)
        return output.loss

    if "llava" in args.model:
        input_ids, attention_mask, pixel_values, labels, _ = batch
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
        output = model(**kwargs)
        return output.loss

    inputs, _ = batch
    for key, value in inputs.items():
        if torch.is_tensor(value):
            inputs[key] = value.to(args.device)
    output = model(**inputs)
    return output.loss


@torch.no_grad()
def average_teacher_forced_loss(model, data_loader, args, max_batches: int | None = None) -> float:
    losses = []
    model.eval()
    for batch_idx, batch in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        loss = _forward_loss(model, batch, args)
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise ValueError("Cannot score an empty data loader")
    return sum(losses) / len(losses)


def _score_batch_limits(args) -> tuple[int | None, int | None]:
    default_max_batches = getattr(args, "cope_score_max_batches", 1)
    forget_max_batches = getattr(args, "cope_causal_batches", 0) or default_max_batches
    retain_max_batches = getattr(args, "cope_retain_batches", 0) or default_max_batches
    return forget_max_batches, retain_max_batches


def score_candidate_causal_effect(
    model,
    candidate,
    forget_loader,
    retain_loader,
    args,
    base_losses: tuple[float, float] | None = None,
) -> dict:
    candidate_dict = _candidate_to_dict(candidate)
    forget_max_batches, retain_max_batches = _score_batch_limits(args)
    eps = getattr(args, "cope_selectivity_eps", 1e-6)

    if base_losses is None:
        forget_base_loss = average_teacher_forced_loss(
            model,
            forget_loader,
            args,
            max_batches=forget_max_batches,
        )
        retain_base_loss = average_teacher_forced_loss(
            model,
            retain_loader,
            args,
            max_batches=retain_max_batches,
        )
    else:
        forget_base_loss, retain_base_loss = base_losses
    with PathIntervention(
        model,
        [candidate_dict],
        mode=getattr(args, "cope_intervention", "zero"),
        alpha=getattr(args, "cope_dampen_alpha", 0.0),
        token_policy=getattr(args, "cope_token_policy", "first"),
    ):
        forget_intervened_loss = average_teacher_forced_loss(
            model,
            forget_loader,
            args,
            max_batches=forget_max_batches,
        )
        retain_intervened_loss = average_teacher_forced_loss(
            model,
            retain_loader,
            args,
            max_batches=retain_max_batches,
        )

    ce_f = forget_intervened_loss - forget_base_loss
    ce_r = retain_intervened_loss - retain_base_loss
    selectivity = ce_f / (abs(ce_r) + eps)

    return {
        **candidate_dict,
        "forget_base_loss": forget_base_loss,
        "forget_intervened_loss": forget_intervened_loss,
        "retain_base_loss": retain_base_loss,
        "retain_intervened_loss": retain_intervened_loss,
        "CE_f": ce_f,
        "CE_r": ce_r,
        "selectivity": selectivity,
    }


def rank_candidates_by_selectivity(scores: list[dict]) -> list[dict]:
    return sorted(
        scores,
        key=lambda item: (item["selectivity"], item["CE_f"], -abs(item["CE_r"])),
        reverse=True,
    )


def _select_candidates_for_scoring(candidates, args):
    limit = getattr(args, "cope_score_max_candidates", 0)
    random_limit = getattr(args, "cope_score_max_random_candidates", limit)
    sampling_mode = getattr(args, "cope_score_sampling_mode", "sequential")
    regular_candidates = [
        candidate for candidate in candidates
        if _candidate_to_dict(candidate)["source"] != "random"
    ]
    random_candidates = [
        candidate for candidate in candidates
        if _candidate_to_dict(candidate)["source"] == "random"
    ]

    regular_candidates = _limit_candidates(
        regular_candidates,
        limit,
        sampling_mode=sampling_mode,
    )
    random_candidates = _limit_candidates(
        random_candidates,
        random_limit,
        sampling_mode=sampling_mode,
    )
    return regular_candidates + random_candidates


def _limit_candidates(candidates, limit: int, sampling_mode: str):
    if not limit or limit <= 0 or len(candidates) <= limit:
        return candidates
    if sampling_mode == "sequential":
        return candidates[:limit]
    if sampling_mode == "balanced_by_modality":
        return _round_robin_by_field(candidates, limit, field="modality")
    raise ValueError(f"Unsupported COPE candidate sampling mode: {sampling_mode}")


def _round_robin_by_field(candidates, limit: int, field: str):
    grouped = {}
    order = []
    for candidate in candidates:
        value = _candidate_to_dict(candidate)[field]
        if value not in grouped:
            grouped[value] = []
            order.append(value)
        grouped[value].append(candidate)

    preferred_order = [value for value in ("visual", "text") if value in grouped]
    preferred_order.extend(value for value in order if value not in preferred_order)

    positions = {value: 0 for value in preferred_order}
    selected = []
    while len(selected) < limit:
        added = False
        for value in preferred_order:
            position = positions[value]
            if position >= len(grouped[value]):
                continue
            selected.append(grouped[value][position])
            positions[value] = position + 1
            added = True
            if len(selected) >= limit:
                break
        if not added:
            break
    return selected


def score_all_candidates(model, candidates, forget_loader, retain_loader, args) -> list[dict]:
    selected_candidates = _select_candidates_for_scoring(candidates, args)
    forget_max_batches, retain_max_batches = _score_batch_limits(args)
    forget_base_loss = average_teacher_forced_loss(
        model,
        forget_loader,
        args,
        max_batches=forget_max_batches,
    )
    retain_base_loss = average_teacher_forced_loss(
        model,
        retain_loader,
        args,
        max_batches=retain_max_batches,
    )
    base_losses = (forget_base_loss, retain_base_loss)
    scores = []
    desc = f"COPE causal scoring {getattr(args, 'cope_intervention', 'zero')}"
    for candidate in tqdm(selected_candidates, desc=desc):
        scores.append(
            score_candidate_causal_effect(
                model=model,
                candidate=candidate,
                forget_loader=forget_loader,
                retain_loader=retain_loader,
                args=args,
                base_losses=base_losses,
            )
        )
    return rank_candidates_by_selectivity(scores)


def summarize_causal_scores(scores: list[dict]) -> dict:
    regular_scores = [score for score in scores if score["source"] != "random"]
    random_scores = [score for score in scores if score["source"] == "random"]

    def mean_value(items, key):
        if not items:
            return None
        return sum(item[key] for item in items) / len(items)

    top_k = min(5, len(regular_scores))
    top_regular = regular_scores[:top_k]
    return {
        "candidate_count": len(regular_scores),
        "random_candidate_count": len(random_scores),
        "top_candidate_mean_selectivity": mean_value(top_regular, "selectivity"),
        "random_mean_selectivity": mean_value(random_scores, "selectivity"),
        "top_candidate_mean_CE_f": mean_value(top_regular, "CE_f"),
        "random_mean_CE_f": mean_value(random_scores, "CE_f"),
    }


def export_causal_scores(model, candidates, forget_loader, retain_loader, args) -> tuple[Path, list[dict]]:
    output_dir = Path(args.output_file_path) / "cope_diagnostics" / args.this_run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "causal_scores.jsonl"
    summary_path = output_dir / "causal_scores_summary.json"

    scores = score_all_candidates(model, candidates, forget_loader, retain_loader, args)
    with output_path.open("w", encoding="utf-8") as f:
        for item in scores:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summarize_causal_scores(scores), f, ensure_ascii=False, indent=2)
    return output_path, scores


def load_mip_candidates(args) -> list[PathCandidate]:
    candidates, _, _ = _build_candidates(args)
    return candidates


def export_mip_candidates(args) -> tuple[Path, dict]:
    candidates, source_files, neuron_counts = _build_candidates(args)
    random_candidates = sample_random_candidates_like(
        candidates,
        neuron_counts=neuron_counts,
        seed=getattr(args, "cope_random_seed", 42),
    )

    output_dir = Path(args.output_file_path) / "cope_diagnostics" / args.this_run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "candidates.json"

    payload = {
        "schema_version": 1,
        "run_id": args.this_run_id,
        "dataset": args.dataset,
        "forget_ratio": args.forget_ratio,
        "model": args.model,
        "topm_per_layer": getattr(args, "cope_topm_per_layer", 2),
        "candidate_group_size": getattr(args, "cope_candidate_group_size", 5),
        "score_aggregation": getattr(args, "cope_candidate_score_aggregation", "sum"),
        "source_files": source_files,
        "candidates": [asdict(candidate) for candidate in candidates],
        "random_candidates": [asdict(candidate) for candidate in random_candidates],
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return output_path, payload
