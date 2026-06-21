import json
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cope_interventions import PathIntervention
from cope_path_scoring import load_candidates_json, load_mip_candidates, score_all_candidates
from train_eval import adaptive_rmu_finetune
from utils import freeze_parameters, get_language_model_num_layers, get_vision_model_num_layers


class LimitedDataLoader:
    def __init__(self, data_loader, max_batches):
        self.data_loader = data_loader
        self.max_batches = max_batches

    def __iter__(self):
        for idx, batch in enumerate(self.data_loader):
            if self.max_batches is not None and idx >= self.max_batches:
                break
            yield batch

    def __len__(self):
        if self.max_batches is None:
            return len(self.data_loader)
        return min(len(self.data_loader), self.max_batches)


def select_paths(causal_scores: list[dict], args) -> list[dict]:
    min_ce_f = getattr(args, "cope_min_ce_f", 0.0)
    min_selectivity = getattr(args, "cope_min_selectivity", float("-inf"))
    budget = getattr(args, "cope_budget", 256)
    budget_mode = getattr(args, "cope_budget_mode", "top_global")

    candidates = [
        score for score in causal_scores
        if score.get("source") != "random"
        and score["CE_f"] >= min_ce_f
        and score["selectivity"] >= min_selectivity
    ]

    if budget_mode != "top_global":
        raise ValueError(f"Unsupported COPE-MIP budget mode: {budget_mode}")

    selected = []
    used_budget = 0
    for score in candidates:
        path_size = len(score["neuron_ids"])
        if selected and used_budget + path_size > budget:
            break
        if path_size > budget and not selected:
            selected.append(score)
            break
        selected.append(score)
        used_budget += path_size

    return selected


def freeze_parameters_for_selected_paths(model, selected_paths):
    visual_paths = [[] for _ in range(get_vision_model_num_layers(model))]
    text_paths = [[] for _ in range(get_language_model_num_layers(model))]

    for path in selected_paths:
        layer = int(path["layer"])
        neuron_ids = [int(neuron_id) for neuron_id in path["neuron_ids"]]
        if path["modality"] == "visual":
            visual_paths[layer].extend(neuron_ids)
        elif path["modality"] == "text":
            text_paths[layer].extend(neuron_ids)

    visual_paths = [sorted(set(layer_paths)) for layer_paths in visual_paths]
    text_paths = [sorted(set(layer_paths)) for layer_paths in text_paths]
    return freeze_parameters(model, visual_paths, text_paths)


def save_diagnostics(causal_scores, selected_paths, args):
    output_dir = Path(args.output_file_path) / "cope_diagnostics" / args.this_run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    scores_path = output_dir / "cope_mip_causal_scores.jsonl"
    selected_path = output_dir / "cope_mip_selected_paths.json"
    summary_path = output_dir / "cope_mip_summary.json"

    with scores_path.open("w", encoding="utf-8") as f:
        for score in causal_scores:
            f.write(json.dumps(score, ensure_ascii=False) + "\n")

    with selected_path.open("w", encoding="utf-8") as f:
        json.dump(selected_paths, f, ensure_ascii=False, indent=2)

    summary = {
        "scored_candidate_count": len(causal_scores),
        "selected_path_count": len(selected_paths),
        "selected_neuron_count": sum(len(path["neuron_ids"]) for path in selected_paths),
        "selected_neuron_count_by_modality": _count_selected_neurons_by_modality(selected_paths),
        "budget_mode": getattr(args, "cope_budget_mode", "top_global"),
        "budget": getattr(args, "cope_budget", 256),
        "ablation_mode": getattr(args, "cope_ablation_mode", "hook_plus_rmu"),
        "score_sampling_mode": getattr(args, "cope_score_sampling_mode", "sequential"),
        "intervention": getattr(args, "cope_intervention", "dampen"),
        "dampen_alpha": getattr(args, "cope_dampen_alpha", 0.5),
        "token_policy": getattr(args, "cope_token_policy", "first"),
        "persist_final_intervention": getattr(args, "cope_persist_final_intervention", False),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return {
        "scores_path": str(scores_path),
        "selected_path": str(selected_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def cope_mip(
    model,
    forget_loader,
    forget_text_loader,
    retain_loader,
    retain_text_loader,
    sampled_forget_loader,
    args,
):
    if args.cope_candidates_path:
        candidates = load_candidates_json(args.cope_candidates_path)
    else:
        candidates = load_mip_candidates(args)

    causal_scores = score_all_candidates(model, candidates, forget_loader, retain_loader, args)
    selected_paths = select_paths(causal_scores, args)
    diagnostics = save_diagnostics(causal_scores, selected_paths, args)
    print(f"COPE-MIP selected {len(selected_paths)} paths")
    print(f"COPE-MIP diagnostics saved to {diagnostics['summary_path']}")

    if not selected_paths:
        raise ValueError("COPE-MIP did not select any path; relax budget or CE/selectivity thresholds.")

    ablation_mode = getattr(args, "cope_ablation_mode", "hook_plus_rmu")
    if ablation_mode == "hook_only":
        intervention = _make_intervention(model, selected_paths, args)
        intervention.__enter__()
        model._cope_persist_intervention = intervention
        print("COPE-MIP ablation hook_only: skipping Adaptive RMU and keeping intervention for final eval")
        return model

    frozen_model = deepcopy(model).eval().to(args.device)
    for param in frozen_model.parameters():
        param.requires_grad = False

    model = freeze_parameters_for_selected_paths(model, selected_paths)
    retain_train_loader = _limit_loader(retain_loader, getattr(args, "cope_finetune_max_batches", 0))
    forget_train_loader = _limit_loader(sampled_forget_loader, getattr(args, "cope_finetune_max_batches", 0))

    if ablation_mode == "rmu_only":
        model = adaptive_rmu_finetune(
            model,
            frozen_model,
            retain_train_loader,
            forget_train_loader,
            args,
        )
        return model

    if ablation_mode != "hook_plus_rmu":
        raise ValueError(f"Unsupported COPE-MIP ablation mode: {ablation_mode}")

    intervention = _make_intervention(model, selected_paths, args)
    intervention.__enter__()
    try:
        model = adaptive_rmu_finetune(
            model,
            frozen_model,
            retain_train_loader,
            forget_train_loader,
            args,
        )
    except Exception:
        intervention.__exit__(None, None, None)
        raise

    if getattr(args, "cope_persist_final_intervention", False):
        model._cope_persist_intervention = intervention
    else:
        intervention.__exit__(None, None, None)

    return model


def _limit_loader(data_loader: DataLoader, max_batches: int):
    if max_batches and max_batches > 0:
        return LimitedDataLoader(data_loader, max_batches)
    return data_loader


def _make_intervention(model, selected_paths, args):
    return PathIntervention(
        model,
        selected_paths,
        mode=getattr(args, "cope_intervention", "dampen"),
        alpha=getattr(args, "cope_dampen_alpha", 0.5),
        token_policy=getattr(args, "cope_token_policy", "first"),
    )


def _count_selected_neurons_by_modality(selected_paths):
    counts = {}
    for path in selected_paths:
        modality = path["modality"]
        counts[modality] = counts.get(modality, 0) + len(path["neuron_ids"])
    return counts
