import argparse
import json
from pathlib import Path

import torch


def load_tensor(path: Path) -> torch.Tensor:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor at {path}, got {type(tensor)} {getattr(tensor, 'shape', None)}")
    return tensor.float()


def abs_sum(path: Path) -> torch.Tensor:
    return load_tensor(path).abs().sum(dim=0)


def load_union(path: Path):
    payload = json.load(path.open())
    union = {}
    for candidate in payload["candidates"]:
        modality = candidate["modality"]
        layer = int(candidate["layer"])
        key = (modality, layer)
        union.setdefault(key, set()).update(int(neuron_id) for neuron_id in candidate["neuron_ids"])
    return union, payload


def build_grouped_candidates(union, ratios, forget_scores, retain_scores, group_size: int, source: str):
    candidates = []
    singleton_count = 0
    for (modality, layer), neuron_ids in sorted(union.items()):
        layer_ratios = ratios[modality][layer]
        layer_forget = forget_scores[modality][layer]
        layer_retain = retain_scores[modality][layer]
        items = []
        for neuron_id in neuron_ids:
            items.append(
                {
                    "neuron_id": int(neuron_id),
                    "ratio": float(layer_ratios[neuron_id].item()),
                    "forget_score": float(layer_forget[neuron_id].item()),
                    "retain_score": float(layer_retain[neuron_id].item()),
                }
            )
        items.sort(key=lambda item: item["ratio"], reverse=True)
        singleton_count += len(items)
        for start in range(0, len(items), group_size):
            chunk = items[start:start + group_size]
            candidates.append(
                {
                    "modality": modality,
                    "layer": int(layer),
                    "neuron_ids": [item["neuron_id"] for item in chunk],
                    "attribution_score": float(sum(item["ratio"] for item in chunk)),
                    "source": source,
                    "forget_score_sum": float(sum(item["forget_score"] for item in chunk)),
                    "retain_score_sum": float(sum(item["retain_score"] for item in chunk)),
                }
            )
    candidates.sort(key=lambda item: item["attribution_score"], reverse=True)
    return candidates, singleton_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forget_visual", type=Path, required=True)
    parser.add_argument("--forget_text", type=Path, required=True)
    parser.add_argument("--retain_visual", type=Path, required=True)
    parser.add_argument("--retain_text", type=Path, required=True)
    parser.add_argument("--our_unique_candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run_id", default="our_unique_ratio_candidates")
    parser.add_argument("--dataset", default="clear")
    parser.add_argument("--forget_ratio", type=int, default=5)
    parser.add_argument("--model", default="Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--eps", type=float, default=1e-6)
    args = parser.parse_args()
    if args.group_size < 1:
        raise ValueError("--group_size must be >= 1")

    forget_scores = {
        "visual": abs_sum(args.forget_visual),
        "text": abs_sum(args.forget_text),
    }
    retain_scores = {
        "visual": abs_sum(args.retain_visual),
        "text": abs_sum(args.retain_text),
    }
    ratios = {
        modality: forget_scores[modality] / (retain_scores[modality] + args.eps)
        for modality in ("visual", "text")
    }
    union, source_payload = load_union(args.our_unique_candidates)
    candidates, singleton_count = build_grouped_candidates(
        union=union,
        ratios=ratios,
        forget_scores=forget_scores,
        retain_scores=retain_scores,
        group_size=args.group_size,
        source="our_unique_forget_retain_prefix_ratio",
    )

    payload = {
        "schema_version": 1,
        "run_id": args.run_id,
        "dataset": args.dataset,
        "forget_ratio": args.forget_ratio,
        "model": args.model,
        "candidate_style": f"our_unique_abs_sum_forget_over_retain_prefix_group{args.group_size}",
        "candidate_group_size": args.group_size,
        "eps": args.eps,
        "source_candidates_path": str(args.our_unique_candidates),
        "source_candidate_style": source_payload.get("candidate_style"),
        "source_files": {
            "forget_visual": str(args.forget_visual),
            "forget_text": str(args.forget_text),
            "retain_visual": str(args.retain_visual),
            "retain_text": str(args.retain_text),
        },
        "summary": {
            "visual": {
                "shape": list(forget_scores["visual"].shape),
                "unique_neuron_count": sum(len(ids) for (modality, _), ids in union.items() if modality == "visual"),
            },
            "text": {
                "shape": list(forget_scores["text"].shape),
                "unique_neuron_count": sum(len(ids) for (modality, _), ids in union.items() if modality == "text"),
            },
        },
        "total_path_count": len(candidates),
        "total_unique_neuron_count": singleton_count,
        "candidates": candidates,
        "random_candidates": [],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"saved {args.output}")
    print(f"candidate_count={len(candidates)} unique_neuron_count={singleton_count}")
    print(f"top_candidate={candidates[0] if candidates else None}")


if __name__ == "__main__":
    main()
