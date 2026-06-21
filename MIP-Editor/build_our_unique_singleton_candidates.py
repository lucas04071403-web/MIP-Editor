import argparse
import json
from pathlib import Path

import torch


def load_tensor(path: Path) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor at {path}, got {type(tensor)} {getattr(tensor, 'shape', None)}")
    return tensor


def aggregate_topk_unique(tensor: torch.Tensor, topk: int):
    values, indices = torch.topk(tensor.float(), topk, dim=-1)
    sample_count, layer_count, _ = indices.shape
    layer_maps = [dict() for _ in range(layer_count)]

    for sample_idx in range(sample_count):
        for layer in range(layer_count):
            for rank in range(topk):
                neuron_id = int(indices[sample_idx, layer, rank].item())
                score = float(values[sample_idx, layer, rank].item())
                layer_maps[layer][neuron_id] = layer_maps[layer].get(neuron_id, 0.0) + score

    return layer_maps


def build_candidates(layer_maps, modality: str, source: str, group_size: int):
    candidates = []
    for layer, score_by_neuron in enumerate(layer_maps):
        layer_items = sorted(score_by_neuron.items(), key=lambda item: item[1], reverse=True)
        for start in range(0, len(layer_items), group_size):
            chunk = layer_items[start:start + group_size]
            candidates.append(
                {
                    "modality": modality,
                    "layer": int(layer),
                    "neuron_ids": [int(neuron_id) for neuron_id, _ in chunk],
                    "attribution_score": float(sum(score for _, score in chunk)),
                    "source": source,
                }
            )
    candidates.sort(key=lambda item: item["attribution_score"], reverse=True)
    return candidates


def summarize(layer_maps, source: str, path: Path, tensor: torch.Tensor):
    counts = [len(items) for items in layer_maps]
    return {
        "source": source,
        "path": str(path),
        "tensor_shape": list(tensor.shape),
        "path_count": len(layer_maps),
        "unique_neuron_count": sum(counts),
        "min_neurons_per_layer": min(counts) if counts else 0,
        "max_neurons_per_layer": max(counts) if counts else 0,
        "mean_neurons_per_layer": (sum(counts) / len(counts)) if counts else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual_cache", type=Path, required=True)
    parser.add_argument("--text_cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run_id", default="our_unique_singleton_candidates")
    parser.add_argument("--dataset", default="clear")
    parser.add_argument("--forget_ratio", type=int, default=5)
    parser.add_argument("--model", default="Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--group_size", type=int, default=1)
    args = parser.parse_args()
    if args.group_size < 1:
        raise ValueError("--group_size must be >= 1")

    visual_tensor = load_tensor(args.visual_cache)
    text_tensor = load_tensor(args.text_cache)
    visual_maps = aggregate_topk_unique(visual_tensor, args.topk)
    text_maps = aggregate_topk_unique(text_tensor, args.topk)

    visual_candidates = build_candidates(visual_maps, "visual", "our_unique_multi_fisher", args.group_size)
    text_candidates = build_candidates(text_maps, "text", "our_unique_text_ja", args.group_size)
    candidates = visual_candidates + text_candidates
    candidates.sort(key=lambda item: item["attribution_score"], reverse=True)

    payload = {
        "schema_version": 1,
        "run_id": args.run_id,
        "dataset": args.dataset,
        "forget_ratio": args.forget_ratio,
        "model": args.model,
        "topk": args.topk,
        "candidate_style": (
            "our_topk_unique_singleton_global_ranked"
            if args.group_size == 1
            else f"our_topk_unique_grouped_by_layer_{args.group_size}_global_ranked"
        ),
        "candidate_group_size": args.group_size,
        "summary": {
            "visual": summarize(visual_maps, "our_unique_multi_fisher", args.visual_cache, visual_tensor),
            "text": summarize(text_maps, "our_unique_text_ja", args.text_cache, text_tensor),
        },
        "total_path_count": len(candidates),
        "total_unique_neuron_count": len(candidates),
        "candidates": candidates,
        "random_candidates": [],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"saved {args.output}")
    print(f"candidate_count={len(candidates)}")
    print(f"visual={len(visual_candidates)} text={len(text_candidates)}")


if __name__ == "__main__":
    main()
