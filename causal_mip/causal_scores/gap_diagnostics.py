from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from causal_mip.causal_scores.metrics import build_pair_prepared_batches
from causal_mip.interventions.activation_cache import (
    SampleReferenceResolver,
    compute_target_score,
    load_pairs_jsonl,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnose clean-corrupt target score gaps for Step5.")
    parser.add_argument("--dataset", type=str, default="clear")
    parser.add_argument("--model", type=str, default="Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--llm_directory", type=str, required=True)
    parser.add_argument("--output_file_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--image_resize", type=int, default=224)
    parser.add_argument("--pairs_path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--peft_checkpoint", type=str, default=None)
    parser.add_argument("--num_pairs", type=int, default=None)
    parser.add_argument("--pair_start", type=int, default=0)
    parser.add_argument(
        "--target_score_modes",
        type=str,
        default="answer,name,name_margin",
        help="Comma-separated target score modes to compare.",
    )
    parser.add_argument(
        "--sufficiency_corrupt_modes",
        type=str,
        default="pair",
        help="Comma-separated corrupt modes: pair,same_topic_prompt,text_mask,blank_image.",
    )
    parser.add_argument("--min_gap", type=float, default=0.05)
    return parser


def _load_model_for_step5(args):
    from load_model import load_base_model, load_peft_model

    if args.peft_checkpoint is None:
        return load_peft_model(args, trainable=False)

    from peft import PeftModel

    base_model = load_base_model(args)
    model = PeftModel.from_pretrained(base_model, args.peft_checkpoint, is_trainable=False)
    model.to(args.device)
    return model


def _slice_records(records: list[dict[str, Any]], start: int, limit: int | None):
    sliced = records[start:]
    if limit is not None:
        sliced = sliced[:limit]
    return sliced


def _summarize_gaps(records: list[dict[str, Any]], score_modes: list[str], corrupt_modes: list[str], min_gap: float) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for corrupt_mode in corrupt_modes:
        summary[corrupt_mode] = {}
        for mode in score_modes:
            gaps = [float(record["scores"][corrupt_mode][mode]["gap"]) for record in records]
            valid = [gap for gap in gaps if gap >= min_gap]
            positives = [gap for gap in gaps if gap > 0.0]
            summary[corrupt_mode][mode] = {
                "num_pairs": len(gaps),
                "num_positive_gap": len(positives),
                "num_gap_ge_min": len(valid),
                "min_gap": min_gap,
                "mean_gap": mean(gaps) if gaps else 0.0,
                "median_gap": median(gaps) if gaps else 0.0,
                "max_gap": max(gaps) if gaps else 0.0,
                "min_observed_gap": min(gaps) if gaps else 0.0,
            }
    return summary


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError("gap_diagnostics requires transformers in the runtime environment.") from exc

    model_path = f"{args.llm_directory}{args.model}"
    processor = AutoProcessor.from_pretrained(model_path, padding_side="left")
    model = _load_model_for_step5(args)
    model.eval()

    pairs = _slice_records(load_pairs_jsonl(args.pairs_path), args.pair_start, args.num_pairs)
    resolver = SampleReferenceResolver()
    score_modes = [item.strip() for item in args.target_score_modes.split(",") if item.strip()]
    corrupt_modes = [item.strip() for item in args.sufficiency_corrupt_modes.split(",") if item.strip()]
    records: list[dict[str, Any]] = []
    for pair in pairs:
        clean_batches = build_pair_prepared_batches(
            pair=pair,
            processor=processor,
            model=model,
            image_resize=args.image_resize,
            resolver=resolver,
            sufficiency_corrupt_mode="pair",
        )
        clean_batch = clean_batches["forget_clean"]
        clean_outputs = model(**clean_batch.model_inputs)
        row = {
            "pair_id": pair.get("pair_id"),
            "forget_name": pair.get("forget_clean", {}).get("name"),
            "corrupt_name": pair.get("forget_corrupt", {}).get("name"),
            "corruption_type": pair.get("metadata", {}).get("corruption_type"),
            "num_name_tokens": len(clean_batch.name_token_positions),
            "scores": {},
        }
        for corrupt_mode in corrupt_modes:
            batches = build_pair_prepared_batches(
                pair=pair,
                processor=processor,
                model=model,
                image_resize=args.image_resize,
                resolver=resolver,
                sufficiency_corrupt_mode=corrupt_mode,
            )
            corrupt_batch = batches["forget_corrupt_target_clean_answer"]
            corrupt_outputs = model(**corrupt_batch.model_inputs)
            row["scores"][corrupt_mode] = {}
            for mode in score_modes:
                clean_score = float(
                    compute_target_score(clean_outputs.logits.detach(), clean_batch, score_mode=mode).detach().cpu().item()
                )
                corrupt_score = float(
                    compute_target_score(corrupt_outputs.logits.detach(), corrupt_batch, score_mode=mode).detach().cpu().item()
                )
                row["scores"][corrupt_mode][mode] = {
                    "clean_score": clean_score,
                    "corrupt_score": corrupt_score,
                    "gap": clean_score - corrupt_score,
                }
        records.append(row)

    result = {
        "pairs_path": args.pairs_path,
        "num_pairs": len(records),
        "target_score_modes": score_modes,
        "sufficiency_corrupt_modes": corrupt_modes,
        "min_gap": args.min_gap,
        "summary": _summarize_gaps(records, score_modes, corrupt_modes, args.min_gap),
        "records": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Saved gap diagnostics to {output}")


if __name__ == "__main__":
    main()
