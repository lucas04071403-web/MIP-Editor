from __future__ import annotations

import argparse
import json

from causal_mip.causal_scores.metrics import (
    build_pair_prepared_batches,
    compute_path_causal_score_record,
    filter_candidate_paths_for_step5,
    write_path_score_records_jsonl,
)
from causal_mip.interventions.activation_cache import (
    SampleReferenceResolver,
    load_candidate_paths_jsonl,
    load_pairs_jsonl,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Step 5 causal path scores.")
    parser.add_argument("--dataset", type=str, default="clear")
    parser.add_argument("--model", type=str, default="Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--llm_directory", type=str, required=True)
    parser.add_argument("--output_file_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--image_resize", type=int, default=224)
    parser.add_argument("--pairs_path", type=str, required=True)
    parser.add_argument("--candidate_paths_path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--peft_checkpoint", type=str, default=None)
    parser.add_argument("--num_pairs", type=int, default=None)
    parser.add_argument("--num_paths", type=int, default=None)
    parser.add_argument("--pair_start", type=int, default=0)
    parser.add_argument("--path_start", type=int, default=0)
    parser.add_argument("--path_modality", type=str, default="all", choices=["all", "text", "vision_text", "vision"])
    parser.add_argument("--strict_patchable", action="store_true", default=False)
    parser.add_argument(
        "--patchable_module_types",
        type=str,
        default=None,
        help=(
            "Comma-separated patchable module types. Default keeps current MLP behavior. "
            "Choices include default, mlp, attention, mm_projector, all, llm_mlp, vision_mlp, "
            "llm_attention, vision_attention."
        ),
    )
    parser.add_argument(
        "--sufficiency_min_gap",
        type=float,
        default=0.0,
        help="Minimum clean-corrupt log-prob gap required before Suf_norm is considered valid.",
    )
    parser.add_argument(
        "--use_normalized_sufficiency",
        action="store_true",
        default=False,
        help="Set top-level Suf to Suf_norm when the clean-corrupt gap is valid; Suf_raw is always kept.",
    )
    parser.add_argument(
        "--target_score_mode",
        type=str,
        default="answer",
        choices=["answer", "name", "name_or_answer", "name_margin", "name_margin_or_answer"],
        help="Target score used for Nec/Suf/Ret. Use name or name_margin for identity-focused Step5.",
    )
    parser.add_argument(
        "--sufficiency_corrupt_mode",
        type=str,
        default="pair",
        choices=["pair", "same_topic_prompt", "text_mask", "blank_image"],
        help="Corrupt baseline used for Step5 Suf. pair keeps Step3 forget_corrupt.",
    )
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


def _slice_records(records, start: int, limit: int | None):
    sliced = records[start:]
    if limit is not None:
        sliced = sliced[:limit]
    return sliced


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Step 5 score runner requires transformers and its runtime dependencies. "
            "Please use a complete environment before running build_scores.py."
        ) from exc

    model_path = f"{args.llm_directory}{args.model}"
    processor = AutoProcessor.from_pretrained(model_path, padding_side="left")
    model = _load_model_for_step5(args)
    model.eval()

    pairs = load_pairs_jsonl(args.pairs_path)
    candidate_paths = load_candidate_paths_jsonl(args.candidate_paths_path)
    candidate_paths = filter_candidate_paths_for_step5(candidate_paths, modality_filter=args.path_modality)
    pairs = _slice_records(pairs, args.pair_start, args.num_pairs)
    candidate_paths = _slice_records(candidate_paths, args.path_start, args.num_paths)

    resolver = SampleReferenceResolver()
    records = []
    for pair in pairs:
        prepared_batches = build_pair_prepared_batches(
            pair=pair,
            processor=processor,
            model=model,
            image_resize=args.image_resize,
            resolver=resolver,
            sufficiency_corrupt_mode=args.sufficiency_corrupt_mode,
        )
        for candidate_path in candidate_paths:
            records.append(
                compute_path_causal_score_record(
                    model=model,
                    candidate_path=candidate_path,
                    pair=pair,
                    prepared_batches=prepared_batches,
                    strict=args.strict_patchable,
                    sufficiency_min_gap=args.sufficiency_min_gap,
                    use_normalized_sufficiency=args.use_normalized_sufficiency,
                    patchable_module_types=args.patchable_module_types,
                    target_score_mode=args.target_score_mode,
                )
            )

    write_path_score_records_jsonl(records, args.output)
    summary = {
        "num_pairs": len(pairs),
        "num_paths": len(candidate_paths),
        "num_records": len(records),
        "output_path": args.output,
        "sufficiency_min_gap": args.sufficiency_min_gap,
        "use_normalized_sufficiency": args.use_normalized_sufficiency,
        "patchable_module_types": args.patchable_module_types or "default",
        "target_score_mode": args.target_score_mode,
        "sufficiency_corrupt_mode": args.sufficiency_corrupt_mode,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
