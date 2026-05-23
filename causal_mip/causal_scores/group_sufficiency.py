from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from causal_mip.causal_scores.metrics import build_pair_prepared_batches
from causal_mip.causal_scores.sufficiency import build_sufficiency_score_fields
from causal_mip.interventions.activation_cache import (
    PreparedSampleBatch,
    SampleReferenceResolver,
    cache_candidate_path_activations,
    compute_target_answer_logprob,
    load_candidate_paths_jsonl,
    load_pairs_jsonl,
    resolve_candidate_path_targets,
)
from causal_mip.interventions.restoration import restore_group_activations
from causal_mip.path_localization.path_schema import CandidatePath


def _read_jsonl_records(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_path_ids(path_ids_path: str | None = None, selected_paths_path: str | None = None) -> list[str]:
    ids: list[str] = []
    if path_ids_path:
        with Path(path_ids_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                value = line.strip()
                if value:
                    ids.append(value)
    for record in _read_jsonl_records(selected_paths_path):
        path_id = record.get("path_id")
        if path_id is not None:
            ids.append(str(path_id))

    seen: set[str] = set()
    unique_ids: list[str] = []
    for path_id in ids:
        if path_id in seen:
            continue
        seen.add(path_id)
        unique_ids.append(path_id)
    return unique_ids


def select_candidate_paths_for_group(
    candidate_paths: list[CandidatePath],
    selected_path_ids: Iterable[str] | None = None,
    top_k: int | None = None,
) -> list[CandidatePath]:
    by_id = {path.path_id: path for path in candidate_paths}
    if selected_path_ids:
        selected = [by_id[path_id] for path_id in selected_path_ids if path_id in by_id]
    else:
        selected = sorted(candidate_paths, key=lambda path: path.mip_score, reverse=True)
    if top_k is not None:
        selected = selected[:top_k]
    return selected


def compute_group_sufficiency(
    model,
    clean_batch: PreparedSampleBatch,
    corrupt_batch: PreparedSampleBatch,
    candidate_paths: list[CandidatePath],
    strict: bool = False,
    min_clean_corrupt_gap: float = 0.0,
    patchable_module_types: Iterable[str] | str | None = None,
    dedupe_interventions: bool = True,
) -> dict[str, Any]:
    cached_paths = []
    path_details: list[dict[str, Any]] = []
    num_patchable_nodes = 0

    for candidate_path in candidate_paths:
        resolved_nodes = resolve_candidate_path_targets(
            candidate_path,
            clean_batch,
            strict=strict,
            model=model,
            patchable_module_types=patchable_module_types,
        )
        if not resolved_nodes:
            path_details.append(
                {
                    "path_id": candidate_path.path_id,
                    "status": "no_patchable_nodes",
                    "num_patchable_nodes": 0,
                }
            )
            continue

        cached_path = cache_candidate_path_activations(
            model=model,
            prepared_batch=clean_batch,
            candidate_path=candidate_path,
            strict=strict,
            no_grad=True,
            patchable_module_types=patchable_module_types,
        )
        if not cached_path.nodes:
            path_details.append(
                {
                    "path_id": candidate_path.path_id,
                    "status": "no_cached_nodes",
                    "num_patchable_nodes": 0,
                }
            )
            continue

        cached_paths.append(cached_path)
        num_patchable_nodes += len(cached_path.nodes)
        path_details.append(
            {
                "path_id": candidate_path.path_id,
                "status": "ok",
                "num_patchable_nodes": len(cached_path.nodes),
            }
        )

    if not cached_paths:
        return {
            "status": "no_patchable_nodes",
            "num_paths": len(candidate_paths),
            "num_restored_paths": 0,
            "num_patchable_nodes": 0,
            "path_ids": [path.path_id for path in candidate_paths],
            "path_details": path_details,
            "clean_score": None,
            "corrupt_score": None,
            "restored_score": None,
            "min_clean_corrupt_gap": min_clean_corrupt_gap,
            **build_sufficiency_score_fields(None, None, None, min_clean_corrupt_gap=min_clean_corrupt_gap),
        }

    clean_score = cached_paths[0].target_answer_logprob
    if clean_score is None:
        clean_outputs = model(**clean_batch.model_inputs)
        clean_score = float(
            compute_target_answer_logprob(clean_outputs.logits.detach(), clean_batch).detach().cpu().item()
        )

    corrupt_outputs = model(**corrupt_batch.model_inputs)
    corrupt_score = float(
        compute_target_answer_logprob(corrupt_outputs.logits.detach(), corrupt_batch).detach().cpu().item()
    )

    restored_outputs, _ = restore_group_activations(
        model=model,
        prepared_batch=corrupt_batch,
        cached_paths=cached_paths,
        no_grad=True,
        dedupe=dedupe_interventions,
    )
    restored_score = float(
        compute_target_answer_logprob(restored_outputs.logits.detach(), corrupt_batch).detach().cpu().item()
    )

    score_fields = build_sufficiency_score_fields(
        clean_score=clean_score,
        corrupt_score=corrupt_score,
        restored_score=restored_score,
        min_clean_corrupt_gap=min_clean_corrupt_gap,
    )
    return {
        "status": "ok",
        "num_paths": len(candidate_paths),
        "num_restored_paths": len(cached_paths),
        "num_patchable_nodes": num_patchable_nodes,
        "path_ids": [path.path_id for path in candidate_paths],
        "restored_path_ids": [cached_path.path_id for cached_path in cached_paths],
        "path_details": path_details,
        "clean_score": clean_score,
        "corrupt_score": corrupt_score,
        "restored_score": restored_score,
        "min_clean_corrupt_gap": min_clean_corrupt_gap,
        **score_fields,
    }


def write_group_sufficiency_records_jsonl(records: list[dict[str, Any]], output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _slice_records(records, start: int, limit: int | None):
    sliced = records[start:]
    if limit is not None:
        sliced = sliced[:limit]
    return sliced


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Phase 3 group-level sufficiency scores.")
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
    parser.add_argument("--selected_paths_path", type=str, default=None)
    parser.add_argument("--path_ids_path", type=str, default=None)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--peft_checkpoint", type=str, default=None)
    parser.add_argument("--num_pairs", type=int, default=None)
    parser.add_argument("--pair_start", type=int, default=0)
    parser.add_argument("--group_top_k", type=int, default=None)
    parser.add_argument("--strict_patchable", action="store_true", default=False)
    parser.add_argument("--sufficiency_min_gap", type=float, default=0.0)
    parser.add_argument(
        "--patchable_module_types",
        type=str,
        default=None,
        help="Comma-separated module types. Default keeps current MLP behavior; use all to include attention/projector.",
    )
    parser.add_argument("--no_dedupe_interventions", action="store_true", default=False)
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


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Group sufficiency runner requires transformers and its runtime dependencies."
        ) from exc

    selected_path_ids = load_path_ids(
        path_ids_path=args.path_ids_path,
        selected_paths_path=args.selected_paths_path,
    )
    if not selected_path_ids and args.group_top_k is None:
        raise ValueError("Provide --selected_paths_path/--path_ids_path or set --group_top_k.")

    model_path = f"{args.llm_directory}{args.model}"
    processor = AutoProcessor.from_pretrained(model_path, padding_side="left")
    model = _load_model_for_step5(args)
    model.eval()

    pairs = _slice_records(load_pairs_jsonl(args.pairs_path), args.pair_start, args.num_pairs)
    candidate_paths = load_candidate_paths_jsonl(args.candidate_paths_path)
    group_paths = select_candidate_paths_for_group(
        candidate_paths=candidate_paths,
        selected_path_ids=selected_path_ids,
        top_k=args.group_top_k,
    )
    if not group_paths:
        raise ValueError("No candidate paths selected for group sufficiency.")

    resolver = SampleReferenceResolver()
    records: list[dict[str, Any]] = []
    for pair in pairs:
        prepared_batches = build_pair_prepared_batches(
            pair=pair,
            processor=processor,
            model=model,
            image_resize=args.image_resize,
            resolver=resolver,
        )
        group_record = compute_group_sufficiency(
            model=model,
            clean_batch=prepared_batches["forget_clean"],
            corrupt_batch=prepared_batches["forget_corrupt_target_clean_answer"],
            candidate_paths=group_paths,
            strict=args.strict_patchable,
            min_clean_corrupt_gap=args.sufficiency_min_gap,
            patchable_module_types=args.patchable_module_types,
            dedupe_interventions=not args.no_dedupe_interventions,
        )
        group_record.update(
            {
                "pair_id": pair.get("pair_id"),
                "group_id": Path(args.selected_paths_path).stem if args.selected_paths_path else "top_candidate_paths",
                "candidate_paths_path": args.candidate_paths_path,
                "selected_paths_path": args.selected_paths_path,
                "path_ids_path": args.path_ids_path,
                "patchable_module_types": args.patchable_module_types or "default",
            }
        )
        records.append(group_record)

    write_group_sufficiency_records_jsonl(records, args.output)
    summary = {
        "num_pairs": len(pairs),
        "num_group_paths": len(group_paths),
        "num_records": len(records),
        "output_path": args.output,
        "sufficiency_min_gap": args.sufficiency_min_gap,
        "patchable_module_types": args.patchable_module_types or "default",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
