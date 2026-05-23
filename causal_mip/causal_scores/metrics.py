from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from causal_mip.causal_scores.necessity import compute_necessity
from causal_mip.causal_scores.retain_impact import compute_retain_impact
from causal_mip.causal_scores.sufficiency import compute_sufficiency
from causal_mip.interventions.activation_cache import (
    PreparedSampleBatch,
    SampleReferenceResolver,
    extract_pair_sample,
    prepare_sample_batch,
    resolve_candidate_path_targets,
)
from causal_mip.data_pairs.text_corruption import build_same_topic_question, build_text_corrupt_sample
from causal_mip.path_localization.path_schema import CandidatePath


def filter_candidate_paths_for_step5(
    candidate_paths: list[CandidatePath],
    modality_filter: str = "all",
) -> list[CandidatePath]:
    allowed_modalities = {"all", "text", "vision_text", "vision"}
    if modality_filter not in allowed_modalities:
        raise ValueError(f"Unsupported modality_filter: {modality_filter}")
    if modality_filter == "all":
        return list(candidate_paths)
    return [path for path in candidate_paths if path.modality == modality_filter]


def build_pair_prepared_batches(
    pair: dict[str, Any],
    processor,
    model,
    image_resize: int,
    resolver: SampleReferenceResolver | None = None,
    sufficiency_corrupt_mode: str = "pair",
) -> dict[str, PreparedSampleBatch]:
    resolver = resolver or SampleReferenceResolver()
    forget_clean = extract_pair_sample(pair, "forget_clean")
    forget_corrupt = extract_pair_sample(pair, "forget_corrupt")
    counterfactual = extract_pair_sample(pair, "counterfactual_retain")
    same_topic = extract_pair_sample(pair, "hard_retain", hard_retain_type="same_topic")

    if sufficiency_corrupt_mode == "pair":
        sufficiency_corrupt = forget_corrupt
    elif sufficiency_corrupt_mode == "same_topic_prompt":
        sufficiency_corrupt = dict(forget_clean)
        sufficiency_corrupt["type"] = "text_corrupt"
        sufficiency_corrupt["corruption_type"] = "same_topic_prompt"
        sufficiency_corrupt["question"] = build_same_topic_question(forget_clean.get("question"))
    elif sufficiency_corrupt_mode == "text_mask":
        sufficiency_corrupt = build_text_corrupt_sample(forget_clean)
    elif sufficiency_corrupt_mode == "blank_image":
        sufficiency_corrupt = dict(forget_clean)
        sufficiency_corrupt["type"] = "image_corrupt"
        sufficiency_corrupt["corruption_type"] = "blank_image"
        sufficiency_corrupt["image"] = Image.new("RGB", (image_resize, image_resize), 0)
        sufficiency_corrupt["image_ref"] = {}
    else:
        raise ValueError(f"Unsupported sufficiency_corrupt_mode: {sufficiency_corrupt_mode}")

    batches = {
        "forget_clean": prepare_sample_batch(
            forget_clean,
            processor=processor,
            model=model,
            image_resize=image_resize,
            resolver=resolver,
            target_name_text=forget_clean.get("name"),
        ),
        "forget_corrupt_target_clean_answer": prepare_sample_batch(
            sufficiency_corrupt,
            processor=processor,
            model=model,
            image_resize=image_resize,
            resolver=resolver,
            target_answer_text=forget_clean.get("answer"),
            target_name_text=forget_clean.get("name"),
        ),
        "same_topic": prepare_sample_batch(
            same_topic,
            processor=processor,
            model=model,
            image_resize=image_resize,
            resolver=resolver,
            target_name_text=same_topic.get("name"),
        ),
        "counterfactual_retain": prepare_sample_batch(
            counterfactual,
            processor=processor,
            model=model,
            image_resize=image_resize,
            resolver=resolver,
            target_name_text=counterfactual.get("name"),
        ),
    }

    hard_retain = pair.get("hard_retain", [])
    if any(sample.get("type") == "same_reasoning" for sample in hard_retain):
        same_reasoning = extract_pair_sample(pair, "hard_retain", hard_retain_type="same_reasoning")
        batches["same_reasoning"] = prepare_sample_batch(
            same_reasoning,
            processor=processor,
            model=model,
            image_resize=image_resize,
            resolver=resolver,
            target_name_text=same_reasoning.get("name"),
        )

    return batches


def compute_path_causal_score_record(
    model,
    candidate_path: CandidatePath,
    pair: dict[str, Any],
    prepared_batches: dict[str, PreparedSampleBatch],
    strict: bool = False,
    sufficiency_min_gap: float = 0.0,
    use_normalized_sufficiency: bool = False,
    patchable_module_types: Iterable[str] | str | None = None,
    target_score_mode: str = "answer",
) -> dict[str, Any]:
    clean_batch = prepared_batches["forget_clean"]
    resolved_nodes = resolve_candidate_path_targets(
        candidate_path,
        clean_batch,
        strict=False,
        model=model,
        patchable_module_types=patchable_module_types,
    )

    record = {
        "pair_id": pair.get("pair_id"),
        "path_id": candidate_path.path_id,
        "path_source": candidate_path.source,
        "path_modality": candidate_path.modality,
        "mip_score": candidate_path.mip_score,
        "num_nodes": len(candidate_path.nodes),
        "num_patchable_nodes": len(resolved_nodes),
    }

    if not resolved_nodes:
        record.update(
            {
                "status": "no_patchable_nodes",
                "Nec": None,
                "Suf": None,
                "Suf_raw": None,
                "Suf_norm": None,
                "Suf_norm_clipped": None,
                "clean_corrupt_gap": None,
                "sufficiency_gap_is_valid": False,
                "Ret": None,
                "necessity": None,
                "sufficiency": None,
                "retain_impact": None,
                "retain_details": {},
                "target_score_mode": target_score_mode,
            }
        )
        return record

    necessity = compute_necessity(
        model=model,
        clean_batch=clean_batch,
        candidate_path=candidate_path,
        strict=strict,
        patchable_module_types=patchable_module_types,
        target_score_mode=target_score_mode,
    )
    sufficiency = compute_sufficiency(
        model=model,
        clean_batch=clean_batch,
        corrupt_batch=prepared_batches["forget_corrupt_target_clean_answer"],
        candidate_path=candidate_path,
        strict=strict,
        min_clean_corrupt_gap=sufficiency_min_gap,
        patchable_module_types=patchable_module_types,
        target_score_mode=target_score_mode,
    )
    retain = compute_retain_impact(
        model=model,
        retain_batches={
            key: value
            for key, value in prepared_batches.items()
            if key in {"same_topic", "same_reasoning", "counterfactual_retain"}
        },
        candidate_path=candidate_path,
        strict=strict,
        patchable_module_types=patchable_module_types,
        target_score_mode=target_score_mode,
    )
    suf_raw = sufficiency["sufficiency_raw"]
    suf_norm = sufficiency["sufficiency_norm"]
    suf_value = suf_norm if use_normalized_sufficiency and suf_norm is not None else suf_raw

    record.update(
        {
            "status": "ok",
            "Nec": necessity["necessity"],
            "Suf": suf_value,
            "Suf_raw": suf_raw,
            "Suf_norm": suf_norm,
            "Suf_norm_clipped": sufficiency["sufficiency_norm_clipped"],
            "clean_corrupt_gap": sufficiency["clean_corrupt_gap"],
            "sufficiency_gap_is_valid": sufficiency["sufficiency_gap_is_valid"],
            "sufficiency_min_gap": sufficiency_min_gap,
            "use_normalized_sufficiency": use_normalized_sufficiency,
            "Ret": retain["retain_impact"],
            "necessity": necessity,
            "sufficiency": sufficiency,
            "retain_impact": retain["retain_impact"],
            "retain_details": retain["retain_details"],
            "target_score_mode": target_score_mode,
            "num_name_tokens": len(clean_batch.name_token_positions),
        }
    )
    return record


def write_path_score_records_jsonl(records: list[dict[str, Any]], output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
