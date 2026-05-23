from __future__ import annotations

from typing import Any, Iterable

from causal_mip.interventions.activation_cache import (
    PreparedSampleBatch,
    cache_candidate_path_activations,
    compute_target_score,
    resolve_candidate_path_targets,
)
from causal_mip.interventions.restoration import restore_path_activations
from causal_mip.path_localization.path_schema import CandidatePath


def build_sufficiency_score_fields(
    clean_score: float | None,
    corrupt_score: float | None,
    restored_score: float | None,
    min_clean_corrupt_gap: float = 0.0,
    eps: float = 1e-8,
) -> dict[str, Any]:
    if clean_score is None or corrupt_score is None or restored_score is None:
        return {
            "clean_corrupt_gap": None,
            "sufficiency": None,
            "sufficiency_raw": None,
            "sufficiency_norm": None,
            "sufficiency_norm_clipped": None,
            "sufficiency_gap_is_valid": False,
        }

    clean_corrupt_gap = clean_score - corrupt_score
    sufficiency_raw = restored_score - corrupt_score
    gap_is_valid = clean_corrupt_gap >= min_clean_corrupt_gap and clean_corrupt_gap > 0.0
    sufficiency_norm = sufficiency_raw / (clean_corrupt_gap + eps) if gap_is_valid else None
    sufficiency_norm_clipped = (
        max(0.0, min(1.0, sufficiency_norm))
        if sufficiency_norm is not None
        else None
    )
    return {
        "clean_corrupt_gap": clean_corrupt_gap,
        "sufficiency": sufficiency_raw,
        "sufficiency_raw": sufficiency_raw,
        "sufficiency_norm": sufficiency_norm,
        "sufficiency_norm_clipped": sufficiency_norm_clipped,
        "sufficiency_gap_is_valid": gap_is_valid,
    }


def compute_sufficiency(
    model,
    clean_batch: PreparedSampleBatch,
    corrupt_batch: PreparedSampleBatch,
    candidate_path: CandidatePath,
    strict: bool = False,
    min_clean_corrupt_gap: float = 0.0,
    patchable_module_types: Iterable[str] | str | None = None,
    target_score_mode: str = "answer",
) -> dict[str, Any]:
    resolved_nodes = resolve_candidate_path_targets(
        candidate_path,
        clean_batch,
        strict=strict,
        model=model,
        patchable_module_types=patchable_module_types,
    )
    if not resolved_nodes:
        return {
            "status": "no_patchable_nodes",
            "num_patchable_nodes": 0,
            "clean_score": None,
            "corrupt_score": None,
            "restored_score": None,
            "sufficiency": None,
            "sufficiency_raw": None,
            "sufficiency_norm": None,
            "sufficiency_norm_clipped": None,
            "clean_corrupt_gap": None,
            "sufficiency_gap_is_valid": False,
            "min_clean_corrupt_gap": min_clean_corrupt_gap,
        }

    cached_path = cache_candidate_path_activations(
        model=model,
        prepared_batch=clean_batch,
        candidate_path=candidate_path,
        strict=strict,
        no_grad=True,
        patchable_module_types=patchable_module_types,
    )

    corrupt_outputs = model(**corrupt_batch.model_inputs)
    corrupt_score = float(
        compute_target_score(
            corrupt_outputs.logits.detach(),
            corrupt_batch,
            score_mode=target_score_mode,
        ).detach().cpu().item()
    )

    restored_outputs, _ = restore_path_activations(
        model=model,
        prepared_batch=corrupt_batch,
        cached_path=cached_path,
        no_grad=True,
    )
    restored_score = float(
        compute_target_score(
            restored_outputs.logits.detach(),
            corrupt_batch,
            score_mode=target_score_mode,
        ).detach().cpu().item()
    )
    clean_score = cached_path.target_answer_logprob
    if target_score_mode != "answer":
        clean_outputs = model(**clean_batch.model_inputs)
        clean_score = float(
            compute_target_score(
                clean_outputs.logits.detach(),
                clean_batch,
                score_mode=target_score_mode,
            ).detach().cpu().item()
        )

    score_fields = build_sufficiency_score_fields(
        clean_score=clean_score,
        corrupt_score=corrupt_score,
        restored_score=restored_score,
        min_clean_corrupt_gap=min_clean_corrupt_gap,
    )

    return {
        "status": "ok",
        "num_patchable_nodes": len(resolved_nodes),
        "clean_score": clean_score,
        "corrupt_score": corrupt_score,
        "restored_score": restored_score,
        "min_clean_corrupt_gap": min_clean_corrupt_gap,
        "target_score_mode": target_score_mode,
        **score_fields,
    }
