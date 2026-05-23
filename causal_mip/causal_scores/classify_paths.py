from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable


CATEGORY_FORGET = "P_forget"
CATEGORY_SHARED = "P_shared"
CATEGORY_RETAIN = "P_retain"
CATEGORY_IRRELEVANT = "P_irrelevant"


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile must be in [0, 1], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _fraction(values: list[bool]) -> float:
    if not values:
        return 0.0
    return sum(1 for value in values if value) / len(values)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def load_score_records_jsonl(paths: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def _aggregate(values: list[float], mode: str) -> float:
    if not values:
        return 0.0
    if mode == "mean":
        return float(mean(values))
    if mode == "median":
        return float(median(values))
    raise ValueError(f"Unsupported aggregation mode: {mode}")


def _positive_or_signed(value: float, clip_negative_effects: bool) -> float:
    return max(0.0, value) if clip_negative_effects else value


def _path_effect_values(
    records: list[dict[str, Any]],
    alpha: float,
    clip_negative_effects: bool,
    suf_field: str = "Suf",
    skip_invalid_sufficiency_gap: bool = False,
) -> tuple[list[float], list[float]]:
    forget_values: list[float] = []
    retain_values: list[float] = []
    for record in records:
        if skip_invalid_sufficiency_gap and record.get("sufficiency_gap_is_valid") is False:
            continue
        nec = _as_float(record.get("Nec"))
        suf = _as_float(record.get(suf_field))
        ret = _as_float(record.get("Ret"))
        if nec is None or suf is None or ret is None:
            continue
        forget_values.append(
            _positive_or_signed(nec, clip_negative_effects)
            + alpha * _positive_or_signed(suf, clip_negative_effects)
        )
        retain_values.append(_positive_or_signed(ret, clip_negative_effects))
    return forget_values, retain_values


def aggregate_path_score_records(
    records: list[dict[str, Any]],
    alpha: float = 1.0,
    aggregation: str = "mean",
    clip_negative_effects: bool = True,
    include_non_ok: bool = False,
    suf_field: str = "Suf",
    skip_invalid_sufficiency_gap: bool = False,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped = 0

    for record in records:
        if not include_non_ok and record.get("status") != "ok":
            skipped += 1
            continue
        path_id = record.get("path_id")
        if path_id is None:
            skipped += 1
            continue
        if skip_invalid_sufficiency_gap and record.get("sufficiency_gap_is_valid") is False:
            skipped += 1
            continue
        if _as_float(record.get("Nec")) is None or _as_float(record.get(suf_field)) is None or _as_float(record.get("Ret")) is None:
            skipped += 1
            continue
        grouped[path_id].append(record)

    aggregated: list[dict[str, Any]] = []
    for path_id, path_records in sorted(grouped.items()):
        nec_values = [_as_float(record.get("Nec")) for record in path_records]
        suf_values = [_as_float(record.get(suf_field)) for record in path_records]
        ret_values = [_as_float(record.get("Ret")) for record in path_records]
        nec_values = [value for value in nec_values if value is not None]
        suf_values = [value for value in suf_values if value is not None]
        ret_values = [value for value in ret_values if value is not None]

        nec = _aggregate(nec_values, aggregation)
        suf = _aggregate(suf_values, aggregation)
        ret = _aggregate(ret_values, aggregation)
        forget_effect = _positive_or_signed(nec, clip_negative_effects) + alpha * _positive_or_signed(suf, clip_negative_effects)
        retain_impact = _positive_or_signed(ret, clip_negative_effects)
        forget_values, retain_values = _path_effect_values(
            path_records,
            alpha,
            clip_negative_effects,
            suf_field=suf_field,
            skip_invalid_sufficiency_gap=skip_invalid_sufficiency_gap,
        )
        forget_median = float(median(forget_values)) if forget_values else 0.0
        retain_median = float(median(retain_values)) if retain_values else 0.0
        retain_q75 = _quantile(retain_values, 0.75)
        first = path_records[0]

        aggregated.append(
            {
                "path_id": path_id,
                "path_source": first.get("path_source"),
                "path_modality": first.get("path_modality"),
                "mip_score": first.get("mip_score"),
                "num_nodes": first.get("num_nodes"),
                "num_patchable_nodes": first.get("num_patchable_nodes"),
                "num_score_records": len(path_records),
                "pair_ids": sorted({record.get("pair_id") for record in path_records if record.get("pair_id") is not None}),
                "Nec": nec,
                "Suf": suf,
                "Ret": ret,
                "suf_field": suf_field,
                "skip_invalid_sufficiency_gap": skip_invalid_sufficiency_gap,
                "forget_effect": forget_effect,
                "retain_impact": retain_impact,
                "forget_effect_q25": _quantile(forget_values, 0.25),
                "forget_effect_median": forget_median,
                "forget_effect_q75": _quantile(forget_values, 0.75),
                "forget_effect_max": max(forget_values) if forget_values else 0.0,
                "forget_sign_consistency": _fraction([value > 0.0 for value in forget_values]),
                "retain_impact_q25": _quantile(retain_values, 0.25),
                "retain_impact_median": retain_median,
                "retain_impact_q75": retain_q75,
                "retain_impact_max": max(retain_values) if retain_values else 0.0,
                "retain_sign_consistency": _fraction([value > 0.0 for value in retain_values]),
                "selectivity_median_q75": forget_median / (retain_q75 + 1e-8),
                "aggregation": aggregation,
                "alpha": alpha,
                "clip_negative_effects": clip_negative_effects,
            }
        )

    for item in aggregated:
        item["_skipped_score_records"] = skipped
    return aggregated


def _parse_modality_quantiles(spec: str | None, default: float) -> dict[str, float]:
    quantiles = {"default": float(default)}
    if not spec:
        return quantiles
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected modality=quantile item, got: {item}")
        modality, value = item.split("=", 1)
        quantiles[modality.strip()] = float(value)
    return quantiles


def _stat_value(path: dict[str, Any], stat: str, prefix: str) -> float:
    if stat == "mean":
        key = "forget_effect" if prefix == "forget" else "retain_impact"
    elif stat == "median":
        key = f"{prefix}_effect_median" if prefix == "forget" else f"{prefix}_impact_median"
    elif stat == "q25":
        key = f"{prefix}_effect_q25" if prefix == "forget" else f"{prefix}_impact_q25"
    elif stat == "q75":
        key = f"{prefix}_effect_q75" if prefix == "forget" else f"{prefix}_impact_q75"
    elif stat == "max":
        key = f"{prefix}_effect_max" if prefix == "forget" else f"{prefix}_impact_max"
    else:
        raise ValueError(f"Unsupported stat: {stat}")
    return float(path.get(key, 0.0))


def compute_v2_classification_thresholds(
    aggregated_paths: list[dict[str, Any]],
    forget_quantiles_by_modality: dict[str, float],
    retain_quantiles_by_modality: dict[str, float],
    forget_stat: str = "median",
    retain_stat: str = "q75",
    min_forget_effect: float = 0.0,
    min_retain_impact: float = 0.0,
    min_sign_consistency: float = 0.6,
    min_selectivity: float = 1.0,
    retain_penalty: float = 0.0,
    min_net_effect: float = 0.0,
) -> dict[str, Any]:
    modalities = sorted({str(path.get("path_modality") or "unknown") for path in aggregated_paths})
    forget_thresholds: dict[str, float] = {}
    retain_thresholds: dict[str, float] = {}
    for modality in modalities:
        paths = [path for path in aggregated_paths if str(path.get("path_modality") or "unknown") == modality]
        forget_q = forget_quantiles_by_modality.get(modality, forget_quantiles_by_modality["default"])
        retain_q = retain_quantiles_by_modality.get(modality, retain_quantiles_by_modality["default"])
        forget_values = [_stat_value(path, forget_stat, "forget") for path in paths]
        retain_values = [_stat_value(path, retain_stat, "retain") for path in paths]
        forget_thresholds[modality] = max(float(min_forget_effect), _quantile(forget_values, forget_q))
        retain_thresholds[modality] = max(float(min_retain_impact), _quantile(retain_values, retain_q))

    return {
        "classification_mode": "v2",
        "forget_stat": forget_stat,
        "retain_stat": retain_stat,
        "forget_quantiles_by_modality": forget_quantiles_by_modality,
        "retain_quantiles_by_modality": retain_quantiles_by_modality,
        "forget_thresholds_by_modality": forget_thresholds,
        "retain_thresholds_by_modality": retain_thresholds,
        "min_forget_effect": min_forget_effect,
        "min_retain_impact": min_retain_impact,
        "min_sign_consistency": min_sign_consistency,
        "min_selectivity": min_selectivity,
        "retain_penalty": retain_penalty,
        "min_net_effect": min_net_effect,
    }


def compute_weighted_classification_thresholds(
    aggregated_paths: list[dict[str, Any]],
    forget_quantiles_by_modality: dict[str, float],
    retain_quantiles_by_modality: dict[str, float],
    forget_stat: str = "median",
    retain_stat: str = "q75",
    min_forget_effect: float = 0.0,
    min_retain_impact: float = 0.0,
    tau: float = 0.01,
    selectivity_target: float = 2.0,
    retain_penalty: float = 0.5,
    min_editable_score: float = 0.0,
) -> dict[str, Any]:
    base = compute_v2_classification_thresholds(
        aggregated_paths=aggregated_paths,
        forget_quantiles_by_modality=forget_quantiles_by_modality,
        retain_quantiles_by_modality=retain_quantiles_by_modality,
        forget_stat=forget_stat,
        retain_stat=retain_stat,
        min_forget_effect=min_forget_effect,
        min_retain_impact=min_retain_impact,
        min_sign_consistency=0.0,
        min_selectivity=0.0,
        retain_penalty=retain_penalty,
        min_net_effect=0.0,
    )
    base.update(
        {
            "classification_mode": "weighted",
            "tau": max(float(tau), 1e-8),
            "selectivity_target": max(float(selectivity_target), 1e-8),
            "retain_penalty": float(retain_penalty),
            "min_editable_score": float(min_editable_score),
        }
    )
    return base


def compute_classification_thresholds(
    aggregated_paths: list[dict[str, Any]],
    forget_threshold: float | None = None,
    retain_threshold: float | None = None,
    forget_quantile: float = 0.75,
    retain_quantile: float = 0.75,
    min_forget_effect: float = 0.0,
    min_retain_impact: float = 0.0,
) -> dict[str, float]:
    forget_values = [float(path["forget_effect"]) for path in aggregated_paths]
    retain_values = [float(path["retain_impact"]) for path in aggregated_paths]
    resolved_forget = (
        float(forget_threshold)
        if forget_threshold is not None
        else max(float(min_forget_effect), _quantile(forget_values, forget_quantile))
    )
    resolved_retain = (
        float(retain_threshold)
        if retain_threshold is not None
        else max(float(min_retain_impact), _quantile(retain_values, retain_quantile))
    )
    return {
        "classification_mode": "basic",
        "forget_threshold": resolved_forget,
        "retain_threshold": resolved_retain,
        "forget_quantile": forget_quantile,
        "retain_quantile": retain_quantile,
        "min_forget_effect": min_forget_effect,
        "min_retain_impact": min_retain_impact,
    }


def classify_aggregated_path(path: dict[str, Any], thresholds: dict[str, float]) -> str:
    forget_high = float(path["forget_effect"]) > thresholds["forget_threshold"]
    retain_high = float(path["retain_impact"]) > thresholds["retain_threshold"]
    if forget_high and not retain_high:
        return CATEGORY_FORGET
    if forget_high and retain_high:
        return CATEGORY_SHARED
    if not forget_high and retain_high:
        return CATEGORY_RETAIN
    return CATEGORY_IRRELEVANT


def classify_aggregated_path_v2(path: dict[str, Any], thresholds: dict[str, Any]) -> str:
    modality = str(path.get("path_modality") or "unknown")
    forget_score = _stat_value(path, thresholds["forget_stat"], "forget")
    retain_score = _stat_value(path, thresholds["retain_stat"], "retain")
    forget_threshold = thresholds["forget_thresholds_by_modality"].get(
        modality,
        thresholds["forget_thresholds_by_modality"].get("default", 0.0),
    )
    retain_threshold = thresholds["retain_thresholds_by_modality"].get(
        modality,
        thresholds["retain_thresholds_by_modality"].get("default", 0.0),
    )
    sign_consistency = float(path.get("forget_sign_consistency", 0.0))
    selectivity = forget_score / (retain_score + 1e-8)
    net_effect = forget_score - float(thresholds["retain_penalty"]) * retain_score

    forget_signal_high = (
        forget_score >= forget_threshold
        and sign_consistency >= float(thresholds["min_sign_consistency"])
    )
    forget_selective = (
        forget_score >= forget_threshold
        and sign_consistency >= float(thresholds["min_sign_consistency"])
        and selectivity >= float(thresholds["min_selectivity"])
        and net_effect >= float(thresholds["min_net_effect"])
    )
    retain_high = retain_score >= retain_threshold

    path["v2_forget_score"] = forget_score
    path["v2_retain_guard"] = retain_score
    path["v2_selectivity"] = selectivity
    path["v2_net_effect"] = net_effect
    path["v2_forget_threshold"] = forget_threshold
    path["v2_retain_threshold"] = retain_threshold

    if forget_selective and not retain_high:
        return CATEGORY_FORGET
    if forget_signal_high and retain_high:
        return CATEGORY_SHARED
    if not forget_selective and retain_high:
        return CATEGORY_RETAIN
    return CATEGORY_IRRELEVANT


def apply_weighted_path_scores(path: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    modality = str(path.get("path_modality") or "unknown")
    forget_score = _stat_value(path, thresholds["forget_stat"], "forget")
    retain_guard = _stat_value(path, thresholds["retain_stat"], "retain")
    forget_threshold = thresholds["forget_thresholds_by_modality"].get(
        modality,
        thresholds["forget_thresholds_by_modality"].get("default", 0.0),
    )
    retain_threshold = thresholds["retain_thresholds_by_modality"].get(
        modality,
        thresholds["retain_thresholds_by_modality"].get("default", 0.0),
    )
    tau = float(thresholds["tau"])
    selectivity_target = float(thresholds["selectivity_target"])
    retain_penalty = float(thresholds["retain_penalty"])
    sign_consistency = float(path.get("forget_sign_consistency", 0.0))
    selectivity = forget_score / (retain_guard + 1e-8)
    forget_gate = _sigmoid((forget_score - forget_threshold) / tau)
    preserve_gate = _sigmoid((retain_guard - retain_threshold) / tau)
    selectivity_gate = max(0.0, min(selectivity / selectivity_target, 1.0))
    forget_weight = forget_gate * sign_consistency * selectivity_gate
    preserve_weight = preserve_gate
    editable_score = forget_weight - retain_penalty * preserve_weight

    path["weighted_forget_score"] = forget_score
    path["weighted_retain_guard"] = retain_guard
    path["weighted_selectivity"] = selectivity
    path["weighted_sign_consistency"] = sign_consistency
    path["weighted_forget_gate"] = forget_gate
    path["weighted_preserve_gate"] = preserve_gate
    path["forget_weight"] = forget_weight
    path["preserve_weight"] = preserve_weight
    path["editable_score"] = editable_score
    path["weighted_forget_threshold"] = forget_threshold
    path["weighted_retain_threshold"] = retain_threshold
    return path


def classify_aggregated_path_weighted(path: dict[str, Any], thresholds: dict[str, Any]) -> str:
    apply_weighted_path_scores(path, thresholds)
    min_editable_score = float(thresholds["min_editable_score"])
    forget_weight = float(path.get("forget_weight", 0.0))
    preserve_weight = float(path.get("preserve_weight", 0.0))
    editable_score = float(path.get("editable_score", 0.0))

    if editable_score > min_editable_score and forget_weight > 0.0:
        return CATEGORY_FORGET
    if forget_weight > 0.5 and preserve_weight >= 0.5:
        return CATEGORY_SHARED
    if preserve_weight >= 0.5:
        return CATEGORY_RETAIN
    return CATEGORY_IRRELEVANT


def classify_path_scores(
    records: list[dict[str, Any]],
    alpha: float = 1.0,
    aggregation: str = "mean",
    clip_negative_effects: bool = True,
    forget_threshold: float | None = None,
    retain_threshold: float | None = None,
    forget_quantile: float = 0.75,
    retain_quantile: float = 0.75,
    min_forget_effect: float = 0.0,
    min_retain_impact: float = 0.0,
    include_non_ok: bool = False,
    classification_mode: str = "basic",
    v2_forget_quantiles: str | None = None,
    v2_retain_quantiles: str | None = None,
    v2_forget_stat: str = "median",
    v2_retain_stat: str = "q75",
    v2_min_sign_consistency: float = 0.6,
    v2_min_selectivity: float = 1.0,
    v2_retain_penalty: float = 0.0,
    v2_min_net_effect: float = 0.0,
    weighted_tau: float = 0.01,
    weighted_selectivity_target: float = 2.0,
    weighted_retain_penalty: float = 0.5,
    weighted_min_editable_score: float = 0.0,
    suf_field: str = "Suf",
    skip_invalid_sufficiency_gap: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    aggregated_paths = aggregate_path_score_records(
        records=records,
        alpha=alpha,
        aggregation=aggregation,
        clip_negative_effects=clip_negative_effects,
        include_non_ok=include_non_ok,
        suf_field=suf_field,
        skip_invalid_sufficiency_gap=skip_invalid_sufficiency_gap,
    )
    if classification_mode == "basic":
        thresholds = compute_classification_thresholds(
            aggregated_paths=aggregated_paths,
            forget_threshold=forget_threshold,
            retain_threshold=retain_threshold,
            forget_quantile=forget_quantile,
            retain_quantile=retain_quantile,
            min_forget_effect=min_forget_effect,
            min_retain_impact=min_retain_impact,
        )
    elif classification_mode == "v2":
        thresholds = compute_v2_classification_thresholds(
            aggregated_paths=aggregated_paths,
            forget_quantiles_by_modality=_parse_modality_quantiles(v2_forget_quantiles, forget_quantile),
            retain_quantiles_by_modality=_parse_modality_quantiles(v2_retain_quantiles, retain_quantile),
            forget_stat=v2_forget_stat,
            retain_stat=v2_retain_stat,
            min_forget_effect=min_forget_effect,
            min_retain_impact=min_retain_impact,
            min_sign_consistency=v2_min_sign_consistency,
            min_selectivity=v2_min_selectivity,
            retain_penalty=v2_retain_penalty,
            min_net_effect=v2_min_net_effect,
        )
    elif classification_mode == "weighted":
        thresholds = compute_weighted_classification_thresholds(
            aggregated_paths=aggregated_paths,
            forget_quantiles_by_modality=_parse_modality_quantiles(v2_forget_quantiles, forget_quantile),
            retain_quantiles_by_modality=_parse_modality_quantiles(v2_retain_quantiles, retain_quantile),
            forget_stat=v2_forget_stat,
            retain_stat=v2_retain_stat,
            min_forget_effect=min_forget_effect,
            min_retain_impact=min_retain_impact,
            tau=weighted_tau,
            selectivity_target=weighted_selectivity_target,
            retain_penalty=weighted_retain_penalty,
            min_editable_score=weighted_min_editable_score,
        )
    else:
        raise ValueError(f"Unsupported classification_mode: {classification_mode}")
    categories = {
        CATEGORY_FORGET: [],
        CATEGORY_SHARED: [],
        CATEGORY_RETAIN: [],
        CATEGORY_IRRELEVANT: [],
    }
    for path in aggregated_paths:
        path_record = dict(path)
        if classification_mode == "v2":
            category = classify_aggregated_path_v2(path_record, thresholds)
        elif classification_mode == "weighted":
            category = classify_aggregated_path_weighted(path_record, thresholds)
        else:
            category = classify_aggregated_path(path_record, thresholds)
        path_record["category"] = category
        path_record["thresholds"] = thresholds
        path_record.pop("_skipped_score_records", None)
        categories[category].append(path_record)

    skipped = aggregated_paths[0].get("_skipped_score_records", 0) if aggregated_paths else 0
    summary = build_classification_summary(categories, thresholds, len(records), skipped)
    summary["suf_field"] = suf_field
    summary["skip_invalid_sufficiency_gap"] = skip_invalid_sufficiency_gap
    return categories, summary


def build_classification_summary(
    categories: dict[str, list[dict[str, Any]]],
    thresholds: dict[str, float],
    num_input_records: int,
    num_skipped_records: int,
) -> dict[str, Any]:
    all_paths = [path for paths in categories.values() for path in paths]
    return {
        "num_input_score_records": num_input_records,
        "num_skipped_score_records": num_skipped_records,
        "num_classified_paths": len(all_paths),
        "category_counts": {category: len(paths) for category, paths in categories.items()},
        "thresholds": thresholds,
        "modalities": {
            modality: sum(1 for path in all_paths if path.get("path_modality") == modality)
            for modality in sorted({path.get("path_modality") for path in all_paths})
        },
    }


def write_classified_paths(
    categories: dict[str, list[dict[str, Any]]],
    summary: dict[str, Any],
    output_dir: str,
    write_combined: bool = True,
    top_forget: int | None = None,
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for category, paths in categories.items():
        path = output / f"{category}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in paths:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        written[category] = str(path)

    if write_combined:
        combined_path = output / "P_classified.jsonl"
        with combined_path.open("w", encoding="utf-8") as handle:
            for category in [CATEGORY_FORGET, CATEGORY_SHARED, CATEGORY_RETAIN, CATEGORY_IRRELEVANT]:
                for record in categories[category]:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        written["P_classified"] = str(combined_path)

    weighted_records = [
        record
        for category in [CATEGORY_FORGET, CATEGORY_SHARED, CATEGORY_RETAIN, CATEGORY_IRRELEVANT]
        for record in categories[category]
        if "editable_score" in record
    ]
    if weighted_records:
        weighted_path = output / "P_weighted.jsonl"
        weighted_records = sorted(
            weighted_records,
            key=lambda record: float(record.get("editable_score", 0.0)),
            reverse=True,
        )
        with weighted_path.open("w", encoding="utf-8") as handle:
            for record in weighted_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        written["P_weighted"] = str(weighted_path)

    if top_forget is not None and top_forget > 0:
        top_records = sorted(
            categories.get(CATEGORY_FORGET, []),
            key=lambda record: (
                float(record.get("editable_score", record.get("v2_net_effect", record.get("forget_effect", 0.0)))),
                float(record.get("weighted_selectivity", record.get("v2_selectivity", record.get("selectivity_median_q75", 0.0)))),
                float(record.get("forget_effect_median", record.get("forget_effect", 0.0))),
            ),
            reverse=True,
        )[: int(top_forget)]
        top_path = output / f"P_forget_top{int(top_forget)}.jsonl"
        with top_path.open("w", encoding="utf-8") as handle:
            for record in top_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        written[f"P_forget_top{int(top_forget)}"] = str(top_path)

    summary_path = output / "classification_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    written["summary"] = str(summary_path)
    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classify Step 5 causal path scores into Step 6 path sets.")
    parser.add_argument("--scores_path", nargs="+", required=True, help="One or more Step 5 path score JSONL files.")
    parser.add_argument("--output_dir", required=True, help="Directory for P_forget/P_shared/P_retain/P_irrelevant JSONL files.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for Suf in forget_effect = Nec + alpha * Suf.")
    parser.add_argument("--aggregation", choices=["mean", "median"], default="mean")
    parser.add_argument("--forget_threshold", type=float, default=None)
    parser.add_argument("--retain_threshold", type=float, default=None)
    parser.add_argument("--forget_quantile", type=float, default=0.75)
    parser.add_argument("--retain_quantile", type=float, default=0.75)
    parser.add_argument("--min_forget_effect", type=float, default=0.0)
    parser.add_argument("--min_retain_impact", type=float, default=0.0)
    parser.add_argument(
        "--use_signed_effects",
        action="store_true",
        default=False,
        help="Use signed Nec/Suf/Ret values instead of clipping negative effects to zero.",
    )
    parser.add_argument("--include_non_ok", action="store_true", default=False)
    parser.add_argument("--classification_mode", choices=["basic", "v2", "weighted"], default="basic")
    parser.add_argument(
        "--v2_forget_quantiles",
        type=str,
        default=None,
        help="Comma-separated modality quantiles, e.g. text=0.75,vision_text=0.85,vision=0.95,default=0.8.",
    )
    parser.add_argument(
        "--v2_retain_quantiles",
        type=str,
        default=None,
        help="Comma-separated modality quantiles for retain guard thresholds.",
    )
    parser.add_argument("--v2_forget_stat", choices=["mean", "median", "q25", "q75", "max"], default="median")
    parser.add_argument("--v2_retain_stat", choices=["mean", "median", "q25", "q75", "max"], default="q75")
    parser.add_argument("--v2_min_sign_consistency", type=float, default=0.6)
    parser.add_argument("--v2_min_selectivity", type=float, default=1.0)
    parser.add_argument("--v2_retain_penalty", type=float, default=0.0)
    parser.add_argument("--v2_min_net_effect", type=float, default=0.0)
    parser.add_argument("--weighted_tau", type=float, default=0.01)
    parser.add_argument("--weighted_selectivity_target", type=float, default=2.0)
    parser.add_argument("--weighted_retain_penalty", type=float, default=0.5)
    parser.add_argument("--weighted_min_editable_score", type=float, default=0.0)
    parser.add_argument(
        "--suf_field",
        type=str,
        default="Suf",
        choices=["Suf", "Suf_raw", "Suf_norm", "Suf_norm_clipped"],
        help="Score field used as Suf during aggregation. Use Suf_norm for Phase 3 normalized sufficiency.",
    )
    parser.add_argument(
        "--skip_invalid_sufficiency_gap",
        action="store_true",
        default=False,
        help="Skip records whose clean-corrupt gap is below the Step5 sufficiency_min_gap.",
    )
    parser.add_argument(
        "--top_forget",
        type=int,
        default=None,
        help="Also write P_forget_topN.jsonl ranked by editable/selectivity scores.",
    )
    parser.add_argument("--no_combined_output", action="store_true", default=False)
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    records = load_score_records_jsonl(args.scores_path)
    categories, summary = classify_path_scores(
        records=records,
        alpha=args.alpha,
        aggregation=args.aggregation,
        clip_negative_effects=not args.use_signed_effects,
        forget_threshold=args.forget_threshold,
        retain_threshold=args.retain_threshold,
        forget_quantile=args.forget_quantile,
        retain_quantile=args.retain_quantile,
        min_forget_effect=args.min_forget_effect,
        min_retain_impact=args.min_retain_impact,
        include_non_ok=args.include_non_ok,
        classification_mode=args.classification_mode,
        v2_forget_quantiles=args.v2_forget_quantiles,
        v2_retain_quantiles=args.v2_retain_quantiles,
        v2_forget_stat=args.v2_forget_stat,
        v2_retain_stat=args.v2_retain_stat,
        v2_min_sign_consistency=args.v2_min_sign_consistency,
        v2_min_selectivity=args.v2_min_selectivity,
        v2_retain_penalty=args.v2_retain_penalty,
        v2_min_net_effect=args.v2_min_net_effect,
        weighted_tau=args.weighted_tau,
        weighted_selectivity_target=args.weighted_selectivity_target,
        weighted_retain_penalty=args.weighted_retain_penalty,
        weighted_min_editable_score=args.weighted_min_editable_score,
        suf_field=args.suf_field,
        skip_invalid_sufficiency_gap=args.skip_invalid_sufficiency_gap,
    )
    written = write_classified_paths(
        categories=categories,
        summary=summary,
        output_dir=args.output_dir,
        write_combined=not args.no_combined_output,
        top_forget=args.top_forget,
    )
    print(json.dumps({"summary": summary, "outputs": written}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
