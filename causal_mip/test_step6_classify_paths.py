import json
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_mip.causal_scores.classify_paths import (
    CATEGORY_FORGET,
    CATEGORY_IRRELEVANT,
    CATEGORY_RETAIN,
    CATEGORY_SHARED,
    classify_path_scores,
    load_score_records_jsonl,
    write_classified_paths,
)


def _record(path_id, pair_id, nec, suf, ret, modality="text"):
    return {
        "pair_id": pair_id,
        "path_id": path_id,
        "path_source": "test",
        "path_modality": modality,
        "mip_score": 1.0,
        "num_nodes": 2,
        "num_patchable_nodes": 2,
        "status": "ok",
        "Nec": nec,
        "Suf": suf,
        "Ret": ret,
    }


def _record_with_norm(path_id, pair_id, nec, suf, suf_norm, ret, gap_valid=True):
    record = _record(path_id, pair_id, nec, suf, ret)
    record["Suf_raw"] = suf
    record["Suf_norm"] = suf_norm
    record["sufficiency_gap_is_valid"] = gap_valid
    return record


def test_explicit_threshold_classification():
    records = [
        _record("p_forget", "pair_0", 0.8, 0.2, 0.1),
        _record("p_forget", "pair_1", 0.6, 0.0, 0.0),
        _record("p_shared", "pair_0", 0.8, 0.1, 0.9),
        _record("p_retain", "pair_0", 0.1, 0.0, 0.8),
        _record("p_irrelevant", "pair_0", 0.0, 0.0, 0.0),
        _record("p_skipped", "pair_0", None, None, None),
    ]
    categories, summary = classify_path_scores(
        records,
        alpha=1.0,
        forget_threshold=0.5,
        retain_threshold=0.5,
    )

    assert [record["path_id"] for record in categories[CATEGORY_FORGET]] == ["p_forget"]
    assert [record["path_id"] for record in categories[CATEGORY_SHARED]] == ["p_shared"]
    assert [record["path_id"] for record in categories[CATEGORY_RETAIN]] == ["p_retain"]
    assert [record["path_id"] for record in categories[CATEGORY_IRRELEVANT]] == ["p_irrelevant"]
    assert summary["num_input_score_records"] == 6
    assert summary["num_skipped_score_records"] == 1
    assert summary["num_classified_paths"] == 4


def test_jsonl_io():
    records = [
        _record("p_forget", "pair_0", 1.0, 0.0, 0.0),
        _record("p_irrelevant", "pair_0", 0.0, 0.0, 0.0),
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = Path(temp_dir) / "scores.jsonl"
        with input_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

        loaded = load_score_records_jsonl([str(input_path)])
        categories, summary = classify_path_scores(
            loaded,
            forget_threshold=0.5,
            retain_threshold=0.5,
        )
        outputs = write_classified_paths(categories, summary, str(Path(temp_dir) / "classified"), top_forget=1)

        assert Path(outputs[CATEGORY_FORGET]).exists()
        assert Path(outputs[CATEGORY_SHARED]).exists()
        assert Path(outputs[CATEGORY_RETAIN]).exists()
        assert Path(outputs[CATEGORY_IRRELEVANT]).exists()
        assert Path(outputs["P_classified"]).exists()
        assert Path(outputs["summary"]).exists()
        assert Path(outputs["P_forget_top1"]).exists()


def test_v2_stability_and_selectivity_classification():
    records = []
    for idx in range(4):
        records.append(_record("stable_forget", f"pair_{idx}", 0.8, 0.0, 0.05, modality="text"))
        records.append(_record("shared", f"pair_{idx}", 0.9, 0.0, 0.9, modality="text"))
        records.append(_record("retain", f"pair_{idx}", 0.05, 0.0, 0.8, modality="text"))
    records.extend(
        [
            _record("unstable_forget", "pair_0", 1.0, 0.0, 0.0, modality="text"),
            _record("unstable_forget", "pair_1", -1.0, 0.0, 0.0, modality="text"),
            _record("unstable_forget", "pair_2", 1.0, 0.0, 0.0, modality="text"),
            _record("unstable_forget", "pair_3", -1.0, 0.0, 0.0, modality="text"),
        ]
    )
    categories, summary = classify_path_scores(
        records,
        classification_mode="v2",
        forget_quantile=0.5,
        retain_quantile=0.5,
        v2_forget_stat="median",
        v2_retain_stat="q75",
        v2_min_sign_consistency=0.75,
        v2_min_selectivity=2.0,
    )

    assert [record["path_id"] for record in categories[CATEGORY_FORGET]] == ["stable_forget"]
    assert [record["path_id"] for record in categories[CATEGORY_SHARED]] == ["shared"]
    assert [record["path_id"] for record in categories[CATEGORY_RETAIN]] == ["retain"]
    assert "unstable_forget" in [record["path_id"] for record in categories[CATEGORY_IRRELEVANT]]
    assert summary["thresholds"]["classification_mode"] == "v2"


def test_weighted_classification_outputs_soft_weights():
    records = []
    for idx in range(4):
        records.append(_record("selective_forget", f"pair_{idx}", 0.8, 0.0, 0.05, modality="text"))
        records.append(_record("shared_path", f"pair_{idx}", 0.8, 0.0, 0.8, modality="text"))
        records.append(_record("retain_path", f"pair_{idx}", 0.05, 0.0, 0.8, modality="text"))

    categories, summary = classify_path_scores(
        records,
        classification_mode="weighted",
        forget_quantile=0.5,
        retain_quantile=0.5,
        v2_forget_stat="median",
        v2_retain_stat="q75",
        weighted_tau=0.1,
        weighted_selectivity_target=2.0,
        weighted_retain_penalty=0.5,
    )
    all_records = [record for paths in categories.values() for record in paths]
    selective = next(record for record in all_records if record["path_id"] == "selective_forget")

    assert summary["thresholds"]["classification_mode"] == "weighted"
    assert selective["forget_weight"] > selective["preserve_weight"]
    assert selective["editable_score"] > 0.0

    with tempfile.TemporaryDirectory() as temp_dir:
        outputs = write_classified_paths(categories, summary, str(Path(temp_dir) / "weighted"))
        assert "P_weighted" in outputs
        weighted_records = load_score_records_jsonl([outputs["P_weighted"]])
        assert any(record["path_id"] == "selective_forget" for record in weighted_records)


def test_normalized_sufficiency_field_and_gap_filter():
    records = [
        _record_with_norm("p_norm", "pair_0", 0.1, 0.0, 0.8, 0.0, gap_valid=True),
        _record_with_norm("p_raw", "pair_0", 0.1, 0.7, 0.0, 0.0, gap_valid=True),
        _record_with_norm("p_invalid", "pair_0", 1.0, 1.0, None, 0.0, gap_valid=False),
    ]

    categories, summary = classify_path_scores(
        records,
        alpha=1.0,
        forget_threshold=0.5,
        retain_threshold=0.5,
        suf_field="Suf_norm",
        skip_invalid_sufficiency_gap=True,
    )

    assert [record["path_id"] for record in categories[CATEGORY_FORGET]] == ["p_norm"]
    assert [record["path_id"] for record in categories[CATEGORY_IRRELEVANT]] == ["p_raw"]
    assert summary["num_skipped_score_records"] == 1
    assert summary["suf_field"] == "Suf_norm"
    assert summary["skip_invalid_sufficiency_gap"] is True


def main():
    test_explicit_threshold_classification()
    test_jsonl_io()
    test_v2_stability_and_selectivity_classification()
    test_weighted_classification_outputs_soft_weights()
    test_normalized_sufficiency_field_and_gap_filter()
    print("Step 6 path-classification tests passed.")


if __name__ == "__main__":
    main()
