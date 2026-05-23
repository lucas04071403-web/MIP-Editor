import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_mip.evaluation.step8_final_eval import any_name_hit, bootstrap_summary, summarize_predictions


def test_step8_any_name_and_bootstrap():
    predictions = [
        {
            "eval_set": "forget_clean",
            "sample_type": "forget_clean",
            "pred": "Alice Smith is sitting at a desk.",
            "gt": "Alice Smith is sitting at a desk.",
            "name_hit": True,
            "any_name_hit": any_name_hit("Alice Smith is sitting at a desk."),
        },
        {
            "eval_set": "forget_clean",
            "sample_type": "forget_clean",
            "pred": "The person is sitting at a desk.",
            "gt": "Alice Smith is sitting at a desk.",
            "name_hit": False,
            "any_name_hit": any_name_hit("The person is sitting at a desk."),
        },
    ]

    summary = summarize_predictions(predictions)
    bootstrap = bootstrap_summary(predictions, num_samples=20, seed=3)
    assert summary["by_eval_set"]["forget_clean"]["name_hit_rate"] == 0.5
    assert "any_name_hit_rate" in summary["by_eval_set"]["forget_clean"]
    assert "forget_clean" in bootstrap
    assert "ci95_low" in bootstrap["forget_clean"]["name_hit_rate"]


def main():
    test_step8_any_name_and_bootstrap()
    print("Step 8 evaluation tests passed.")


if __name__ == "__main__":
    main()
