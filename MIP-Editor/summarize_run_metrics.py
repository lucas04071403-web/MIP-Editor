import argparse
import json
from pathlib import Path


def metric_from_log(path: Path):
    data = json.load(path.open())
    split = data.get("dataset_split")
    modality = data.get("data_modality")
    kind = path.name.split("_", 1)[0]
    key = f"{split}_{kind}_{modality}"
    value = data.get("acc_by_llm")
    if value is None:
        value = data.get("acc")
    if value is None:
        value = data.get("rouge1")
    return key, value, len(data.get("preds", [])), path.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()

    for run in args.runs:
        print(run)
        summary_path = args.outputs / "cope_diagnostics" / run / "cope_mip_summary.json"
        if summary_path.exists():
            summary = json.load(summary_path.open())
            print(
                "  selected_neurons="
                f"{summary.get('selected_neuron_count')} "
                f"by_modality={summary.get('selected_neuron_count_by_modality')} "
                f"mode={summary.get('ablation_mode')} persist={summary.get('persist_final_intervention')} "
                f"budget={summary.get('budget')}"
            )
        else:
            print("  summary=missing")

        loss_path = args.outputs / f"loss_{run}.json"
        if loss_path.exists():
            losses = json.load(loss_path.open())
            print(f"  loss_steps={len(losses)} last={losses[-1] if losses else None}")
        else:
            print("  loss=missing")

        log_dir = args.outputs / "logs" / run
        if not log_dir.exists():
            print("  eval_logs=missing")
            continue
        for path in sorted(log_dir.glob("*.json")):
            key, value, n, name = metric_from_log(path)
            print(f"  {key}: {value} n={n} file={name}")


if __name__ == "__main__":
    main()
