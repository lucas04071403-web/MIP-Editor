import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor

from clear import CLEAR_Dataset
from fisher import calculate_fisher
from ig import calculate_ig
from load_model import load_peft_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_directory", required=True)
    parser.add_argument("--model", default="Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--dataset", default="clear")
    parser.add_argument("--forget_ratio", type=int, default=5)
    parser.add_argument("--base_path", required=True)
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--output_tag", default="")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--image_resize", type=int, default=224)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--ig_total_step", type=int, default=4)
    parser.add_argument("--num_fisher_integrate_step", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_file_path", required=True)
    parser.add_argument("--which", choices=["visual", "text", "both"], default="both")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = f"{args.llm_directory}{args.model}"
    processor = AutoProcessor.from_pretrained(model_path, padding_side="left")
    retain_path = Path(args.base_path) / f"CLEAR/retain{100 - args.forget_ratio}+tofu"
    dataset = CLEAR_Dataset(str(retain_path), processor, args.image_resize, args.model, train=True)
    if args.max_samples and args.max_samples > 0:
        dataset_for_loader = Subset(dataset, list(range(min(args.max_samples, len(dataset)))))
    else:
        dataset_for_loader = dataset

    retain_loader = DataLoader(dataset_for_loader, batch_size=args.batch_size, collate_fn=dataset.collate)
    retain_text_loader = DataLoader(dataset_for_loader, batch_size=args.batch_size, collate_fn=dataset.collate_text)

    model_args = SimpleNamespace(**vars(args))
    model = load_peft_model(model_args, trainable=False)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model = model.eval()

    suffix = args.output_tag or f"retain{100 - args.forget_ratio}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.which in ("visual", "both"):
        visual = calculate_fisher(model, retain_loader, args).to(torch.bfloat16)
        visual_path = args.output_dir / f"multi_fisher_{suffix}_{args.dataset}_{args.model}.pt"
        torch.save(visual, visual_path)
        print(f"saved {visual_path} shape={tuple(visual.shape)}")

    if args.which in ("text", "both"):
        text = calculate_ig(model, retain_text_loader, args.topk, args.ig_total_step).to(torch.bfloat16)
        text_path = args.output_dir / f"text_ja_{suffix}_{args.dataset}_{args.model}.pt"
        torch.save(text, text_path)
        print(f"saved {text_path} shape={tuple(text.shape)}")


if __name__ == "__main__":
    main()
