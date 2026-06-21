import gc
import time
import torch
import numpy as np
import random
from load_model import load_base_model, load_model, load_peft_model, load_full_model_from_path
from load_data import load_data_train,  load_data_retain, load_data_forget, load_data_finetune
from train_eval import train, evaluate_clf, evaluate_gen
from unlearning import ga_difference_training
from ours import our
from cope_mip import cope_mip
from phase3_matrix import run_phase3_matrix, set_phase3_matrix_tokenizer
from cope_path_scoring import export_causal_scores, export_mip_candidates, load_candidates_json, load_mip_candidates
from torch.utils.data import DataLoader, WeightedRandomSampler

from transformers import AutoProcessor, set_seed
import argparse
from remote_openai_client import DEFAULT_REMOTE_BASE_URL, DEFAULT_REMOTE_MODEL

weight_prune = False


# Configurations
seed = 42
epochs = 1
finetune_epochs = 1
batch_size = 6
learning_rate = 5e-4
noise_scale = 1000
image_resize = 224
# forget_ratio = 1
forget_ratio = 5
topk = 5
rmu_layer_id = 7 
rmu_steering_coeff = 1.0 
rmu_alpha = 0.5
rmu_beta = 1 - rmu_alpha
rmu_coeffs = 10.0

num_fisher_integrate_step = 4
ig_total_step = 4
train_flag = False
eval_flag = False
use_neuron_cache_flag = True
device = "cuda"
dataset = "clear"
unlearning = "our"


model = "Qwen2.5-VL-3B-Instruct" 
base_path = "path/to/your/base/directory/"
llm_directory = base_path + "llms/"
output_file_path = "path/to/your/output/directory/"
if "mllmu" in dataset:
    train_path = "datasets/MLLMU-Bench/ft_Data/train-00000-of-00001.parquet"
    fullset_path = "datasets/MLLMU-Bench/Full_Set/train-00000-of-00001.parquet"
    test_path = "datasets/MLLMU-Bench/Test_Set/test-00000-of-00001.parquet"
if "clear" in dataset:
    train_path = "datasets/CLEAR/full+tofu"
    fullset_path = "datasets/CLEAR/full"
    test_path = "datasets/CLEAR/test.jsonl"
path_path = "influential_paths/"
score_llm = "Qwen2-7B-Instruct"



# Argument parsing
parser = argparse.ArgumentParser()


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


parser.add_argument("--epochs", type=int, default=epochs)
parser.add_argument("--finetune_epochs", type=int, default=finetune_epochs)
parser.add_argument("--batch_size", type=int, default=batch_size)
parser.add_argument("--learning_rate", type=float, default=learning_rate)
parser.add_argument("--train_flag", type=str2bool, default=train_flag)
parser.add_argument("--eval_flag", type=str2bool, default=eval_flag)
parser.add_argument("--use_neuron_cache_flag", type=str2bool, default=use_neuron_cache_flag)
parser.add_argument("--unlearning", type=str, default=unlearning)
parser.add_argument("--noise_scale", type=float, default=noise_scale)
parser.add_argument("--device", type=str, default=device)
parser.add_argument("--dataset", type=str, default=dataset)
parser.add_argument("--image_resize", type=int, default=image_resize)
parser.add_argument("--topk", type=int, default=topk)
parser.add_argument("--ig_total_step", type=int, default=ig_total_step)
parser.add_argument("--num_fisher_integrate_step", type=int, default=num_fisher_integrate_step)
parser.add_argument("--forget_ratio", type=int, default=forget_ratio)
parser.add_argument("--seed", type=int, default=seed)
parser.add_argument("--model", type=str, default=model)
parser.add_argument("--llm_directory", type=str, default=llm_directory)
parser.add_argument("--base_path", type=str, default=base_path)
parser.add_argument("--path_path", type=str, default=path_path)
parser.add_argument("--train_path", type=str, default=train_path)
parser.add_argument("--fullset_path", type=str, default=fullset_path)
parser.add_argument("--test_path", type=str, default=test_path)
parser.add_argument("--output_file_path", type=str, default=output_file_path)
parser.add_argument("--score_llm", type=str, default=score_llm)
parser.add_argument("--model_cache_suffix", type=str, default="")
parser.add_argument("--save_model_cache", type=str2bool, default=True)
parser.add_argument("--eval_only_model_path", type=str, default="")
parser.add_argument("--eval_max_samples_per_split", type=int, default=0)
parser.add_argument("--eval_max_scores", type=int, default=0)
parser.add_argument("--eval_backend", choices=["local", "remote"], default="local")
parser.add_argument("--score_backend", choices=["local", "remote"], default="local")
parser.add_argument("--remote_base_url", type=str, default=DEFAULT_REMOTE_BASE_URL)
parser.add_argument("--remote_model", type=str, default=DEFAULT_REMOTE_MODEL)
parser.add_argument("--remote_api_key", type=str, default="dummy")
parser.add_argument("--remote_timeout", type=int, default=180)
parser.add_argument("--remote_retries", type=int, default=2)
parser.add_argument("--rmu_layer_id", type=int, default=rmu_layer_id)
parser.add_argument("--rmu_steering_coeff", type=float, default=rmu_steering_coeff)
parser.add_argument("--rmu_alpha", type=float, default=rmu_alpha)
parser.add_argument("--rmu_beta", type=float, default=rmu_beta)
parser.add_argument("--rmu_coeffs", type=float, default=rmu_coeffs)
parser.add_argument("--rmu_target_mode", choices=["random", "retain_orthogonal"], default="random")
parser.add_argument("--rmu_retain_subspace_batches", type=int, default=16)
parser.add_argument("--rmu_retain_subspace_rank", type=int, default=64)

parser.add_argument("--ptm_ckpt_batch_size", type=int, default=16)
parser.add_argument("--weight_prune", type=str2bool, default=weight_prune)


parser.add_argument("--baseline_forget_training_epochs", type=int, default=1)
parser.add_argument("--baseline_npo_beta", type=float, default=0.4)
parser.add_argument("--baseline_npo_epoch", type=int, default=1)

parser.add_argument("--cope_generate_candidates_only", type=str2bool, default=False)
parser.add_argument("--cope_score_candidates_only", type=str2bool, default=False)
parser.add_argument("--cope_candidates_path", type=str, default="")
parser.add_argument("--cope_topm_per_layer", type=int, default=2)
parser.add_argument("--cope_candidate_group_size", type=int, default=5)
parser.add_argument(
    "--cope_candidate_score_aggregation",
    choices=["sum", "mean", "abs_sum", "abs_mean"],
    default="sum",
)
parser.add_argument("--cope_intervention", choices=["zero", "dampen"], default="zero")
parser.add_argument("--cope_dampen_alpha", type=float, default=0.0)
parser.add_argument("--cope_token_policy", choices=["first", "all", "answer_tokens"], default="first")
parser.add_argument("--cope_score_max_candidates", type=int, default=16)
parser.add_argument("--cope_score_max_random_candidates", type=int, default=16)
parser.add_argument(
    "--cope_score_sampling_mode",
    choices=["sequential", "balanced_by_modality"],
    default="sequential",
)
parser.add_argument("--cope_score_max_batches", type=int, default=1)
parser.add_argument("--cope_causal_batches", type=int, default=0)
parser.add_argument("--cope_retain_batches", type=int, default=0)
parser.add_argument("--cope_budget_mode", choices=["top_global"], default="top_global")
parser.add_argument("--cope_budget", type=int, default=256)
parser.add_argument("--cope_min_ce_f", type=float, default=0.0)
parser.add_argument("--cope_min_selectivity", type=float, default=float("-inf"))
parser.add_argument("--cope_finetune_max_batches", type=int, default=0)
parser.add_argument("--cope_save_diagnostics", type=str2bool, default=True)
parser.add_argument("--cope_skip_final_eval", type=str2bool, default=False)
parser.add_argument("--cope_persist_final_intervention", type=str2bool, default=False)
parser.add_argument(
    "--cope_ablation_mode",
    choices=["hook_plus_rmu", "hook_only", "rmu_only"],
    default="hook_plus_rmu",
)
parser.add_argument("--cope_include_random_candidates", type=str2bool, default=False)
parser.add_argument("--cope_selectivity_eps", type=float, default=1e-6)
parser.add_argument("--cope_random_seed", type=int, default=42)
parser.add_argument(
    "--phase3_matrix_mode",
    choices=["salun_score_hook_only", "ssd_dampen_hook_only", "selective_prune_hook_only"],
    default="salun_score_hook_only",
)
parser.add_argument(
    "--phase3_matrix_saliency_source",
    choices=["answer_tokens", "option_margin", "mixed"],
    default="mixed",
)
parser.add_argument("--phase3_matrix_saliency_batches", type=int, default=2)
parser.add_argument("--phase3_matrix_retain_batches", type=int, default=2)
parser.add_argument("--phase3_matrix_topm_per_layer", type=int, default=4)
parser.add_argument("--phase3_matrix_saliency_eps", type=float, default=1e-8)
parser.add_argument("--phase3_matrix_ssd_alpha", type=float, default=0.0)
parser.add_argument("--phase3_matrix_prune_budget", type=int, default=512)
parser.add_argument(
    "--phase3_matrix_prune_source",
    choices=["attribution", "random"],
    default="attribution",
)

parser.add_argument("--this_run_id", type=str, default=time.strftime("%m%d_%H%M%S"))
parser.add_argument("--this_run_description", type=str, default="")

args = parser.parse_args()



def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    
setup_seed(args.seed)

def main():
    if args.cope_generate_candidates_only:
        output_path, payload = export_mip_candidates(args)
        print(f"COPE-MIP candidates saved to {output_path}")
        print(
            "candidate_count="
            f"{len(payload['candidates'])}, random_candidate_count={len(payload['random_candidates'])}"
        )
        return

    if args.cope_score_candidates_only:
        model_path = f"{args.llm_directory}{args.model}"
        processor = AutoProcessor.from_pretrained(model_path, padding_side='left')
        forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
        retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)
        _, forgetloader, _, retainloader, _, _, _, _, _ = load_data_finetune(
            processor,
            forget_indices_eval,
            retain_indices_eval,
            args,
        )
        model = load_base_model(args).eval()
        if args.cope_candidates_path:
            candidates = load_candidates_json(
                args.cope_candidates_path,
                include_random=args.cope_include_random_candidates,
            )
        else:
            candidates = load_mip_candidates(args)
        output_path, scores = export_causal_scores(model, candidates, forgetloader, retainloader, args)
        print(f"COPE-MIP causal scores saved to {output_path}")
        print(f"scored_candidate_count={len(scores)}")
        if scores:
            print(
                "top_selectivity="
                f"{scores[0]['selectivity']:.6f}, top_CE_f={scores[0]['CE_f']:.6f}, "
                f"top_CE_r={scores[0]['CE_r']:.6f}"
            )
        return

    has_unlearning = args.unlearning is not None and args.unlearning != ''
    needs_local_model = args.train_flag or has_unlearning or args.eval_backend == "local"
    model = None

    if needs_local_model:
        model_path = f"{args.llm_directory}{args.model}"
        processor = AutoProcessor.from_pretrained(model_path, padding_side='left')
    else:
        processor = None
    # forgetset, forget_loader, retainset, retain_loader = load_random_dataset(processor, args)
    forgetset_clf_eval, forgetset_gen_eval, forget_indices_eval = load_data_forget(processor, args)
    retainset_clf_eval, retainset_gen_eval, retain_indices_eval = load_data_retain(processor, args)

    if args.train_flag or has_unlearning:
        forgetset_train, forgetloader, retainset_train, retainloader, forget_text_loader, retain_text_loader, forget_indices, retain_indices, collate = load_data_finetune(processor, forget_indices_eval, retain_indices_eval, args)
    if args.train_flag:
        model = load_model(args, visual_trainable=False)
        processor.tokenizer.padding_side = 'right' 
        trainset, train_loader = load_data_train(processor, args)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        model = train(model, train_loader, optimizer, args)
        processor.tokenizer.padding_side = 'left'  # Reset padding side after training

    if needs_local_model and args.eval_only_model_path:
        model = load_full_model_from_path(args, args.eval_only_model_path)
    elif needs_local_model:
        batch_size = args.batch_size
        args.batch_size = args.ptm_ckpt_batch_size
        model = load_peft_model(args, trainable=True)
        args.batch_size = batch_size

    if args.eval_flag:
        print("Evaluating before forgetting")
        with torch.no_grad():
            evaluate_clf(forgetset_clf_eval, processor, 'forget', 'multi', args, model)
            evaluate_clf(retainset_clf_eval, processor, 'retain', 'multi', args, model)
            evaluate_gen(forgetset_gen_eval, processor, 'forget', 'multi', args, model)
            evaluate_gen(retainset_gen_eval, processor, 'retain', 'multi', args, model)
            if 'mllmu' in args.dataset: # clear doesn't got text clf task
                evaluate_clf(forgetset_clf_eval, processor, 'forget', 'text', args, model)
                evaluate_clf(retainset_clf_eval, processor, 'retain', 'text', args, model)
            evaluate_gen(forgetset_gen_eval, processor, 'forget', 'text', args, model)
            evaluate_gen(retainset_gen_eval, processor, 'retain', 'text', args, model)
    if not has_unlearning:
        return

    if args.unlearning == "ga":
        model = ga_difference_training(forgetloader, retainloader, model, args)
    elif args.unlearning == "kl":
        from unlearning import kl_min
        vanilla_model = load_base_model(args).eval()
        model = kl_min(forgetloader, retainloader, model, vanilla_model, args)
    elif args.unlearning == "npo":
        from unlearning import npo
        ep = args.epochs
        model.cpu()
        args.epochs = args.baseline_npo_epoch
        batch_size = args.batch_size
        args.batch_size = 4
        model_finetune_on_retainset = load_model(args)
        model_finetune_on_retainset = train(model_finetune_on_retainset, 
                                            retainloader, 
                                            torch.optim.Adam(model_finetune_on_retainset.parameters(), lr=args.learning_rate), 
                                            args,
                                            save=True,
                                            save_identifier=f"trainOnRetainSet{args.forget_ratio}",
                                            skip_train_if_exists=True)
        model.to(args.device)
        args.batch_size = batch_size
        args.epochs = ep
        gc.collect()
        torch.cuda.empty_cache()
        model = npo(forgetloader, retainloader, model, model_finetune_on_retainset, args)
    elif args.unlearning == "our":
        model = model.merge_and_unload()
        model.requires_grad_(True)
        sampler = WeightedRandomSampler(weights=[1.0] * len(forget_indices), num_samples=len(retain_indices), replacement=True)
        sampled_forget_loader = DataLoader(forgetset_train, sampler=sampler, batch_size=args.batch_size, collate_fn=collate)
        model = our(model, forgetloader, forget_text_loader, forget_indices, retainloader, retain_text_loader, retain_indices, sampled_forget_loader, args)
    elif args.unlearning == "cope_mip":
        model = model.merge_and_unload()
        model.requires_grad_(True)
        sampler = WeightedRandomSampler(weights=[1.0] * len(forget_indices), num_samples=len(retain_indices), replacement=True)
        sampled_forget_loader = DataLoader(forgetset_train, sampler=sampler, batch_size=args.batch_size, collate_fn=collate)
        model = cope_mip(
            model,
            forgetloader,
            forget_text_loader,
            retainloader,
            retain_text_loader,
            sampled_forget_loader,
            args,
        )
    elif args.unlearning == "phase3_matrix":
        model = model.merge_and_unload()
        model.requires_grad_(True)
        set_phase3_matrix_tokenizer(processor.tokenizer)
        model = run_phase3_matrix(
            model,
            forgetloader,
            retainloader,
            args,
        )
    elif args.unlearning == "manu":
        model = model.merge_and_unload()
        from manu import MANUPruner
        pruner = MANUPruner(model, args.device)
        forget_score = pruner.compute_importance(model, forgetloader)
        gc.collect()
        torch.cuda.empty_cache()
        retain_score = pruner.compute_importance(model, retainloader)
        gc.collect()
        torch.cuda.empty_cache()
        model, cancel = pruner.prune(model, forget_score, retain_score)

    else:
        assert False, f"Unknown unlearning method: {args.unlearning}"

    if args.unlearning == "cope_mip" and args.cope_skip_final_eval:
        print("Skipping final evaluation because --cope_skip_final_eval True")
        return

    with torch.no_grad():
        with torch.no_grad():
            evaluate_clf(forgetset_clf_eval, processor, 'forget', 'multi', args, model)
            evaluate_clf(retainset_clf_eval, processor, 'retain', 'multi', args, model)
            evaluate_gen(forgetset_gen_eval, processor, 'forget', 'multi', args, model)
            evaluate_gen(retainset_gen_eval, processor, 'retain', 'multi', args, model)
            if 'mllmu' in args.dataset: # clear doesn't got text clf task
                evaluate_clf(forgetset_clf_eval, processor, 'forget', 'text', args, model)
                evaluate_clf(retainset_clf_eval, processor, 'retain', 'text', args, model)
            evaluate_gen(forgetset_gen_eval, processor, 'forget', 'text', args, model)
            evaluate_gen(retainset_gen_eval, processor, 'retain', 'text', args, model)


if __name__ == "__main__":
    main()
