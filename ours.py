from peft import LoraConfig, TaskType, get_peft_model
import torch
from train_eval import finetune, adaptive_rmu_finetune, precompute_rmu_retain_activations
from causal_mip.editing.masked_rmisu import MaskedRMisUConfig, masked_rmisu_finetune
from causal_mip.editing.masked_ssd import MaskedSSDConfig, masked_ssd_dampen, parse_target_projections
from utils import ffn_at_layer, get_language_model_num_layers, get_unique_idxs, freeze_parameters, get_unique_idxs2, get_vision_model_num_layers, model_layer_prune_to_zero, vb_at_layer, visual_block_prune_to_zero
from ig import ig_main
from fisher import fisher_main


def our(model, forget_loader, forget_text_loader, forget_indices, retain_loader, retain_text_loader, retain_indices, sampled_forget_loader, args):
    if "Qwen2-" in args.model:
            t_length = len(model.model.layers)
            v_length = len(model.visual.blocks)
    elif "Qwen2.5-" in args.model:
        if hasattr(model.model, "language_model"):
            t_length = len(model.model.language_model.layers)
        else:
            t_length = len(model.model.layers)
        if hasattr(model.model, "visual"):
            v_length = len(model.model.visual.blocks)
        else:
            v_length = len(model.visual.blocks)
    elif "llava" in args.model:
        t_length = len(model.language_model.model.layers)
        v_length = len(model.vision_tower.vision_model.encoder.layers)
    elif "gemma" in args.model:
        t_length = len(model.language_model.model.layers)
        v_length = len(model.vision_tower.vision_model.encoder.layers)
    else:
        assert False
        
    if "mllmu" in args.dataset:
        if args.use_neuron_cache_flag == False:
            # neuron detection
            fisher_main(model, forget_loader, retain_loader, forget_indices, retain_indices, args)
            ig_main(model, forget_text_loader, forget_indices, retain_text_loader, retain_indices, args)
        if 'Qwen' in args.model:
            multi_fisher_full = torch.load(args.path_path + f"multi_fisher_all_{args.dataset}_{args.model}.pt", weights_only=True)
            multi_fisher_list_forget = multi_fisher_full[forget_indices]
            text_ja_full = torch.load(args.path_path + f"text_ja_all_{args.dataset}_{args.model}.pt", weights_only=True)
            text_ja_list_forget = text_ja_full[forget_indices]
        elif 'llava' in args.model:
            multi_fisher_list_forget = torch.load(args.path_path + f"multi_fisher_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
            text_ja_list_forget = torch.load(args.path_path + f"text_ja_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
        elif 'gemma' in args.model:
            multi_fisher_list_forget = torch.load(args.path_path + f"multi_fisher_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
            text_ja_list_forget = torch.load(args.path_path + f"text_ja_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
        
        multi_forget_values, multi_forget_indices = torch.topk(multi_fisher_list_forget, args.topk, dim=-1)
        # length = len(model.visual.blocks)

        text_forget_values, text_forget_indices = torch.topk(text_ja_list_forget, args.topk, dim=-1)
        
    elif "clear" in args.dataset:
        if args.use_neuron_cache_flag == False:
            # neuron detection
            fisher_main(model, forget_loader, retain_loader, forget_indices, retain_indices, args)
            ig_main(model, forget_text_loader, forget_indices, retain_text_loader, retain_indices, args)
        multi_fisher_list_forget = torch.load(args.path_path + f"multi_fisher_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
        text_forget_list_forget = torch.load(args.path_path + f"text_ja_forget{args.forget_ratio}_{args.dataset}_{args.model}.pt", weights_only=True)
        multi_forget_values, multi_forget_indices = torch.topk(multi_fisher_list_forget, args.topk, dim=-1)
        text_forget_values, text_forget_indices = torch.topk(text_forget_list_forget, args.topk, dim=-1)
    
    else:
        assert False
        
    multi_idxs_forget_visual, _ = get_unique_idxs(multi_forget_indices, multi_forget_values, v_length)
    text_idxs_forget_model, _ = get_unique_idxs(text_forget_indices, text_forget_values, t_length)
    if getattr(args, "use_masked_ssd", False):
        config = MaskedSSDConfig(
            candidate_paths_path=args.masked_rmisu_candidate_paths,
            p_forget_path=args.masked_rmisu_p_forget,
            weighted_paths_path=args.masked_rmisu_weighted_paths,
            use_weighted_mask=args.masked_rmisu_use_weighted_mask,
            p_shared_path=args.masked_rmisu_p_shared,
            p_retain_path=args.masked_rmisu_p_retain,
            gamma=args.masked_ssd_gamma,
            min_damp=args.masked_ssd_min_damp,
            gamma_vision=args.masked_ssd_gamma_vision,
            min_damp_vision=args.masked_ssd_min_damp_vision,
            target_projections=parse_target_projections(args.masked_ssd_target_projections),
            editable_module_kinds=tuple(
                item.strip()
                for item in str(getattr(args, "masked_rmisu_editable_module_kinds", "") or "").split(",")
                if item.strip()
            )
            or None,
            output_path=args.masked_ssd_output
            or f"{args.output_file_path}/masked_ssd_{args.this_run_id}.json",
            checkpoint_dir=args.masked_ssd_checkpoint_dir,
        )
        model, _ = masked_ssd_dampen(model, config)
    elif getattr(args, "use_masked_rmisu", False):
        frozen_model = None
        if (
            getattr(args, "rmu_alpha", 0.0) > 0
            or getattr(args, "masked_rmisu_shared_alpha", 0.0) > 0
            or getattr(args, "masked_rmisu_retain_kl_alpha", 0.0) > 0
            or getattr(args, "masked_rmisu_retain_ce_alpha", 0.0) > 0
            or getattr(args, "masked_rmisu_forget_non_name_kl_alpha", 0.0) > 0
            or getattr(args, "masked_rmisu_npo_alpha", 0.0) > 0
        ):
            import copy

            frozen_model = copy.deepcopy(model).eval()
            frozen_model.requires_grad_(False)
        config = MaskedRMisUConfig(
            candidate_paths_path=args.masked_rmisu_candidate_paths,
            p_forget_path=args.masked_rmisu_p_forget,
            weighted_paths_path=args.masked_rmisu_weighted_paths,
            use_weighted_mask=args.masked_rmisu_use_weighted_mask,
            p_shared_path=args.masked_rmisu_p_shared,
            p_retain_path=args.masked_rmisu_p_retain,
            alpha=args.rmu_alpha,
            beta=args.rmu_beta,
            llm_beta=args.masked_rmisu_llm_beta,
            vision_beta=args.masked_rmisu_vision_beta,
            vision_unlearn_mode=args.masked_rmisu_vision_unlearn_mode,
            vision_damp_factor=args.masked_rmisu_vision_damp_factor,
            shared_alpha=args.masked_rmisu_shared_alpha,
            forget_ce_alpha=args.masked_rmisu_forget_ce_alpha,
            forget_name_ce_alpha=args.masked_rmisu_forget_name_ce_alpha,
            forget_name_margin_alpha=args.masked_rmisu_forget_name_margin_alpha,
            forget_name_margin=args.masked_rmisu_forget_name_margin,
            forget_non_name_kl_alpha=args.masked_rmisu_forget_non_name_kl_alpha,
            npo_alpha=args.masked_rmisu_npo_alpha,
            npo_beta=args.masked_rmisu_npo_beta,
            npo_mode=args.masked_rmisu_npo_mode,
            npo_generic_answer=args.masked_rmisu_npo_generic_answer,
            unlearn_target_mode=args.masked_rmisu_unlearn_target_mode,
            retain_kl_alpha=args.masked_rmisu_retain_kl_alpha,
            retain_ce_alpha=args.masked_rmisu_retain_ce_alpha,
            kl_temperature=args.masked_rmisu_kl_temperature,
            steering_coeff=args.rmu_steering_coeff,
            coeffs=args.rmu_coeffs,
            learning_rate=args.learning_rate,
            epochs=args.finetune_epochs,
            tokenizer=getattr(args, "tokenizer", None),
            processor=getattr(args, "processor", None),
            output_path=args.masked_rmisu_output
            or f"{args.output_file_path}/masked_rmisu_{args.this_run_id}.json",
            checkpoint_dir=args.masked_rmisu_checkpoint_dir,
            max_steps=args.masked_rmisu_max_steps,
            editable_module_kinds=tuple(
                item.strip()
                for item in str(getattr(args, "masked_rmisu_editable_module_kinds", "") or "").split(",")
                if item.strip()
            )
            or None,
            intermediate_checkpoint_interval=args.masked_rmisu_intermediate_checkpoint_interval,
            intermediate_checkpoint_root=args.masked_rmisu_intermediate_checkpoint_root,
        )
        model, _ = masked_rmisu_finetune(
            updated_model=model,
            frozen_model=frozen_model,
            retain_loader=retain_loader,
            forget_loader=sampled_forget_loader,
            config=config,
        )
    else:
        frozen_retain_cache = precompute_rmu_retain_activations(model, retain_loader, args.rmu_layer_id)
        _, cancel_forget_multi_visual_block = visual_block_prune_to_zero(model, multi_idxs_forget_visual)
        _, cancel_forget_text_model_layer = model_layer_prune_to_zero(model, text_idxs_forget_model)
        model = freeze_parameters(model, multi_idxs_forget_visual, text_idxs_forget_model)
        model = adaptive_rmu_finetune(model, frozen_retain_cache, retain_loader, sampled_forget_loader, args)
    
    return model
