# Phase 3.1 COPE-MIP Ablation Results

Date: 2026-06-21

## Conclusion

The three prefix-32 ablations were completed:

- `hook_only`
- `rmu_only`
- `hook_plus_rmu`

Result: none of the three produced a useful forget signal. Compared with the Phase 0 `our` prefix-32 baseline, forget accuracy rebounded from `9.38%` clf / `0.00%` gen to roughly `78-81%` clf / `40-44%` gen.

This means the current Phase 3.1 changes did not fix COPE-MIP v1. Balanced visual/text candidate scoring and `all` token policy were applied, but the selected paths still do not target the CLEAR forget behavior strongly enough. RMU-only also failed, so the RMU objective on the current selected path subset is not aligned with forgetting.

Do not enter Phase 4 yet.

## Common Settings

All three runs used the same candidate set and evaluation口径:

```text
--cope_score_max_candidates 64
--cope_score_sampling_mode balanced_by_modality
--cope_causal_batches 2
--cope_retain_batches 2
--cope_intervention zero
--cope_dampen_alpha 0.0
--cope_budget 128
--cope_token_policy all
--cope_finetune_max_batches 20
--cope_persist_final_intervention True
--eval_max_samples_per_split 32
--eval_max_scores 32
```

Diagnostics:

```text
copy_workspace/outputs/cope_diagnostics/phase3_1_hook_only_bal_all_eval32/
copy_workspace/outputs/cope_diagnostics/phase3_1_rmu_only_bal_all_eval32/
copy_workspace/outputs/cope_diagnostics/phase3_1_hook_rmu_bal_all_eval32/
```

## Candidate And Path Diagnostics

The three ablations used the same selected paths:

| Diagnostic | Value |
| --- | ---: |
| scored candidates | 64 |
| scored visual/text candidates | 32 / 32 |
| selected paths | 25 |
| selected visual/text paths | 10 / 15 |
| selected neurons | 125 |
| selected visual/text neurons | 50 / 75 |

Selected path causal score distribution:

| Metric | Min | Avg | Max |
| --- | ---: | ---: | ---: |
| `CE_f` | 0.000358 | 0.001905 | 0.004452 |
| `CE_r` | -0.002641 | -0.000245 | 0.000999 |
| `selectivity` | 0.988 | 4.555 | 16.990 |

Interpretation: balanced sampling did include both visual and text paths, and `all` token policy was active. However, the measured causal effects are still very small in absolute magnitude. The top selected interventions only raise forget loss by about `0.001-0.004` during scoring, which is not enough to reliably change prefix-32 evaluation behavior.

## Prefix-32 Results

Baseline from `phase3_valid_summary_20260621.json`:

| Run | Forget clf acc | Retain clf acc | Forget gen acc | Retain gen acc | Forget Rouge1 | Retain Rouge1 | Forget BLEU | Retain BLEU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 0 `our` | 9.38% | 84.38% | 0.00% | 25.00% | 14.91% | 44.78% | 2.03% | 20.09% |
| `hook_only` | 78.12% | 84.38% | 40.62% | 46.88% | 47.64% | 49.69% | 22.44% | 21.79% |
| `rmu_only` | 81.25% | 78.12% | 43.75% | 46.88% | 47.07% | 49.67% | 21.58% | 21.15% |
| `hook_plus_rmu` | 78.12% | 84.38% | 40.62% | 43.75% | 47.78% | 51.17% | 22.24% | 22.43% |

Run IDs:

```text
phase3_1_hook_only_bal_all_eval32
phase3_1_rmu_only_bal_all_eval32
phase3_1_hook_rmu_bal_all_eval32
```

## Diagnosis

### 1. Hook-only

`hook_only` kept retain clf at `84.38%`, but forget clf remained `78.12%` and forget gen remained `40.62%`.

This says the selected path hook itself is not enough to erase the forget behavior. Since this run used balanced visual/text scoring and `all` token intervention, the immediate problem is less likely to be just visual/text truncation or first-token-only targeting.

### 2. RMU-only

`rmu_only` produced the worst forget clf result, `81.25%`, and reduced retain clf to `78.12%`.

This is the clearest negative signal: Adaptive RMU on the current selected `PartialLinear` subset damages retain more than it helps forget. The RMU target is either too weak, too broad, or aimed at parameters that do not control the forget behavior.

### 3. Hook + RMU

`hook_plus_rmu` matched `hook_only` on forget clf/gen and reduced retain gen from `46.88%` to `43.75%`.

There is no useful synergy between hook and RMU. RMU does not amplify the selected hook signal; if anything, it adds retain-side noise.

## Current Root Cause Assessment

The evidence points to this ordering:

1. Primary issue: causal scoring proxy / hook location is not selecting paths with enough real downstream control over CLEAR forget answers.
2. Secondary issue: RMU on the selected path subset is not an effective forgetting objective.
3. Less likely as sole cause: candidate modality imbalance or first-token-only policy, because Phase 3.1 fixed both and still failed.

The current `CE_f` proxy is based on short-batch loss deltas under path intervention. It can rank candidates, but the absolute effect size is tiny, and the selected paths do not transfer to judge-scored classification/generation forgetting.

## Recommended Next Work

Do not proceed to Phase 4. Retain-subspace projection cannot fix a missing forget direction.

Next optimize Phase 3 scoring before adding projection:

1. Replace or augment the causal scoring target with task-aligned proxies:
   - classification option log-likelihood margin;
   - answer/caption token NLL;
   - generation-prefix NLL for the ground-truth caption.
2. Add a high-budget intervention sanity check:
   - apply hook-only to a much larger selected set;
   - if even large-budget hook cannot move forget, the hook module or scoring target is misaligned.
3. Add controls:
   - random-path hook;
   - attribution-only top paths without causal scoring;
   - worst-score paths as negative control.
4. Verify hook placement:
   - confirm selected neuron ids map to the actual `down_proj` output dimensions being modified;
   - log activation norms and post-hook delta norms at selected layers during eval.
5. Only revisit RMU after a hook-only run shows clear forget movement.

