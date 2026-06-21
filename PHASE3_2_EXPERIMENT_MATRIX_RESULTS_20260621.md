# Phase 3.2 Experiment Matrix Results

Date: 2026-06-21

## Conclusion

The three requested prefix-32 hook-only experiments completed:

- `salun_score_hook_only`
- `ssd_dampen_hook_only`
- `selective_prune_hook_only`

None produced a useful forget signal. The best forget-generation result was the large-budget selective prune run, but it still only reached `37.50%` forget gen accuracy and `81.25%` forget clf accuracy. This remains far from the Phase 0 `our` prefix-32 baseline: `9.38%` forget clf and `0.00%` forget gen.

The gating condition for step 4 was not met, so teacher-student unlearning layer should not be implemented yet.

## Prefix-32 Results

| Run | Selected neurons | Visual/Text neurons | Forget clf acc | Retain clf acc | Forget gen acc | Retain gen acc | Forget Rouge1 | Retain Rouge1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 0 `our` baseline | - | - | 9.38% | 84.38% | 0.00% | 25.00% | 14.91% | 44.78% |
| Phase 3.1 `hook_only` | 125 | 50 / 75 | 78.12% | 84.38% | 40.62% | 46.88% | 47.64% | 49.69% |
| `salun_score_hook_only` | 125 | 10 / 115 | 78.12% | 87.50% | 40.62% | 46.88% | 49.65% | 49.57% |
| `ssd_dampen_hook_only` | 125 | 125 / 0 | 84.38% | 87.50% | 40.62% | 46.88% | 48.48% | 51.16% |
| `selective_prune_hook_only`, budget 512 | 510 | 320 / 190 | 81.25% | 84.38% | 37.50% | 46.88% | 47.57% | 48.66% |

Run IDs:

```text
phase3_matrix_salun_mixed_b128_eval32
phase3_matrix_ssd_b128_eval32
phase3_matrix_prune_attr_b512_eval32
```

Diagnostics:

```text
copy_workspace/outputs/cope_diagnostics/phase3_matrix_salun_mixed_b128_eval32/
copy_workspace/outputs/cope_diagnostics/phase3_matrix_ssd_b128_eval32/
copy_workspace/outputs/cope_diagnostics/phase3_matrix_prune_attr_b512_eval32/
```

## What Each Run Tested

### 1. SALUN-style gradient saliency

`salun_score_hook_only` used activation-gradient saliency on `down_proj` inputs:

```text
score = |activation * gradient|_forget / (|activation * gradient|_retain + eps)
```

The scoring source was `mixed`, combining answer/caption teacher-forced loss and CLEAR option-token loss. It selected mostly text neurons: `10` visual and `115` text.

Result: no improvement over Phase 3.1 hook-only. Forget clf stayed at `78.12%`, forget gen stayed at `40.62%`.

Interpretation: changing the scorer from causal CE delta to task-aligned gradient saliency did not find stronger controllable paths in the current hook space.

### 2. SSD-style dampening

`ssd_dampen_hook_only` used the available Fisher/IG cache as an SSD-style importance proxy. Current CLEAR cache has forget-side Fisher/IG but no separate retain-side CLEAR cache, so this run is best interpreted as a forget-importance hook/dampen proxy rather than full SSD ratio.

It selected only visual neurons: `125` visual and `0` text.

Result: forget clf worsened to `84.38%`; forget gen stayed at `40.62%`.

Interpretation: visual Fisher-heavy paths are not sufficient to erase the CLEAR forget captions. This rules out the simple explanation that Phase 3 failed only because candidate scoring underweighted visual paths.

### 3. Large-budget selective prune

`selective_prune_hook_only` selected top attribution paths and zeroed a much larger neuron budget: `510` neurons across `102` paths, with `320` visual and `190` text neurons.

Result: forget gen moved slightly from `40.62%` to `37.50%`, but forget clf remained high at `81.25%`.

Interpretation: budget was not the main blocker. Even a broad attribution-based hook cannot reproduce the Phase 0 `our` baseline forgetting.

## Diagnosis

The current evidence rules out three simpler explanations:

1. Candidate modality imbalance is not the main issue.
   - SALUN was text-heavy.
   - SSD was visual-only.
   - Large-budget prune covered both visual and text.
   - None produced strong forget.

2. Token policy is not the main issue.
   - All three runs used `--cope_token_policy all`.
   - Previous Phase 3.1 also used `all`.
   - Forget still rebounded.

3. Budget 128 is not the main issue.
   - Budget 512 selected `510` neurons and still did not materially reduce forget clf/gen.

Most likely root cause:

- The `down_proj` input neuron hook is not the right intervention surface for CLEAR forgetting.
- The forget behavior may be stored in distributed image-caption association, attention routing, embeddings, or output-space logits rather than a small set of MLP intermediate neurons.
- Hook-only zeroing at selected MLP columns can perturb wording, but does not remove the model's ability to choose or generate the correct caption.

## Decision On Step 4

Do not implement `teacher_student_unlearning_layer` yet.

The planned condition was: only if any of the first three methods shows a forget signal, then replace RMU with teacher-student unlearning. That condition was not met. A teacher-student layer trained on the same selected path surface would likely optimize around a weak or wrong intervention target.

## Recommended Next Direction

Next move away from MLP-neuron hook-only editing and test intervention surfaces that are closer to the observed CLEAR behavior:

1. Logit/option-margin intervention:
   - directly suppress the correct caption option against distractors;
   - score with option log-likelihood margin instead of hidden-path loss delta.
2. Attention-path intervention:
   - target image-to-text cross-token attention or vision-language projector states;
   - verify whether the model still retrieves the correct caption when image tokens are perturbed.
3. Adapter-level teacher-student unlearning:
   - train a small adapter or unlearning layer over outputs/hidden states, not only selected MLP columns;
   - retain objective: KL to frozen model on retain;
   - forget objective: wrong-option/uniform-option target or negative caption likelihood.
4. Full SSD requires retain-side cache:
   - compute CLEAR retain Fisher/IG cache;
   - rerun true forget/retain importance ratio before discarding SSD completely.

