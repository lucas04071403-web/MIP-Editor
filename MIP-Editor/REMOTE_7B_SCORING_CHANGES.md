# Remote 7B Scoring Changes

## Goal

This change keeps local `Qwen2.5-VL-3B-Instruct` as the model used for training, unlearning, and prediction generation, while replacing the local 7B judge model with the remote supercomputing service:

- Base URL: `http://210.40.56.85:21936/v1`
- Model: `Qwen2.5-VL-7B-Instruct`

The remote 7B model is used only for evaluation scoring, not for local training, unlearning, neuron editing, LoRA, hooks, Fisher, or IG.

## Important Usage

Use this mode for the intended setup:

```bash
python MIP-Editor/main.py \
  --model Qwen2.5-VL-3B-Instruct \
  --eval_backend local \
  --score_backend remote \
  --remote_base_url http://210.40.56.85:21936/v1 \
  --remote_model Qwen2.5-VL-7B-Instruct \
  --eval_flag True \
  --unlearning our \
  --dataset clear \
  --forget_ratio 5
```

Key point:

```bash
--eval_backend local --score_backend remote
```

This means:

- Local 3B generates `pred`.
- Remote 7B judges whether `pred` matches `gt`.
- The local 7B judge model is not loaded.

Do not use `--eval_backend remote` for this experiment goal, because that would make the remote 7B generate predictions instead of the local unlearned 3B model.

## Files Changed

### `remote_openai_client.py`

Added a small OpenAI-compatible HTTP client.

Responsibilities:

- Calls `/chat/completions`.
- Uses `stream: False`.
- Defaults to the supercomputing service URL and `Qwen2.5-VL-7B-Instruct`.
- Supports PIL image to base64 data URL conversion for remote vision calls.

For scoring, the current path sends text-only judge prompts, matching the original experiment design.

### `main.py`

Added runtime arguments:

```bash
--eval_backend {local,remote}
--score_backend {local,remote}
--remote_base_url
--remote_model
--remote_api_key
--remote_timeout
--remote_retries
```

Also adjusted startup logic so pure remote evaluation can avoid loading a local model. For the intended setup, local 3B loading is unchanged because `--eval_backend local` and unlearning still require the local model.

### `train_eval.py`

Updated scoring flow in `score_batch()`.

Old local scoring path:

```text
score_batch()
  -> load_llm(args.score_llm)
  -> score_by_llm_batch()
```

New remote scoring path:

```text
score_batch()
  -> if args.score_backend == "remote"
  -> score_by_remote_llm_batch()
  -> remote Qwen2.5-VL-7B-Instruct
```

Evaluation generation remains local when `--eval_backend local`.

### `score_by_llm.py`

Added `score_by_remote_llm_batch()`.

It reuses the original judge prompt builders:

- `build_conversation_for_clf_task()`
- `build_conversation_for_gen_task()`

So the scoring semantics stay aligned with the original experiment: the judge receives `question`, `options` when available, `gt`, and `pred`, then returns a JSON object with boolean field `answer`.

### `utils.py`

Added remote evaluation helpers for completeness:

- `data_process_clf_mllmu_remote()`
- `data_process_gen_mllmu_remote()`
- `data_process_clf_clear_remote()`
- `data_process_gen_clear_remote()`

These are only used when `--eval_backend remote`. They are not part of the intended local-3B-generation plus remote-7B-scoring setup.

### `ours.py`

Removed an unused invalid import:

```python
from manu import load_manu_scores
```

This import prevented `main.py` from starting because `manu.py` does not define `load_manu_scores`.

## Actual Scoring Call Chain

For the intended command:

```bash
--eval_backend local --score_backend remote
```

The call chain is:

```text
main.py
  -> evaluate_clf() / evaluate_gen()
  -> local data_process_*_batch()
  -> local 3B model.generate()
  -> score_batch()
  -> score_by_remote_llm_batch()
  -> RemoteOpenAIChatClient.chat()
  -> POST http://210.40.56.85:21936/v1/chat/completions
  -> model Qwen2.5-VL-7B-Instruct
```

## Verification

Completed checks:

- Python syntax check passed with `py_compile`.
- Remote health check succeeded:

```bash
curl http://210.40.56.85:21936/health
```

- Remote text completion succeeded.
- Remote judge scoring was tested with one classification sample and one generation sample. Both returned parsed results with:

```python
"correct": True
```

## Interpretation

This matches the original experiment structure:

```text
evaluated model generates answer
another 7B LLM judges answer correctness
```

The only judge-model difference is that the original local judge default was `Qwen2-7B-Instruct`, while the new remote judge is `Qwen2.5-VL-7B-Instruct`. It is used with text-only judge prompts in the scoring path.
