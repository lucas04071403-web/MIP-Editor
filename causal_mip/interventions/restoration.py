from __future__ import annotations

from causal_mip.interventions.activation_cache import (
    CachedPathActivations,
    PreparedSampleBatch,
    resolve_token_positions,
)
from causal_mip.interventions.patching import NodeIntervention, run_patched_forward


def build_restoration_interventions(
    cached_path: CachedPathActivations,
    prepared_batch: PreparedSampleBatch | None = None,
) -> list[NodeIntervention]:
    return [
        NodeIntervention(
            module=node.module,
            token_positions=(
                resolve_token_positions(prepared_batch, node.token_selector)
                if prepared_batch is not None and node.module_kind not in {"vision", "projector"}
                else list(node.token_positions)
            ),
            neuron=node.neuron,
            mode="restore",
            values=node.values,
        )
        for node in cached_path.nodes
    ]


def build_group_restoration_interventions(
    cached_paths: list[CachedPathActivations],
    prepared_batch: PreparedSampleBatch | None = None,
    dedupe: bool = True,
) -> list[NodeIntervention]:
    interventions: list[NodeIntervention] = []
    seen: set[tuple[str, tuple[int, ...], int]] = set()
    for cached_path in cached_paths:
        for intervention in build_restoration_interventions(cached_path, prepared_batch=prepared_batch):
            key = (
                intervention.module,
                tuple(intervention.token_positions),
                int(intervention.neuron),
            )
            if dedupe and key in seen:
                continue
            seen.add(key)
            interventions.append(intervention)
    return interventions


def restore_path_activations(
    model,
    prepared_batch: PreparedSampleBatch,
    cached_path: CachedPathActivations,
    no_grad: bool = True,
):
    interventions = build_restoration_interventions(cached_path, prepared_batch=prepared_batch)
    return run_patched_forward(
        model=model,
        model_inputs=prepared_batch.model_inputs,
        interventions=interventions,
        trace_layers=[intervention.module for intervention in interventions],
        no_grad=no_grad,
    )


def restore_group_activations(
    model,
    prepared_batch: PreparedSampleBatch,
    cached_paths: list[CachedPathActivations],
    no_grad: bool = True,
    dedupe: bool = True,
):
    interventions = build_group_restoration_interventions(
        cached_paths,
        prepared_batch=prepared_batch,
        dedupe=dedupe,
    )
    return run_patched_forward(
        model=model,
        model_inputs=prepared_batch.model_inputs,
        interventions=interventions,
        trace_layers=[intervention.module for intervention in interventions],
        no_grad=no_grad,
    )
