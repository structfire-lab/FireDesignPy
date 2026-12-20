"""Opt-in M1 orchestration of existing bounded private load subdivision.

Origin: AmbientFiberAnalysis3D.advance_path and M1 stage snapshot contract.
No new mechanical law, solver acceptance, result schema or thermal capability.
"""

from dataclasses import dataclass

from firestructpy.solve.spatial.fiber_corotational3d import PathAttempt3D

from ..ambient.model_document import CompiledModel, StageSnapshot
from ..results.ambient_results import capture_connection_results, capture_member_results


@dataclass(frozen=True, slots=True)
class AcceptedLeaf:
    time_s: float
    generation: int
    scaled_residual: float


@dataclass(frozen=True, slots=True)
class AdaptiveStageSnapshot:
    """One public target; private successful leaves are diagnostics, not frames."""

    target_index: int
    endpoint: StageSnapshot
    attempts: tuple[PathAttempt3D, ...]
    accepted_leaves: tuple[AcceptedLeaf, ...]


def run_adaptive_stages(compiled: CompiledModel, *, max_iterations: int = 30):
    """Yield accepted public targets, preserving private attempts and leaf metadata.

    Existing FiberPathFailure propagates with its original diagnostics. Its failed
    target is never yielded; previous successful targets remain committed. A caller
    must not concurrently advance the analysis while consuming this iterator.
    """
    if type(compiled) is not CompiledModel:
        raise ValueError('compiled ambient model required')
    if type(max_iterations) is not int or not 1 <= max_iterations <= 30:
        raise ValueError('iteration limit must be 1 to 30')
    data = compiled.data
    analysis = data.analysis
    parent = analysis.committed
    if parent.generation != 0:
        raise ValueError('adaptive run requires a fresh compiled model')
    for index, stage in enumerate(compiled.stages, 1):
        if analysis.committed is not parent:
            raise ValueError('committed state changed outside stage sequence')
        path = analysis.advance_path(
            stage.time_s,
            compiled.stage_vector(stage),
            force_scale_N=stage.force_scale_N,
            length_scale_m=stage.length_scale_m,
            max_iterations=max_iterations,
        )
        step = path.leaves[-1]
        parent = path.state
        endpoint = StageSnapshot(
            stage,
            step.iterations[-1].scaled_residual,
            data.physical_results(step),
            capture_member_results(data, step),
            capture_connection_results(data, step),
        )
        yield AdaptiveStageSnapshot(
            index,
            endpoint,
            path.attempts,
            tuple(
                AcceptedLeaf(
                    leaf.state.time_s, leaf.state.generation, leaf.iterations[-1].scaled_residual
                )
                for leaf in path.leaves
            ),
        )
