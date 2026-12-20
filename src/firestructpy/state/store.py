"""Atomic committed/trial state handling for immutable ElementGroup results."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from threading import RLock
from types import MappingProxyType
from uuid import uuid4
from weakref import WeakSet

import numpy as np

from ..assembly.element_group import ElementGroup


def _label(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _immutable_group_state(
    values: object,
    *,
    field_name: str,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2:
        raise ValueError(f"{field_name} must be a two-dimensional group-state array")
    if (
        not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
        or np.issubdtype(raw.dtype, np.bool_)
    ):
        raise ValueError(f"{field_name} must contain real numeric values")
    result = np.asarray(raw, dtype=np.float64)
    if expected_shape is not None and result.shape != expected_shape:
        raise ValueError(f"{field_name} shape {result.shape!r} does not match {expected_shape!r}")
    if not np.isfinite(result).all():
        raise ValueError(f"{field_name} must contain only finite values")
    owned = np.array(result, dtype=np.float64, copy=True, order="C")
    return np.frombuffer(owned.tobytes(), dtype=np.float64).reshape(owned.shape)


@dataclass(frozen=True, eq=False)
class CommittedState:
    """One immutable, versioned snapshot of all required element-group states."""

    generation: int
    group_states: Mapping[str, np.ndarray]
    state_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        if (
            isinstance(self.generation, (bool, np.bool_))
            or not isinstance(self.generation, (int, np.integer))
            or self.generation < 0
        ):
            raise ValueError("generation must be a non-negative integer")
        state_id = _label(self.state_id, "state_id")
        if not isinstance(self.group_states, Mapping) or not self.group_states:
            raise ValueError("group_states must be a non-empty mapping")
        frozen: dict[str, np.ndarray] = {}
        for raw_group_id, values in self.group_states.items():
            group_id = _label(raw_group_id, "group_id")
            if group_id in frozen:
                raise ValueError(f"duplicate group state: {group_id!r}")
            frozen[group_id] = _immutable_group_state(
                values, field_name=f"group_states[{group_id!r}]"
            )
        object.__setattr__(self, "generation", int(self.generation))
        object.__setattr__(self, "state_id", state_id)
        object.__setattr__(self, "group_states", MappingProxyType(dict(sorted(frozen.items()))))


@dataclass(frozen=True, eq=False)
class EvaluationContext:
    """Immutable identity for one trial against one exact committed parent."""

    parent: CommittedState
    required_group_ids: tuple[str, ...]
    evaluation_token: str
    store_id: str
    context_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        if type(self.parent) is not CommittedState:
            raise ValueError("parent must be a CommittedState")
        group_ids = tuple(_label(value, "required group_id") for value in self.required_group_ids)
        if not group_ids or len(set(group_ids)) != len(group_ids):
            raise ValueError("required_group_ids must be non-empty and unique")
        if tuple(sorted(group_ids)) != group_ids:
            raise ValueError("required_group_ids must use deterministic sorted order")
        if set(group_ids) != set(self.parent.group_states):
            raise ValueError("required_group_ids must match the parent state group set")
        object.__setattr__(self, "required_group_ids", group_ids)
        object.__setattr__(
            self, "evaluation_token", _label(self.evaluation_token, "evaluation_token")
        )
        object.__setattr__(self, "store_id", _label(self.store_id, "store_id"))
        object.__setattr__(self, "context_id", _label(self.context_id, "context_id"))

    @property
    def parent_generation(self) -> int:
        return self.parent.generation

    @property
    def parent_state_id(self) -> str:
        return self.parent.state_id


@dataclass(frozen=True, eq=False)
class GroupTrialResult:
    """Immutable local state result bound to one exact EvaluationContext."""

    context: EvaluationContext
    group_id: str
    values: np.ndarray
    succeeded: bool = True
    converged: bool = True

    def __post_init__(self) -> None:
        if type(self.context) is not EvaluationContext:
            raise ValueError("context must be an EvaluationContext")
        group_id = _label(self.group_id, "group_id")
        if group_id not in self.context.required_group_ids:
            raise ValueError(f"unexpected element group: {group_id!r}")
        expected_shape = self.context.parent.group_states[group_id].shape
        values = _immutable_group_state(
            self.values,
            field_name=f"trial result for {group_id!r}",
            expected_shape=expected_shape,
        )
        if type(self.succeeded) is not bool or type(self.converged) is not bool:
            raise ValueError("succeeded and converged must be bool values")
        object.__setattr__(self, "group_id", group_id)
        object.__setattr__(self, "values", values)

    @property
    def evaluation_token(self) -> str:
        return self.context.evaluation_token

    @property
    def parent_generation(self) -> int:
        return self.context.parent_generation

    @property
    def parent_state_id(self) -> str:
        return self.context.parent_state_id


class StateStoreError(RuntimeError):
    """Base exception for rejected transactional state operations."""


class EvaluationContextError(StateStoreError):
    """The context or result does not belong to the active store/evaluation."""


class IncompleteEvaluationError(StateStoreError):
    """One or more required ElementGroup results are missing."""


class DuplicateGroupResultError(StateStoreError):
    """An ElementGroup supplied more than one result for an evaluation."""


class EvaluationRejectedError(StateStoreError):
    """A group result failed or did not converge."""


class StaleEvaluationError(StateStoreError):
    """The committed parent advanced after this evaluation began."""


class DuplicateCommitError(StateStoreError):
    """An evaluation context has already been committed."""


class StateStore:
    """Publish a complete set of group-local trial states in one atomic transition.

    Results are prepared outside the store and passed together to commit.
    The store never mutates a committed snapshot; it replaces one immutable
    CommittedState reference only after every result has passed validation.
    """

    def __init__(
        self,
        groups: Iterable[ElementGroup],
        initial_group_states: Mapping[str, object],
    ) -> None:
        group_rows = tuple(groups)
        if not group_rows or any(type(group) is not ElementGroup for group in group_rows):
            raise ValueError("groups must contain at least one ElementGroup")
        group_map: dict[str, ElementGroup] = {}
        for group in group_rows:
            if group.group_id in group_map:
                raise ValueError(f"duplicate ElementGroup: {group.group_id!r}")
            group_map[group.group_id] = group
        group_ids = tuple(sorted(group_map))
        if not isinstance(initial_group_states, Mapping):
            raise ValueError("initial_group_states must map group_id to local state arrays")
        if set(initial_group_states) != set(group_ids):
            raise ValueError("initial_group_states must provide exactly one state per group")

        frozen_states: dict[str, np.ndarray] = {}
        for group_id in group_ids:
            group = group_map[group_id]
            expected_shape = (group.n_elements, group.local_dof_count)
            frozen_states[group_id] = _immutable_group_state(
                initial_group_states[group_id],
                field_name=f"initial_group_states[{group_id!r}]",
                expected_shape=expected_shape,
            )

        self._groups = MappingProxyType(dict(sorted(group_map.items())))
        self._group_ids = group_ids
        self._store_id = uuid4().hex
        self._committed = CommittedState(generation=0, group_states=frozen_states)
        # Strong references exist only while an evaluation is active. Exact object
        # identity prevents a caller from forging a context with copied public IDs.
        self._active_contexts: dict[str, EvaluationContext] = {}
        # Weak references preserve duplicate-commit diagnostics without retaining
        # completed evaluation records for the lifetime of a long-running store.
        self._committed_contexts: WeakSet[EvaluationContext] = WeakSet()
        self._lock = RLock()

    @property
    def group_ids(self) -> tuple[str, ...]:
        return self._group_ids

    @property
    def committed(self) -> CommittedState:
        with self._lock:
            return self._committed

    def begin_evaluation(self) -> EvaluationContext:
        """Capture the exact current parent and issue a fresh trial token."""
        with self._lock:
            context = EvaluationContext(
                parent=self._committed,
                required_group_ids=self._group_ids,
                evaluation_token=uuid4().hex,
                store_id=self._store_id,
            )
            self._active_contexts[context.context_id] = context
            return context

    def _check_context(self, context: EvaluationContext) -> None:
        if type(context) is not EvaluationContext:
            raise EvaluationContextError("evaluation context must be an EvaluationContext")
        if self._active_contexts.get(context.context_id) is not context:
            raise EvaluationContextError(
                "evaluation context was not issued by this StateStore or is no longer active"
            )
        if context.store_id != self._store_id:
            raise EvaluationContextError("evaluation context does not belong to this StateStore")
        if context.required_group_ids != self._group_ids:
            raise EvaluationContextError("evaluation context group set does not match this store")

    def _retire_context(self, context: EvaluationContext) -> None:
        """Release the store's strong reference when an attempt becomes terminal."""
        if self._active_contexts.get(context.context_id) is context:
            del self._active_contexts[context.context_id]

    def make_result(
        self,
        context: EvaluationContext,
        group_id: str,
        values: object,
        *,
        succeeded: bool = True,
        converged: bool = True,
    ) -> GroupTrialResult:
        """Create an immutable group result without changing committed or trial state."""
        with self._lock:
            self._check_context(context)
            try:
                group_id = _label(group_id, "group_id")
                group = self._groups[group_id]
                expected_shape = (group.n_elements, group.local_dof_count)
                frozen_values = _immutable_group_state(
                    values,
                    field_name=f"trial result for {group_id!r}",
                    expected_shape=expected_shape,
                )
                return GroupTrialResult(
                    context=context,
                    group_id=group_id,
                    values=frozen_values,
                    succeeded=succeeded,
                    converged=converged,
                )
            except KeyError as exc:
                self._retire_context(context)
                raise EvaluationContextError(f"unknown ElementGroup: {group_id!r}") from exc
            except Exception:
                self._retire_context(context)
                raise

    def abort(self, context: EvaluationContext) -> None:
        """Close an uncommitted trial; its results remain detached from the parent."""
        with self._lock:
            if type(context) is EvaluationContext and context in self._committed_contexts:
                raise DuplicateCommitError("a committed evaluation cannot be aborted")
            self._check_context(context)
            self._retire_context(context)

    def commit(
        self,
        context: EvaluationContext,
        results: Iterable[GroupTrialResult],
    ) -> CommittedState:
        """Atomically publish all required group results, or leave the parent untouched.

        A rejected attempt is closed. A retry must begin a new EvaluationContext and
        therefore receives a new evaluation token.
        """
        with self._lock:
            if type(context) is EvaluationContext and context in self._committed_contexts:
                raise DuplicateCommitError("evaluation context has already been committed")
            self._check_context(context)

            try:
                if context.parent is not self._committed:
                    raise StaleEvaluationError(
                        "committed parent changed after this evaluation began"
                    )

                # Iterating a public Iterable can execute caller code. Because RLock
                # permits same-thread re-entry, that code may commit another evaluation
                # or abort this one while tuple(results) is running. Revalidate the exact
                # context and its parent after materialization, before any publication.
                result_rows = tuple(results)
                if type(context) is EvaluationContext and context in self._committed_contexts:
                    raise DuplicateCommitError("evaluation context has already been committed")
                self._check_context(context)
                if context.parent is not self._committed:
                    raise StaleEvaluationError(
                        "committed parent changed while results were being materialized"
                    )

                by_group: dict[str, GroupTrialResult] = {}
                for result in result_rows:
                    if type(result) is not GroupTrialResult:
                        raise EvaluationContextError(
                            "results must contain GroupTrialResult records"
                        )
                    if result.context is not context:
                        raise EvaluationContextError(
                            "all results must carry the exact same EvaluationContext "
                            "(parent and evaluation token)"
                        )
                    if result.group_id not in self._groups:
                        raise EvaluationContextError(
                            f"unknown ElementGroup result: {result.group_id!r}"
                        )
                    if result.group_id in by_group:
                        raise DuplicateGroupResultError(
                            f"duplicate result for ElementGroup {result.group_id!r}"
                        )
                    if not result.succeeded or not result.converged:
                        raise EvaluationRejectedError(
                            f"ElementGroup {result.group_id!r} failed or did not converge"
                        )
                    group = self._groups[result.group_id]
                    expected_shape = (group.n_elements, group.local_dof_count)
                    if result.values.shape != expected_shape:
                        raise EvaluationContextError(
                            f"result shape for {result.group_id!r} changed after creation"
                        )
                    if not np.isfinite(result.values).all():
                        raise EvaluationContextError(
                            f"result for {result.group_id!r} is non-finite"
                        )
                    by_group[result.group_id] = result

                missing = tuple(
                    group_id for group_id in self._group_ids if group_id not in by_group
                )
                if missing:
                    raise IncompleteEvaluationError(
                        "missing ElementGroup results: " + ", ".join(missing)
                    )

                candidate = CommittedState(
                    generation=self._committed.generation + 1,
                    group_states={
                        group_id: by_group[group_id].values for group_id in self._group_ids
                    },
                )
            except Exception:
                self._retire_context(context)
                raise

            # The candidate is complete. Retire the active strong reference and
            # retain only a weak identity for duplicate-commit diagnostics.
            self._committed_contexts.add(context)
            self._retire_context(context)
            self._committed = candidate
            return candidate
