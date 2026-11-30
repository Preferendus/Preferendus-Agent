"""Compact receipts derived from committed backend preference state."""

import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from .runner import NodeOutput, WorkflowState, run_step_with_retries

logger: logging.Logger = logging.getLogger(__name__)


async def execute_context_builder(
    state: WorkflowState,
    run: Callable[[WorkflowState], AsyncIterator[NodeOutput]],
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Apply a context-builder result before reporting the committed differences."""
    before: dict[str, Any] | None = state.preference_snapshot()
    original_arguments: dict[str, Any] | None = state.runner_context.arguments
    warnings: list[str] = []
    failed = False
    try:
        state.runner_context.arguments = arguments
        outputs: list[NodeOutput] = await run_step_with_retries(
            run, state,
            label=getattr(getattr(run, "__self__", None), "name", "context_builder"),
        )
        for output in outputs:
            warnings.extend(output.warnings)
            if output.event and output.event.get("type") == "error":
                failed = True
                warnings.append(output.event.get("message", "Context update failed."))
    except Exception:
        logger.exception("Context builder failed; no proposed updates were applied.")
        failed = True
        warnings.append("Context update failed; proposed changes were not saved.")
    finally:
        state.runner_context.arguments = original_arguments
    if not failed and before == state.preference_snapshot():
        if arguments.get("requested_updates"):
            warnings.append(
                "Requested updates produced no preference-state changes; "
                "they may already be saved or were not extracted."
            )
    return build_update_receipt(state, before, warnings=warnings, failed=failed)


def build_update_receipt(
    state: WorkflowState,
    before: dict[str, Any] | None,
    *,
    warnings: list[str] | None = None,
    failed: bool = False,
) -> dict[str, Any]:
    """Report actual state differences without including names or saved values."""
    after: dict[str, Any] | None = state.preference_snapshot()
    previous: dict[str, Any] = before or {}
    current: dict[str, Any] = after or {}
    changed_records: list[dict[str, Any]] = []
    receipt_warnings: list[str] = list(warnings or [])
    old_curves: dict[tuple[Any, int], Any] = {
        (curve.get("id"), index if curve.get("id") is None else 0): curve
        for index, curve in enumerate(previous.get("objectives", []))
    }
    new_curves: dict[tuple[Any, int], Any] = {
        (curve.get("id"), index if curve.get("id") is None else 0): curve
        for index, curve in enumerate(current.get("objectives", []))
    }
    for identity in dict.fromkeys([*old_curves, *new_curves]):
        record_id = identity[0]
        old_curve = old_curves.get(identity, {})
        new_curve = new_curves.get(identity, {})
        fields = sorted(
            key for key in old_curve.keys() | new_curve.keys()
            if old_curve.get(key) != new_curve.get(key)
        )
        if fields:
            changed_records.append({"id": record_id, "changed_fields": fields})
            if record_id is None:
                receipt_warnings.append("A changed objective has no stored ID.")
    fields: list[str] = sorted(
        key for key in previous.keys() | current.keys()
        if key != "objectives" and previous.get(key) != current.get(key)
    )
    if fields:
        changed_records.append(
            {"id": current.get("id", previous.get("id")), "changed_fields": fields}
        )
    return {
        "status": "failed" if failed else "saved" if before != after else "unchanged",
        "state_revision": state.state_revision,
        "changed_records": changed_records,
        "warnings": receipt_warnings,
    }
