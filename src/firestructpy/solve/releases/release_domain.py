"""Classification of failed element evaluations for the scalar released-rotation solver.

Only a new trial point outside the physical admissible domain is recoverable. The decision uses
the structured fields of the exact k0 InputError type, an independent parent check and an
independent committed-history check; the message text is never used.
Origin: FD81 R4-E C01-R02 (contract R04b section 2.1); renamed in D1-3 cleanup.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from __future__ import annotations

import math

from firestructpy.core.errors import InputError

RECOVERABLE = "POINT_DOMAIN_REJECTED"
FATAL = "FATAL"
_OPERATIONS = ("steel_history", "steel_envelope")
_LIMIT = 0.15


def committed_history_admissible(strain_plastic, strain_plastic_accumulated, limit=_LIMIT):
    """Independent check of the committed fibre history: finite and |eps_p| <= eps_acc <= limit.

    Evaluated on the parent's state arrays directly; no material function is called."""
    plastic = [float(v) for v in strain_plastic]
    accumulated = [float(v) for v in strain_plastic_accumulated]
    if len(plastic) != len(accumulated):
        return False
    for p, a in zip(plastic, accumulated, strict=True):
        if not (math.isfinite(p) and math.isfinite(a)):
            return False
        if not abs(p) <= a <= limit:
            return False
    return True


def classify_exception(exc, *, parent_ok, committed_history_ok):
    """(RECOVERABLE, code) or (FATAL, reason) for one failed element evaluation."""
    if parent_ok is not True:
        return FATAL, "PARENT_STATE"
    if type(exc) is not InputError:
        return FATAL, f"TYPE:{type(exc).__name__}"
    if exc.code != "STEEL_DOMAIN":
        return FATAL, f"CODE:{exc.code}"
    if exc.operation not in _OPERATIONS:
        return FATAL, f"OPERATION:{exc.operation}"
    if exc.field != "strain_total":
        return FATAL, f"FIELD:{exc.field}"
    if committed_history_ok is not True:
        return FATAL, "COMMITTED_HISTORY_INVALID"
    return RECOVERABLE, f"STEEL_DOMAIN:{exc.operation}:strain_total"
