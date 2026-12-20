"""Explicit import compatibility for offline migration of trusted archives.

Use in a dedicated single-threaded process. The temporary module names are
process-wide. Ordinary model creation and checkpoint restore do not need them.
"""

import sys
import warnings
from contextlib import ExitStack, contextmanager
from importlib.machinery import NamespaceLoader
from types import ModuleType


@contextmanager
def legacy_imports():
    """Expose former locators temporarily, refusing to overwrite any existing binding."""
    warnings.warn("Use functional FireStructPy imports", DeprecationWarning, stacklevel=2)
    from .core import errors, numbers
    from .domain import structural_domain
    from .elements import fiber_member2d
    from .materials import concrete_batch, contracts, history_substep, steel_batch
    from .sections import fiber2d
    from .solve import (
        fiber_checkpoint2d,
        fiber_displacement_control2d,
        fiber_nonlinear2d,
        fiber_path2d,
        sparse_equilibrium,
    )

    moves = {
        "materials.k0_steel": steel_batch,
        "materials.k0_concrete": concrete_batch,
        "materials.k0_substep": history_substep,
        "sections.k0_fiber": fiber2d,
        "elements.k0_linear_fiber": fiber_member2d,
        "domain.k0_domain": structural_domain,
        "solve.k0_nonlinear": fiber_nonlinear2d,
        "solve.k0_sparse": sparse_equilibrium,
        "solve.k0_checkpoint": fiber_checkpoint2d,
        "solve.k0_displacement_control": fiber_displacement_control2d,
        "solve.k0_stepper": fiber_path2d,
        "k0.core.errors": errors,
        "k0.core.numbers": numbers,
        "k0.materials.base": contracts,
    }
    with ExitStack() as stack:
        for old in ("k0", "k0.core", "k0.materials", *moves):
            name = f"firestructpy.{old}"
            package, _, attr = name.rpartition(".")
            parent = sys.modules[package]
            # An old checkout can leave a namespace directory containing only bytecode.
            existing = sys.modules.get(name)
            if (
                old not in moves
                and isinstance(getattr(existing, "__loader__", None), NamespaceLoader)
                and vars(parent).get(attr) is existing
            ):
                continue
            if name in sys.modules or attr in vars(parent):
                raise ImportError(f"legacy name already bound: {name}")
            if old in moves:
                module = moves[old]
            else:
                module = ModuleType(name)
                module.__path__ = []
                module.__package__ = name
            sys.modules[name] = module
            stack.callback(sys.modules.pop, name, None)
            setattr(parent, attr, module)
            stack.callback(vars(parent).pop, attr, None)
        yield
