"""Solver selection for the Pyomo models.

The default is SCIP through PySCIPOpt (``pip install pyscipopt``), which ships the
SCIP binaries, so no separate install or license is needed. Gurobi stays usable
for those who have a license: pass ``solver='gurobi'`` or ``'gurobi_persistent'``.

``'scip'`` rebuilds the model instance for every solve, like ``'gurobi'``.
``'scip_persistent'`` keeps one instance and updates its mutable params in place,
like ``'gurobi_persistent'``. Pyomo's SCIP interfaces do not return duals.

The models handle three solver modes:

* ``LEGACY_PERSISTENT`` (e.g. ``gurobi_persistent``): changes to mutable params
  must be pushed by hand (``remove_constraint``/``add_constraint``,
  ``set_objective``), and ``solve()`` is called without the model.
* ``AUTO_PERSISTENT`` (e.g. ``scip_persistent``, Pyomo's newer solver interface):
  changes are detected automatically on each ``solve(model)``.
* ``ONESHOT``: the model is written out and solved from scratch every time.
"""
import pyomo.environ  # noqa: F401  (registers the solver plugins)
from pyomo.opt import SolverFactory, TerminationCondition
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver
from pyomo.contrib.solver.common.base import LegacySolverWrapper
from pyomo.contrib.solver.common.util import NoFeasibleSolutionError

DEFAULT_SOLVER = 'scip'

LEGACY_PERSISTENT = 'legacy_persistent'
AUTO_PERSISTENT = 'auto_persistent'
ONESHOT = 'oneshot'

# Short names used in the scripts -> Pyomo solver names.
_ALIASES = {'scip': 'scip_direct'}


def create_solver(name: str | None = None):
    """Return ``(solver, mode)`` for a solver name, where mode is one of
    LEGACY_PERSISTENT, AUTO_PERSISTENT or ONESHOT."""
    name = name or DEFAULT_SOLVER
    solver = SolverFactory(_ALIASES.get(name, name))
    if not solver.available(exception_flag=False):
        hint = " Install it with 'pip install pyscipopt'." if name.startswith('scip') else ''
        raise RuntimeError(f"Solver '{name}' is not available.{hint}")
    if isinstance(solver, PersistentSolver):
        mode = LEGACY_PERSISTENT
    elif getattr(solver, 'is_persistent', lambda: False)():
        mode = AUTO_PERSISTENT
    else:
        mode = ONESHOT
    return solver, mode


def supports_duals(solver) -> bool:
    """Pyomo's newer solver interfaces (the SCIP ones among them) cannot load duals
    into a ``dual`` Suffix; attaching one makes the solve fail."""
    return not isinstance(solver, LegacySolverWrapper)


def solve(solver, mode: str, inst, tee: bool = False):
    """Solve ``inst`` and return ``(results, termination_condition)``.
    ``results`` is None when no feasible solution was found."""
    if mode == LEGACY_PERSISTENT:
        results = solver.solve(tee=tee)
    else:
        try:
            results = solver.solve(inst, tee=tee)
        except NoFeasibleSolutionError:
            return None, TerminationCondition.infeasibleOrUnbounded
    return results, results['Solver'][0]['Termination condition']


def close_solver(solver, mode: str):
    if mode == LEGACY_PERSISTENT and hasattr(solver, 'close'):
        solver.close()
