"""A tiny STAND-IN for the parts of the CVXPY API used by this project.

*** NOT CVXPY. *** Its only purpose is a smoke test: to execute the project's real
``build_cvxpy_problem()`` / ``solve_*()`` CVXPY code paths (which otherwise cannot run when CVXPY is not
installed) and catch NameErrors, wrong argument orders, wrong attribute names, etc.  ``is_dcp`` is answered by
the independent rule engine in ``src/convexity_analysis/dcp_rules.py``; ``solve`` uses SciPy/HiGHS.
A pass with this stub is NOT a CVXPY verification.
"""
import numpy as np
from scipy.optimize import linprog
from src.convexity_analysis import dcp_rules as R

__version__ = "STUB-not-cvxpy"


def Variable(n, nonneg=False):
    return R.Var(n, nonneg)

def multiply(c, e):
    return R.Mul(R.Const(c), e)

def sqrt(e):
    return R.Sqrt(e)

def sum(e):                      # noqa: A001  (mirrors cvxpy.sum)
    return R.Sum(e)


class Minimize:
    def __init__(self, expr):
        self.expr = expr


class Problem:
    def __init__(self, objective, constraints=()):
        self.objective, self.constraints = objective, list(constraints)
        self.status, self.value = None, None

    def is_dcp(self):
        return R.problem_is_dcp(self.objective.expr, self.constraints)

    def solve(self, **kw):
        if not self.is_dcp():
            raise RuntimeError("stub: problem is not DCP (real CVXPY raises DCPError)")
        var = self.objective.expr.variables()[0]
        n = var.n
        z = np.zeros(n)
        f0 = self.objective.expr.eval(z)
        c = np.array([self.objective.expr.eval(np.eye(n)[i]) - f0 for i in range(n)])
        rows, rhs = [], []
        for con in self.constraints:
            g = con.violation_fn()
            g0 = np.atleast_1d(g(z))
            cols = np.column_stack([np.atleast_1d(g(np.eye(n)[i])) - g0 for i in range(n)])
            rows.append(cols); rhs.append(-g0)
        res = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs),
                      bounds=[(0, None) if var.nonneg else (None, None)] * n, method="highs")
        var.value = res.x
        self.status = "optimal" if res.status == 0 else "infeasible"
        self.value = float(res.fun + f0)
        return self.value
