"""Independent re-implementation of the DCP curvature rules for the atoms used in this project.

*** This is NOT CVXPY and does NOT replace ``problem.is_dcp()``. ***
CVXPY could not be installed in the environment used to build the deliverables, so this small rule
engine was written from the published DCP rules (Grant, Boyd & Ye, 2006; CVXPY's atom table) to give an
independent, executable justification of the DCP status of the three objectives.  It is *calibrated*
against the only real CVXPY outputs available: the notebook results recorded by the team
(original: is_dcp = True; non-convex: is_dcp = False).  If it reproduced those two results incorrectly,
it would be useless; it is used only for the restored model's prediction and as an explanation.

Atoms: Constant, Variable (affine), Sum, constant*expression (elementwise), Add, sqrt (concave, increasing).
Rules (curvature of the result):
  * Sum / Add: affine+affine=affine; convex(+affine)=convex; concave(+affine)=concave; convex+concave=unknown.
  * c*e with c >= 0: curvature(e); c <= 0: flipped; mixed-sign c: only affine*constant stays affine.
  * sqrt(e): concave and increasing -> concave if e is concave or affine, otherwise unknown.
  * Minimize(e) is DCP iff e is convex (affine counts); a constraint lhs <= rhs needs lhs convex, rhs concave.
"""
from __future__ import annotations
import numpy as np

AFFINE, CONVEX, CONCAVE, UNKNOWN = "affine", "convex", "concave", "unknown"
NONNEG, NONPOS, UNK = "nonneg", "nonpos", "unknown"


def _combine(curvs):
    s = set(curvs)
    if s <= {AFFINE}: return AFFINE
    if s <= {AFFINE, CONVEX}: return CONVEX
    if s <= {AFFINE, CONCAVE}: return CONCAVE
    return UNKNOWN


def _flip(c):
    return {CONVEX: CONCAVE, CONCAVE: CONVEX}.get(c, c)


class Expr:
    def curvature(self): raise NotImplementedError
    def sign(self): return UNK
    def eval(self, x): raise NotImplementedError
    def variables(self): return []
    def is_convex(self): return self.curvature() in (AFFINE, CONVEX)
    def is_concave(self): return self.curvature() in (AFFINE, CONCAVE)
    def is_dcp(self): return self.curvature() != UNKNOWN
    def __add__(self, o): return Add(self, o if isinstance(o, Expr) else Const(o))
    def __radd__(self, o): return Add(Const(o), self)
    def __le__(self, o): return Constraint(self, "<=", o if isinstance(o, Expr) else Const(o))
    def __ge__(self, o): return Constraint(self, ">=", o if isinstance(o, Expr) else Const(o))


class Const(Expr):
    def __init__(self, v): self.v = np.asarray(v, float)
    def curvature(self): return AFFINE
    def sign(self): return NONNEG if (self.v >= 0).all() else (NONPOS if (self.v <= 0).all() else UNK)
    def eval(self, x): return self.v


class Var(Expr):
    def __init__(self, n, nonneg=False): self.n, self.nonneg, self.value = n, nonneg, None
    def curvature(self): return AFFINE
    def sign(self): return NONNEG if self.nonneg else UNK
    def eval(self, x): return np.asarray(x, float)
    def variables(self): return [self]


class Sum(Expr):
    def __init__(self, e): self.e = e
    def curvature(self): return self.e.curvature()
    def sign(self): return NONNEG if self.e.sign() == NONNEG else UNK
    def eval(self, x): return np.sum(self.e.eval(x))
    def variables(self): return self.e.variables()


class Mul(Expr):          # elementwise constant * expression
    def __init__(self, c, e): self.c, self.e = c, e
    def curvature(self):
        s, ce = self.c.sign(), self.e.curvature()
        if s == NONNEG: return ce
        if s == NONPOS: return _flip(ce)
        return AFFINE if ce == AFFINE else UNKNOWN
    def sign(self):
        a, b = self.c.sign(), self.e.sign()
        if a == b == NONNEG: return NONNEG
        return UNK
    def eval(self, x): return self.c.eval(x) * self.e.eval(x)
    def variables(self): return self.e.variables()


class Sqrt(Expr):
    def __init__(self, e): self.e = e
    def curvature(self): return CONCAVE if self.e.curvature() in (AFFINE, CONCAVE) else UNKNOWN
    def sign(self): return NONNEG
    def eval(self, x): return np.sqrt(self.e.eval(x))
    def variables(self): return self.e.variables()


class Add(Expr):
    def __init__(self, a, b): self.a, self.b = a, b
    def curvature(self): return _combine([self.a.curvature(), self.b.curvature()])
    def sign(self): return NONNEG if self.a.sign() == self.b.sign() == NONNEG else UNK
    def eval(self, x): return self.a.eval(x) + self.b.eval(x)
    def variables(self): return self.a.variables() + self.b.variables()


class Constraint:
    def __init__(self, lhs, sense, rhs): self.lhs, self.sense, self.rhs = lhs, sense, rhs
    def is_dcp(self):
        if self.sense == "<=":
            return self.lhs.is_convex() and self.rhs.is_concave()
        return self.lhs.is_concave() and self.rhs.is_convex()
    def violation_fn(self):      # g(x) <= 0 form
        if self.sense == "<=":
            return lambda x: self.lhs.eval(x) - self.rhs.eval(x)
        return lambda x: self.rhs.eval(x) - self.lhs.eval(x)


def problem_is_dcp(expr, constraints, sense="min") -> bool:
    obj_ok = expr.is_convex() if sense == "min" else expr.is_concave()
    return bool(obj_ok and all(c.is_dcp() for c in constraints))


# ---------------------------------------------------------------- the three project problems
def project_problems(data):
    """Expression trees mirroring build_cvxpy_problem() of the three model modules."""
    from src.restored_convex import restored_model as rm
    s, b = rm.secant_parameters(data)
    cons = lambda x: [x >= data.lower, x <= data.upper, Sum(x) <= data.daily_limit]
    x1 = Var(24, True); x2 = Var(24, True); x3 = Var(24, True)
    return {
        "original": (Sum(Mul(Const(data.p), x1)), cons(x1)),
        "non_convex": (Sum(Mul(Const(data.p), Sqrt(x2))), cons(x2)),
        "restored": (Add(Sum(Mul(Const(data.p * s), x3)), Const(float(np.sum(data.p * b)))), cons(x3)),
    }


def engine_dcp_status(data) -> dict:
    return {k: {"dcp": problem_is_dcp(e, c), "objective_curvature": e.curvature()}
            for k, (e, c) in project_problems(data).items()}
