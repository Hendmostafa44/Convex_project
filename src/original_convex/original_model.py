import cvxpy as cp
from src.common import p, L, U, E


def solve():
    x = cp.Variable(24, nonneg=True)                      # استهلاك كل ساعة
    objective = cp.Minimize(cp.sum(cp.multiply(p, x)))    # التكلفة الكلية
    constraints = [x >= L, x <= U, cp.sum(x) <= E]
    problem = cp.Problem(objective, constraints)

    problem.solve()
    print("Status:", problem.status)                       # notebook cell 10
    print("Optimal Cost:", problem.value)
    print("Objective is DCP:", objective.expr.is_dcp())    # notebook cell 12 (الهدف خطي -> True)
    is_dcp = problem.is_dcp()
    print("Problem is DCP:", is_dcp)
    return x.value, problem.value, is_dcp, problem.status


if __name__ == "__main__":
    x, value, is_dcp, status = solve()
    print("DCP:", is_dcp, "| status:", status, "| cost:", round(value, 4))
