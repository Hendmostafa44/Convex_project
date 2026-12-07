import numpy as np
import cvxpy as cp
from src.common import ROOT, day, c, p, L, U, E

s = (np.sqrt(U) - np.sqrt(L)) / (U - L)     # ميل الوتر لكل ساعة
b = np.sqrt(L) - s * L                       # h(x) = p * (s*x + b)


def solve():
    x = cp.Variable(24, nonneg=True)
    objective = cp.Minimize(cp.sum(cp.multiply(p * s, x)) + float(np.sum(p * b)))
    problem = cp.Problem(objective, [x >= L, x <= U, cp.sum(x) <= E])

    is_dcp = problem.is_dcp()                # خطي -> True
    print("Is the problem DCP compliant?", is_dcp)             # notebook cell 13
    problem.solve()
    print("Optimization Status:", problem.status)              # notebook cell 15
    print("Restored Objective Value:", problem.value)
    print("Optimized Consumption:", x.value)
    return x.value, problem.value, is_dcp, problem.status


def save_restored_data(x_opt):
    # notebook cell 17: نضيف الاستهلاك الأمثل وتكلفة الـ secant ونحفظ الملف
    restored_df = day.copy()
    restored_df["modified_cost"] = day["price"] * np.sqrt(day["consumption_kwh"])
    restored_df["optimized_consumption"] = x_opt
    restored_df["restored_cost"] = p * (s * c + b)
    folder = ROOT / "restored_convex"
    folder.mkdir(exist_ok=True)
    restored_df.to_csv(folder / "restored_energy_day_24h.csv", index=False)
    print("Restored dataset created successfully!")


def compare_objectives(value_at_optimum):
    # notebook cell 19: مقارنة قيم الهدف
    print("Non-Convex Objective Value:", np.sum(p * np.sqrt(c)))
    print("Restored Convex Objective Value:", np.sum(p * (s * c + b)))
    print("Optimized Restored Objective Value:", value_at_optimum)


if __name__ == "__main__":
    x, value, is_dcp, status = solve()
    print("DCP:", is_dcp, "| status:", status, "| objective:", round(value, 4))
