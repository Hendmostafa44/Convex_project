import numpy as np
import cvxpy as cp
from src.common import ROOT, day, p, L, U, E


def analyze():
    x = cp.Variable(24, nonneg=True)
    objective = cp.Minimize(cp.sum(cp.multiply(p, cp.sqrt(x))))
    problem = cp.Problem(objective, [x >= L, x <= U, cp.sum(x) <= E])
    print("Is objective convex?")                   # notebook cell 7
    print(objective.expr.is_convex())               # False
    print("\nIs objective concave?")
    print(objective.expr.is_concave())              # True
    print("\nIs the problem DCP compliant?")
    is_dcp = problem.is_dcp()                       # False  (مش بنعمل solve لأن CVXPY هيرفض)
    print(is_dcp)

    # الحل الأمثل بالتحليل: كل حد بيزيد مع x (p > 0)، والحد الأدنى L ممكن (sum(L) <= E)
    # فأقل قيمة هي x = L في كل ساعة.
    x_opt = L.copy()
    value = float(np.sum(p * np.sqrt(x_opt)))
    return x_opt, value, is_dcp


def save_modified_data():
    # notebook cells 3-4: بنضيف عمود modified_cost = price * sqrt(consumption) ونحفظ الملف
    day_df = day.copy()
    day_df["modified_cost"] = day_df["price"] * np.sqrt(day_df["consumption_kwh"])
    (ROOT / "non_convex").mkdir(exist_ok=True)
    day_df.to_csv(ROOT / "non_convex" / "modified_energy_day_24h.csv", index=False)
    print("Modified dataset saved successfully!")
    print(day_df.shape)
    print(day_df.columns.tolist())


if __name__ == "__main__":
    x, value, is_dcp = analyze()
    print("DCP:", is_dcp, "| objective:", round(value, 4))
