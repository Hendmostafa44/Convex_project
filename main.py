# main.py -- بيشغّل المشروع كله:  python main.py
import numpy as np
import pandas as pd
import cvxpy as cp
from src.common import RESULTS, p, c
from src.data_processing import data_check
from src.original_convex import original_model
from src.convexity_analysis import convexity_check
from src.non_convex import non_convex_model
from src.restored_convex import restored_model
from src.visualization import plots, convex_hull

print("CVXPY", cp.__version__)

# 0) فحص الداتا (من الـ notebooks)
data_check.check()

# 1) النماذج التلاتة
x_o, v_o, dcp_o, st_o = original_model.solve()
non_convex_model.save_modified_data()
x_n, v_n, dcp_n = non_convex_model.analyze()
x_r, v_r, dcp_r, st_r = restored_model.solve()
restored_model.save_restored_data(x_r)
restored_model.compare_objectives(v_r)

results = {
    "Original":   {"x": x_o, "objective": v_o, "dcp": dcp_o, "status": st_o},
    "Non-convex": {"x": x_n, "objective": v_n, "dcp": dcp_n, "status": "analytical (not solved by CVXPY)"},
    "Restored":   {"x": x_r, "objective": v_r, "dcp": dcp_r, "status": st_r},
}
for r in results.values():
    r["tariff_cost"] = float(np.dot(p, r["x"]))        # التكلفة الفعلية sum(p*x)
    r["consumption"] = float(np.sum(r["x"]))

# جدول النتيجة (notebook Person 2 - cell 11)
print(pd.DataFrame({"hour": range(24), "price": p, "original_consumption": c, "optimized_consumption": x_o}))

# 2) تحليل الـ convexity (Hessian)
curvature = convexity_check.check()

# 3) جدول النتائج
table = pd.DataFrame([{"model": n, "objective": round(r["objective"], 6), "tariff_cost": round(r["tariff_cost"], 6),
                       "total_consumption": round(r["consumption"], 6), "is_dcp": r["dcp"], "status": r["status"]}
                      for n, r in results.items()])
table["curvature (Hessian)"] = list(curvature.values())
table.to_csv(RESULTS / "results.csv", index=False)
pd.DataFrame({"hour": range(24), "price": p, "baseline": c, "original": x_o, "non_convex": x_n, "restored": x_r}
             ).to_csv(RESULTS / "hourly_results.csv", index=False)
print(table.to_string(index=False))

# 4) الرسومات  (1-5 مطابقة لـ notebooks Person 2/4 ، 6-7 و 13 لـ notebook Person 5 ، والباقي إضافات للمقارنة)
plots.original_vs_optimized(x_o); plots.price_by_hour()
plots.consumption_vs_modified_cost(); plots.sqrt_function(); plots.concavity_demo()
plots.function_vs_secant(); plots.restored_consumption(x_r)
plots.cost_vs_consumption(); plots.recovered_function(); plots.hourly_comparison(x_o, x_n, x_r); plots.cost_comparison(results)
convex_hull.dataset_hull(); convex_hull.hull_hour_vs_consumption(); convex_hull.envelope_hull()
print("saved results/ (csv + 14 figures)")
