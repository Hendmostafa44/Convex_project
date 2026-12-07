import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common import RESULTS, day, c, p, L, U
from src.restored_convex.restored_model import s, b

hours = day["hour"].values
T = 20   # ساعة الذروة (للرسومات الخاصة بالـ restored)


def save(name):
    plt.savefig(RESULTS / name, dpi=100)
    plt.close()


#  Person 2 (Untitled14.ipynb) 
def original_vs_optimized(x_opt):                       # cell 13
    plt.figure(figsize=(12, 6))
    plt.plot(hours, c, marker="o", label="Original Consumption")
    plt.plot(hours, x_opt, marker="o", label="Optimized Consumption")
    plt.xlabel("Hour")
    plt.ylabel("Consumption (kWh)")
    plt.title("Original vs Optimized Energy Consumption")
    plt.xticks(range(24))
    plt.legend()
    plt.grid(True)
    save("1_original_vs_optimized.png")


def price_by_hour():                                    # cell 14
    plt.figure(figsize=(12, 5))
    plt.bar(day["hour"], day["price"])
    plt.xlabel("Hour")
    plt.ylabel("Electricity Price")
    plt.title("Electricity Price by Hour")
    plt.xticks(range(24))
    plt.grid(axis="y")
    save("2_price_by_hour.png")


# Person 4 (non_convex.ipynb) 
def consumption_vs_modified_cost():                     # cell 3
    modified_cost = day["price"] * np.sqrt(day["consumption_kwh"])
    plt.figure(figsize=(10, 5))
    plt.plot(day["hour"], day["consumption_kwh"], marker="o", label="Original Consumption")
    plt.plot(day["hour"], modified_cost, marker="s", label="Modified Cost")
    plt.xlabel("Hour")
    plt.ylabel("Value")
    plt.title("Original Consumption vs Modified Cost")
    plt.xticks(range(24))
    plt.grid(True)
    plt.legend()
    save("3_consumption_vs_modified_cost.png")


def sqrt_function():                                    # cell 8
    x_values = np.linspace(0.01, 7, 200)
    y_values = np.sqrt(x_values)
    plt.figure(figsize=(9, 6))
    plt.plot(x_values, y_values, linewidth=2)
    plt.xlabel("Electricity Consumption (kWh)")
    plt.ylabel("Square Root of Consumption")
    plt.title("Non-Convex Objective Component: Square Root Function")
    plt.grid(True)
    plt.legend(["f(x) = sqrt(x)"])
    save("4_sqrt_function.png")


def concavity_demo():                                   # cell 9
    x = np.linspace(0, 7, 200)
    y = np.sqrt(x)
    x1, x2 = 1, 4
    y1, y2 = np.sqrt(x1), np.sqrt(x2)
    line = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    plt.figure(figsize=(9, 6))
    plt.plot(x, y, label="Square Root Function")
    plt.plot(x, line, "--", label="Straight Line")
    plt.scatter([x1, x2], [y1, y2])
    plt.xlabel("Consumption (kWh)")
    plt.ylabel("f(x)")
    plt.title("Concavity Demonstration of Square Root Function")
    plt.legend()
    plt.grid(True)
    save("5_concavity_demo.png")


# Person 5 (restored_convex.ipynb) 
def function_vs_secant():                               # cell 21
    x_values = np.linspace(L.min(), U.max(), 200)
    original_function = np.sqrt(x_values)
    L_plot, U_plot = L.min(), U.max()
    s_plot = (np.sqrt(U_plot) - np.sqrt(L_plot)) / (U_plot - L_plot)
    b_plot = np.sqrt(L_plot) - s_plot * L_plot
    secant_function = s_plot * x_values + b_plot
    plt.figure(figsize=(9, 5))
    plt.plot(x_values, original_function, label="Original: sqrt(x)", linewidth=2)
    plt.plot(x_values, secant_function, label="Secant Approximation", linestyle="--", linewidth=2)
    plt.xlabel("Consumption (x)")
    plt.ylabel("Function Value")
    plt.title("Non-Convex Function vs Secant Approximation")
    plt.legend()
    plt.grid(True)
    save("6_function_vs_secant.png")


def restored_consumption(x_opt):                        # cell 23
    plt.figure(figsize=(10, 5))
    plt.plot(day["hour"], c, marker="o", label="Original Consumption")
    plt.plot(day["hour"], x_opt, marker="s", label="Optimized Consumption")
    plt.xlabel("Hour")
    plt.ylabel("Consumption (kWh)")
    plt.title("Original vs Optimized Energy Consumption")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    save("7_restored_original_vs_optimized.png")

#  إضافات للمقارنة بين الـ 3 مراحل 
def cost_vs_consumption():
    xs = np.linspace(0.05, 1.8 * U[T], 300)          # مدى واسع عشان الانحناء يبان
    box = np.linspace(L[T], U[T], 100)               # المدى الممكن بس
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(xs, p[T] * xs, "#2563EB");              ax[0].set_title("Original: p*x (convex)")
    ax[1].plot(xs, p[T] * np.sqrt(xs), "#DC2626");     ax[1].set_title("Non-convex: p*sqrt(x) (concave)")
    ax[2].plot(box, p[T] * (s[T] * box + b[T]), "#059669"); ax[2].set_title("Restored: secant (convex)")
    for a in ax:
        a.axvspan(L[T], U[T], color="gray", alpha=0.15); a.set_xlabel("consumption in hour 20 (kWh)"); a.grid(True)
    ax[0].set_ylabel("cost")
    plt.tight_layout()
    save("8_cost_vs_consumption.png")


def recovered_function():
    box = np.linspace(L[T], U[T], 200)
    g = p[T] * np.sqrt(box)
    h = p[T] * (s[T] * box + b[T])
    plt.figure(figsize=(9, 6))
    plt.plot(box, g, "#DC2626", label="p*sqrt(x) (concave)")
    plt.plot(box, h, "#059669", linestyle="--", label="secant (convex)")
    plt.fill_between(box, h, g, color="gray", alpha=0.3, label="gap")
    plt.xlabel("Consumption in hour 20 (kWh)")
    plt.ylabel("Cost")
    plt.title("Recovered Function: Secant of the Square Root Term")
    plt.legend()
    plt.grid(True)
    save("9_recovered_function.png")


def hourly_comparison(x_orig, x_nc, x_rest):
    plt.figure(figsize=(12, 6))
    plt.plot(hours, c, marker="s", color="gray", label="Original Consumption")
    plt.plot(hours, x_orig, marker="o", label="Original Model (optimized)")
    plt.plot(hours, x_nc, marker="^", linestyle="--", label="Non-Convex Model")
    plt.plot(hours, x_rest, marker="x", linestyle=":", label="Restored Model")
    plt.xlabel("Hour")
    plt.ylabel("Consumption (kWh)")
    plt.title("Optimized Consumption: Original vs Non-Convex vs Restored")
    plt.xticks(range(24))
    plt.legend()
    plt.grid(True)
    save("10_three_models_comparison.png")


def cost_comparison(results):
    names = list(results)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(names, [results[n]["tariff_cost"] for n in names], color=["#2563EB", "#DC2626", "#059669"])
    ax[0].set_title("Tariff cost  sum(p*x)")
    ax[1].bar(names, [results[n]["objective"] for n in names], color=["#2563EB", "#DC2626", "#059669"])
    ax[1].set_title("Objective value of each model")
    plt.tight_layout()
    save("11_cost_comparison.png")
