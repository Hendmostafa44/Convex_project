import numpy as np
from src.common import p, L, U


def verdict(H):
    eig = np.linalg.eigvalsh(H)
    if abs(eig.min()) < 1e-12 and abs(eig.max()) < 1e-12:
        return "خطية (affine): convex و concave"
    if eig.min() >= -1e-12:
        return "convex"
    if eig.max() <= 1e-12:
        return "concave"
    return "لا هذا ولا ذاك"


def check():
    x = (L + U) / 2                                   # نقطة داخل المنطقة الممكنة
    zero = np.zeros((24, 24))
    hessians = {
        "Original  (p*x)":      zero,                              # دالة خطية -> Hessian = 0
        "Non-convex (p*sqrt x)": np.diag(-p / (4 * x ** 1.5)),     # d2/dx2 sqrt(x) = -1/4 x^-1.5 < 0
        "Restored  (secant)":   zero,                              # دالة خطية -> Hessian = 0
    }
    return {name: verdict(H) for name, H in hessians.items()}


if __name__ == "__main__":
    for name, v in check().items():
        print(name, "->", v)
