"""Polynomial Regression (Normal Equation + Gauss-Jordan) - From Scratch."""
import math


def solve_gauss_jordan(A, b):
    m = len(b)
    aug = [A[i][:] + [b[i]] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col] if abs(aug[col][col]) > 1e-12 else 1e-12
        aug[col] = [v / div for v in aug[col]]
        for r in range(m):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[col][j] for j in range(m + 1)]
    return [aug[i][m] for i in range(m)]


def main():
    print("=== Polynomial Regression ===")
    n = max(2, int(input("Number of records: ")))
    feat = input("Feature name [X]: ").strip() or "X"
    target = input("Target name [Y]: ").strip() or "Y"

    x_vals, y_vals = [], []
    for i in range(n):
        x, y = [float(v) for v in input(f"  Record {i + 1} ({feat} {target}): ").replace(",", " ").split()]
        x_vals.append(x)
        y_vals.append(y)

    deg = max(1, min(n - 1, int(input(f"Polynomial degree (1 to {n - 1}): "))))

    # Build Vandermonde matrix X and solve (X^T X) w = X^T y
    X = [[x ** p for p in range(deg + 1)] for x in x_vals]
    m = deg + 1
    XtX = [[sum(X[r][i] * X[r][j] for r in range(n)) for j in range(m)] for i in range(m)]
    Xty = [sum(X[r][i] * y_vals[r] for r in range(n)) for i in range(m)]
    w = solve_gauss_jordan(XtX, Xty)

    preds = [sum(w[p] * (x ** p) for p in range(m)) for x in x_vals]
    mse = sum((y - yh) ** 2 for y, yh in zip(y_vals, preds)) / n
    y_mean = sum(y_vals) / n
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    r2 = 1.0 - (mse * n / ss_tot) if abs(ss_tot) > 1e-12 else 1.0

    eq = " + ".join(f"{w[p]:.4f}*{feat}^{p}" if p > 0 else f"{w[0]:.4f}" for p in range(m))
    print(f"\nEquation: {target} = {eq}")
    print(f"MSE = {mse:.4f} | RMSE = {math.sqrt(mse):.4f} | R^2 = {r2:.4f}")

    new_x = float(input(f"\nEnter new {feat} to predict {target}: "))
    pred = sum(w[p] * (new_x ** p) for p in range(m))
    print(f"Predicted {target} = {pred:.4f}")


if __name__ == "__main__":
    main()
