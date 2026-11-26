"""
Polynomial Regression - Implemented From Scratch.

Fits a polynomial curve y = w_0 + w_1*x + w_2*x^2 + ... + w_p*x^p
by constructing the Vandermonde design matrix and solving the Normal Equation
(X^T * X) * w = X^T * y using Gauss-Jordan elimination with partial pivoting.
"""

import math


def get_positive_int(prompt, min_value=1, max_value=None):
    """Prompt until the user enters an integer within [min_value, max_value]."""
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
            if val < min_value or (max_value is not None and val > max_value):
                bound_msg = (
                    f"between {min_value} and {max_value}"
                    if max_value is not None
                    else f">= {min_value}"
                )
                print(f"  Please enter an integer {bound_msg}.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid integer.")


def get_float(prompt):
    """Prompt until the user enters a finite float."""
    while True:
        raw = input(prompt).strip()
        try:
            val = float(raw)
            if not math.isfinite(val):
                print("  Please enter a finite number.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid number.")


def build_vandermonde_matrix(x_vals, degree):
    """Construct design matrix X where row i is [1, x_i, x_i^2, ..., x_i^degree]."""
    matrix = []
    for x in x_vals:
        row = [x ** p for p in range(degree + 1)]
        matrix.append(row)
    return matrix


def transpose_matrix(mat):
    """Return transpose of a 2D list."""
    rows = len(mat)
    cols = len(mat[0])
    return [[mat[r][c] for r in range(rows)] for c in range(cols)]


def multiply_matrices(A, B):
    """Multiply two 2D matrices A (m x k) and B (k x n)."""
    m, k, n = len(A), len(A[0]), len(B[0])
    result = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            total = 0.0
            for t in range(k):
                total += A[i][t] * B[t][j]
            result[i][j] = total
    return result


def multiply_matrix_vector(A, v):
    """Multiply 2D matrix A (m x k) by column vector v (length k)."""
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def solve_linear_system(A, b):
    """
    Solve A * w = b using Gauss-Jordan elimination with partial pivoting.
    Adds tiny diagonal ridge if pivot is near zero to avoid division by zero.
    """
    size = len(b)
    aug = [A[i][:] + [b[i]] for i in range(size)]

    for col in range(size):
        # Partial pivoting: find row with largest absolute value in current column
        pivot_row = max(range(col, size), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        if abs(pivot) < 1e-12:
            # Tiny ridge stabilization for nearly singular normal matrices
            pivot = 1e-12 if pivot >= 0 else -1e-12
            aug[col][col] = pivot

        # Normalize pivot row
        for j in range(col, size + 1):
            aug[col][j] /= pivot

        # Eliminate current column in all other rows
        for r in range(size):
            if r != col:
                factor = aug[r][col]
                for j in range(col, size + 1):
                    aug[r][j] -= factor * aug[col][j]

    return [aug[i][size] for i in range(size)]


def evaluate_polynomial(coeffs, x):
    """Evaluate sum(w_p * x^p)."""
    return sum(w * (x ** p) for p, w in enumerate(coeffs))


def main():
    print("=" * 68)
    print("       POLYNOMIAL REGRESSION (NORMAL EQUATION - FROM SCRATCH)")
    print("=" * 68)

    n = get_positive_int("Enter number of records (minimum 2): ", min_value=2)
    feature_name = input("Enter feature name [default: X]: ").strip() or "X"
    target_name = input("Enter target name [default: Y]: ").strip() or "Y"

    x_vals = []
    y_vals = []
    print(f"\nEnter {n} data points:")
    for i in range(n):
        print(f"Record {i + 1}:")
        x_vals.append(get_float(f"  {feature_name}: "))
        y_vals.append(get_float(f"  {target_name}: "))

    max_deg = n - 1
    degree = get_positive_int(
        f"\nEnter polynomial degree (1 to {max_deg}): ",
        min_value=1,
        max_value=max_deg,
    )

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print(f"{'No.':<6}{feature_name:<18}{target_name:<18}")
    for i in range(n):
        print(f"{i + 1:<6}{x_vals[i]:<18.4f}{y_vals[i]:<18.4f}")

    # Build Vandermonde matrix and solve Normal Equation
    X = build_vandermonde_matrix(x_vals, degree)
    X_T = transpose_matrix(X)
    XtX = multiply_matrices(X_T, X)
    Xty = multiply_matrix_vector(X_T, y_vals)
    coeffs = solve_linear_system(XtX, Xty)

    # Intermediate calculations
    print("\n" + "-" * 68)
    print("INTERMEDIATE NORMAL EQUATION MATRICES")
    print("-" * 68)
    print("Normal Matrix (X^T * X):")
    for row in XtX:
        print("  [" + "  ".join(f"{v:12.4f}" for v in row) + "]")
    print("Right-Hand Side Vector (X^T * y):")
    print("  [" + "  ".join(f"{v:12.4f}" for v in Xty) + "]")

    # Metrics
    preds = [evaluate_polynomial(coeffs, x) for x in x_vals]
    y_mean = sum(y_vals) / n
    ss_res = sum((y_vals[i] - preds[i]) ** 2 for i in range(n))
    ss_tot = sum((y_vals[i] - y_mean) ** 2 for i in range(n))
    mse = ss_res / n
    rmse = math.sqrt(mse)
    r2 = 1.0 - (ss_res / ss_tot) if abs(ss_tot) > 1e-12 else 1.0

    # Display polynomial equation and results
    print("\n" + "-" * 68)
    print("POLYNOMIAL REGRESSION MODEL")
    print("-" * 68)
    for p, w in enumerate(coeffs):
        print(f"  Coefficient w_{p} (x^{p}): {w:.6f}")

    eq_parts = [f"{coeffs[0]:.4f}"]
    for p in range(1, len(coeffs)):
        w = coeffs[p]
        sign = "+" if w >= 0 else "-"
        var_term = feature_name if p == 1 else f"{feature_name}^{p}"
        eq_parts.append(f"{sign} {abs(w):.4f}*{var_term}")

    print(f"\nEquation  : {target_name} = {' '.join(eq_parts)}")
    print(f"MSE       : {mse:.6f}")
    print(f"RMSE      : {rmse:.6f}")
    print(f"R^2 Score : {r2:.6f}")

    print("\nTraining Predictions:")
    print(f"{'X':>10} {'Actual':>12} {'Predicted':>14} {'Residual':>14}")
    for x, yt, yp in zip(x_vals, y_vals, preds):
        print(f"{x:10.3f} {yt:12.4f} {yp:14.4f} {yt - yp:14.4f}")

    # Interactive prediction
    print("\n" + "-" * 68)
    print("PREDICTION FOR NEW SAMPLE")
    print("-" * 68)
    while True:
        new_x = get_float(f"Enter new {feature_name} value: ")
        pred_y = evaluate_polynomial(coeffs, new_x)
        print(f"Predicted {target_name} for {feature_name} = {new_x:.4f} -> {pred_y:.4f}")
        if input("Predict another value? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
