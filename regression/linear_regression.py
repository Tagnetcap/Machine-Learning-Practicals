"""Simple Linear Regression (OLS) - From Scratch."""
import math


def read_floats(prompt, count=None):
    while True:
        try:
            vals = [float(x) for x in input(prompt).replace(",", " ").split()]
            if (count is not None and len(vals) != count) or not vals:
                print(f"  Enter {count if count else 'at least 1'} valid numbers.")
                continue
            return vals
        except ValueError:
            print("  Invalid numbers. Try again.")


def main():
    print("=== Simple Linear Regression (OLS) ===")
    n = int(input("Number of records (min 2): ") or 4)
    feat = input("Feature name [X]: ").strip() or "X"
    target = input("Target name [Y]: ").strip() or "Y"

    x_vals, y_vals = [], []
    for i in range(max(2, n)):
        x, y = read_floats(f"  Record {i + 1} ({feat} {target}): ", 2)
        x_vals.append(x)
        y_vals.append(y)

    x_mean = sum(x_vals) / len(x_vals)
    y_mean = sum(y_vals) / len(y_vals)

    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    den = sum((x - x_mean) ** 2 for x in x_vals)
    if abs(den) < 1e-12:
        print("Error: All X values are identical; slope is undefined.")
        return

    b1 = num / den
    b0 = y_mean - b1 * x_mean

    preds = [b0 + b1 * x for x in x_vals]
    ss_res = sum((y - yh) ** 2 for y, yh in zip(y_vals, preds))
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    mse = ss_res / len(y_vals)
    r2 = 1.0 - (ss_res / ss_tot) if abs(ss_tot) > 1e-12 else 1.0

    print(f"\nMean({feat}) = {x_mean:.4f}, Mean({target}) = {y_mean:.4f}")
    print(f"Sum((x-xb)(y-yb)) = {num:.4f}, Sum((x-xb)^2) = {den:.4f}")
    print(f"Equation: {target} = {b0:.4f} + {b1:.4f} * {feat}")
    print(f"MSE = {mse:.4f} | RMSE = {math.sqrt(mse):.4f} | R^2 = {r2:.4f}")

    new_x = read_floats(f"\nEnter new {feat} to predict {target}: ", 1)[0]
    print(f"Predicted {target} = {b0 + b1 * new_x:.4f}")


if __name__ == "__main__":
    main()
