"""
Simple Linear Regression (Ordinary Least Squares) - Implemented From Scratch.

Models a linear relationship y = b0 + b1 * x between a single independent
feature (x) and a continuous target variable (y) using closed-form OLS formulas.
"""

import math


def get_positive_int(prompt, min_value=1):
    """Prompt until the user enters an integer >= min_value."""
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
            if value < min_value:
                print(f"  Please enter an integer >= {min_value}.")
                continue
            return value
        except ValueError:
            print("  Invalid input. Please enter a valid integer.")


def get_float(prompt):
    """Prompt until the user enters a valid finite floating-point number."""
    while True:
        raw = input(prompt).strip()
        try:
            value = float(raw)
            if not math.isfinite(value):
                print("  Please enter a finite number.")
                continue
            return value
        except ValueError:
            print("  Invalid input. Please enter a valid number.")


def get_non_empty_text(prompt, default_text):
    """Prompt for a label/name, falling back to default_text if left blank."""
    raw = input(f"{prompt} [default: {default_text}]: ").strip()
    return raw if raw else default_text


def compute_mean(values):
    """Calculate arithmetic mean manually."""
    return sum(values) / len(values)


def fit_simple_linear_regression(x_vals, y_vals):
    """
    Compute OLS slope (b1), intercept (b0), and intermediate deviation terms.

    Formulas:
        b1 = sum((x_i - x_mean) * (y_i - y_mean)) / sum((x_i - x_mean)^2)
        b0 = y_mean - b1 * x_mean
    """
    n = len(x_vals)
    x_mean = compute_mean(x_vals)
    y_mean = compute_mean(y_vals)

    deviations = []
    numerator = 0.0
    denominator = 0.0

    for i in range(n):
        dx = x_vals[i] - x_mean
        dy = y_vals[i] - y_mean
        xy_prod = dx * dy
        dx_sq = dx * dx
        numerator += xy_prod
        denominator += dx_sq
        deviations.append((x_vals[i], y_vals[i], dx, dy, xy_prod, dx_sq))

    if abs(denominator) < 1e-12:
        raise ValueError(
            "All X values are identical (variance of X is zero); slope is undefined."
        )

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return intercept, slope, x_mean, y_mean, numerator, denominator, deviations


def evaluate_predictions(x_vals, y_vals, intercept, slope):
    """Compute predicted values, MSE, RMSE, and R^2 score."""
    n = len(x_vals)
    y_mean = compute_mean(y_vals)

    predictions = [intercept + slope * x for x in x_vals]
    ss_res = sum((y_vals[i] - predictions[i]) ** 2 for i in range(n))
    ss_tot = sum((y_vals[i] - y_mean) ** 2 for i in range(n))

    mse = ss_res / n
    rmse = math.sqrt(mse)
    r2 = 1.0 - (ss_res / ss_tot) if abs(ss_tot) > 1e-12 else 1.0
    return predictions, mse, rmse, r2


def main():
    print("=" * 65)
    print("       SIMPLE LINEAR REGRESSION (OLS - FROM SCRATCH)")
    print("=" * 65)

    n = get_positive_int("Enter number of records (minimum 2): ", min_value=2)
    feature_name = get_non_empty_text("Enter feature name (X)", "X")
    target_name = get_non_empty_text("Enter target name (Y)", "Y")

    x_vals = []
    y_vals = []
    print(f"\nEnter {n} data points:")
    for i in range(n):
        print(f"Record {i + 1}:")
        x = get_float(f"  {feature_name}: ")
        y = get_float(f"  {target_name}: ")
        x_vals.append(x)
        y_vals.append(y)

    # Display entered dataset
    print("\n" + "-" * 65)
    print("ENTERED DATASET")
    print("-" * 65)
    print(f"{'No.':<6}{feature_name:<18}{target_name:<18}")
    for i in range(n):
        print(f"{i + 1:<6}{x_vals[i]:<18.4f}{y_vals[i]:<18.4f}")

    try:
        intercept, slope, x_mean, y_mean, num, den, devs = fit_simple_linear_regression(
            x_vals, y_vals
        )
    except ValueError as exc:
        print(f"\nError: {exc}")
        return

    # Display intermediate calculations
    print("\n" + "-" * 65)
    print("INTERMEDIATE CALCULATIONS")
    print("-" * 65)
    print(f"Mean of {feature_name} (x_bar) = {x_mean:.4f}")
    print(f"Mean of {target_name} (y_bar) = {y_mean:.4f}\n")
    print(
        f"{'x':>10} {'y':>10} {'x-x_bar':>12} {'y-y_bar':>12} "
        f"{'(x-xb)(y-yb)':>14} {'(x-xb)^2':>12}"
    )
    for x, y, dx, dy, prod, sq in devs:
        print(f"{x:10.3f} {y:10.3f} {dx:12.3f} {dy:12.3f} {prod:14.3f} {sq:12.3f}")

    print(f"\nSum((x - x_bar)(y - y_bar)) = {num:.4f}")
    print(f"Sum((x - x_bar)^2)          = {den:.4f}")

    # Display fitted model
    predictions, mse, rmse, r2 = evaluate_predictions(x_vals, y_vals, intercept, slope)
    sign = "+" if slope >= 0 else "-"
    print("\n" + "-" * 65)
    print("REGRESSION MODEL & METRICS")
    print("-" * 65)
    print(f"Intercept (b0) : {intercept:.6f}")
    print(f"Slope     (b1) : {slope:.6f}")
    print(f"Equation       : {target_name} = {intercept:.4f} {sign} {abs(slope):.4f} * {feature_name}")
    print(f"MSE            : {mse:.6f}")
    print(f"RMSE           : {rmse:.6f}")
    print(f"R^2 Score      : {r2:.6f}")

    print("\nTraining Set Predictions:")
    print(f"{'Actual':>12} {'Predicted':>14} {'Residual':>14}")
    for y_true, y_pred in zip(y_vals, predictions):
        print(f"{y_true:12.4f} {y_pred:14.4f} {y_true - y_pred:14.4f}")

    # Interactive prediction
    print("\n" + "-" * 65)
    print("PREDICTION FOR NEW SAMPLE")
    print("-" * 65)
    while True:
        new_x = get_float(f"Enter a new {feature_name} value to predict {target_name}: ")
        new_y = intercept + slope * new_x
        print(f"Predicted {target_name} for {feature_name} = {new_x:.4f} -> {new_y:.4f}")
        again = input("Predict another value? (y/n): ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()
