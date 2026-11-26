"""
Multiple Linear Regression (Batch Gradient Descent) - Implemented From Scratch.

Fits y = b + w_1*x_1 + w_2*x_2 + ... + w_d*x_d on multi-feature datasets.
Uses Z-score standardization internally for stable gradient descent convergence,
then converts learned weights back to the original feature scale for display.
"""

import math


def get_positive_int(prompt, min_value=1):
    """Prompt until the user enters an integer >= min_value."""
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
            if val < min_value:
                print(f"  Please enter an integer >= {min_value}.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid integer.")


def get_positive_float(prompt):
    """Prompt until the user enters a finite float > 0."""
    while True:
        raw = input(prompt).strip()
        try:
            val = float(raw)
            if not math.isfinite(val) or val <= 0:
                print("  Please enter a positive finite number.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid number.")


def get_row_floats(prompt, expected_count):
    """Prompt for a space- or comma-separated row of floats of exact length."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != expected_count:
            print(f"  Expected {expected_count} values, got {len(parts)}. Try again.")
            continue
        try:
            vals = [float(p) for p in parts]
            if not all(math.isfinite(v) for v in vals):
                print("  All values must be finite numbers.")
                continue
            return vals
        except ValueError:
            print("  Invalid number format. Please enter numeric values.")


def standardize_features(X):
    """Compute column-wise mean and std, returning standardized matrix and stats."""
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n
        std = math.sqrt(var)
        stds.append(std if std > 1e-12 else 1.0)

    X_scaled = [
        [(X[i][j] - means[j]) / stds[j] for j in range(d)]
        for i in range(n)
    ]
    return X_scaled, means, stds


def train_multiple_linear_regression(X_scaled, y, learning_rate, epochs):
    """
    Train multiple linear regression using batch gradient descent.
    Minimizes MSE: J(w, b) = (1 / 2n) * sum((y_hat - y)^2).
    """
    n = len(X_scaled)
    d = len(X_scaled[0])
    weights = [0.0] * d
    bias = 0.0
    history = []

    log_interval = max(1, epochs // 10)

    for epoch in range(1, epochs + 1):
        grad_w = [0.0] * d
        grad_b = 0.0
        total_sq_error = 0.0

        for i in range(n):
            y_pred = bias + sum(weights[j] * X_scaled[i][j] for j in range(d))
            error = y_pred - y[i]
            total_sq_error += error * error
            grad_b += error
            for j in range(d):
                grad_w[j] += error * X_scaled[i][j]

        # Update parameters
        bias -= learning_rate * (grad_b / n)
        for j in range(d):
            weights[j] -= learning_rate * (grad_w[j] / n)

        mse = total_sq_error / n
        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            history.append((epoch, mse))

    return weights, bias, history


def unscale_parameters(scaled_w, scaled_b, means, stds):
    """Convert standardized-space weights and bias back to original feature scale."""
    orig_w = [scaled_w[j] / stds[j] for j in range(len(scaled_w))]
    orig_b = scaled_b - sum(
        (scaled_w[j] * means[j]) / stds[j] for j in range(len(scaled_w))
    )
    return orig_w, orig_b


def predict_row(row, weights, bias):
    """Predict target value for a single feature vector."""
    return bias + sum(w * x for w, x in zip(weights, row))


def main():
    print("=" * 70)
    print("   MULTIPLE LINEAR REGRESSION (GRADIENT DESCENT - FROM SCRATCH)")
    print("=" * 70)

    n = get_positive_int("Enter number of records: ", min_value=2)
    d = get_positive_int("Enter number of features: ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(d):
        name = input(f"  Feature {j + 1} name [default: X{j + 1}]: ").strip()
        feature_names.append(name if name else f"X{j + 1}")

    target_name = input("Enter target variable name [default: Y]: ").strip() or "Y"

    X = []
    y = []
    print(f"\nEnter {n} records (each with {d} feature values followed by {target_name}):")
    for i in range(n):
        vals = get_row_floats(
            f"  Record {i + 1} ({', '.join(feature_names)}, {target_name}): ",
            d + 1,
        )
        X.append(vals[:-1])
        y.append(vals[-1])

    learning_rate = get_positive_float("\nEnter learning rate (e.g., 0.05): ")
    epochs = get_positive_int("Enter number of epochs (e.g., 1000): ", min_value=1)

    # Display dataset
    print("\n" + "-" * 70)
    print("ENTERED DATASET")
    print("-" * 70)
    header = "  ".join(f"{name:>12}" for name in feature_names + [target_name])
    print(header)
    for i in range(n):
        row_str = "  ".join(f"{val:12.3f}" for val in X[i] + [y[i]])
        print(row_str)

    # Standardize and train
    X_scaled, means, stds = standardize_features(X)
    scaled_w, scaled_b, history = train_multiple_linear_regression(
        X_scaled, y, learning_rate, epochs
    )
    orig_w, orig_b = unscale_parameters(scaled_w, scaled_b, means, stds)

    # Intermediate training progress
    print("\n" + "-" * 70)
    print("FEATURE SCALING & TRAINING PROGRESS")
    print("-" * 70)
    for j, fname in enumerate(feature_names):
        print(f"  {fname}: mean = {means[j]:.4f}, std = {stds[j]:.4f}")

    print("\nEpoch-wise Mean Squared Error (MSE):")
    for ep, mse in history:
        print(f"  Epoch {ep:<6d} -> MSE: {mse:.6f}")

    # Evaluate on training data
    preds = [predict_row(row, orig_w, orig_b) for row in X]
    y_mean = sum(y) / n
    ss_res = sum((y[i] - preds[i]) ** 2 for i in range(n))
    ss_tot = sum((y[i] - y_mean) ** 2 for i in range(n))
    final_mse = ss_res / n
    r2 = 1.0 - (ss_res / ss_tot) if abs(ss_tot) > 1e-12 else 1.0

    # Display coefficients & equation
    print("\n" + "-" * 70)
    print("LEARNED PARAMETERS & REGRESSION EQUATION")
    print("-" * 70)
    print(f"Bias (b0): {orig_b:.6f}")
    for fname, w in zip(feature_names, orig_w):
        print(f"Weight ({fname}): {w:.6f}")

    terms = [f"{orig_b:.4f}"]
    for fname, w in zip(feature_names, orig_w):
        sign = "+" if w >= 0 else "-"
        terms.append(f"{sign} {abs(w):.4f}*{fname}")
    print(f"\nEquation: {target_name} = {' '.join(terms)}")
    print(f"Final MSE : {final_mse:.6f}")
    print(f"R^2 Score : {r2:.6f}")

    print("\nTraining Predictions:")
    print(f"{'Actual':>12} {'Predicted':>14} {'Error':>14}")
    for yt, yp in zip(y, preds):
        print(f"{yt:12.4f} {yp:14.4f} {yt - yp:14.4f}")

    # Interactive prediction
    print("\n" + "-" * 70)
    print("PREDICT NEW SAMPLE")
    print("-" * 70)
    while True:
        sample = get_row_floats(
            f"Enter new sample ({', '.join(feature_names)}): ", d
        )
        pred_val = predict_row(sample, orig_w, orig_b)
        print(f"Predicted {target_name}: {pred_val:.4f}")
        if input("Predict another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
