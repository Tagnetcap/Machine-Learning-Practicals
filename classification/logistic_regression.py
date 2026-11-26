"""
Binary Logistic Regression (Sigmoid + Gradient Descent) - Implemented From Scratch.

Models P(y = 1 | x) = 1 / (1 + exp(-(w . x + b))) using binary cross-entropy
loss and batch gradient descent. Standardizes features internally for reliable
convergence, then reports probabilities and class predictions.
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
    """Prompt until the user enters a positive finite float."""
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


def get_binary_record(prompt, n_features):
    """Prompt for n_features floats followed by binary label 0 or 1."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != n_features + 1:
            print(f"  Expected {n_features + 1} values, got {len(parts)}. Try again.")
            continue
        try:
            feats = [float(p) for p in parts[:n_features]]
            label = int(parts[-1])
            if not all(math.isfinite(x) for x in feats):
                print("  Feature values must be finite numbers.")
                continue
            if label not in (0, 1):
                print("  Target label must be 0 or 1 for binary logistic regression.")
                continue
            return feats, label
        except ValueError:
            print("  Invalid format. Enter numeric features and integer label (0 or 1).")


def get_feature_vector(prompt, n_features):
    """Prompt for n_features numeric values."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != n_features:
            print(f"  Expected {n_features} values, got {len(parts)}. Try again.")
            continue
        try:
            feats = [float(p) for p in parts]
            if not all(math.isfinite(x) for x in feats):
                print("  Feature values must be finite numbers.")
                continue
            return feats
        except ValueError:
            print("  Invalid number format.")


def sigmoid(z):
    """Numerically stable sigmoid function."""
    z_clipped = max(-500.0, min(500.0, z))
    return 1.0 / (1.0 + math.exp(-z_clipped))


def standardize(X):
    """Z-score standardize feature columns."""
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n
        s = math.sqrt(var)
        stds.append(s if s > 1e-12 else 1.0)
    X_scaled = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    return X_scaled, means, stds


def train_logistic_regression(X_scaled, y, learning_rate, epochs):
    """Train binary logistic regression via batch gradient descent on BCE loss."""
    n = len(X_scaled)
    d = len(X_scaled[0])
    weights = [0.0] * d
    bias = 0.0
    history = []
    log_every = max(1, epochs // 10)
    eps = 1e-12

    for epoch in range(1, epochs + 1):
        grad_w = [0.0] * d
        grad_b = 0.0
        bce_loss = 0.0

        for i in range(n):
            z = bias + sum(weights[j] * X_scaled[i][j] for j in range(d))
            p = sigmoid(z)
            p_safe = max(eps, min(1.0 - eps, p))
            bce_loss -= y[i] * math.log(p_safe) + (1 - y[i]) * math.log(1.0 - p_safe)

            err = p - y[i]
            grad_b += err
            for j in range(d):
                grad_w[j] += err * X_scaled[i][j]

        bias -= learning_rate * (grad_b / n)
        for j in range(d):
            weights[j] -= learning_rate * (grad_w[j] / n)

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            history.append((epoch, bce_loss / n))

    return weights, bias, history


def main():
    print("=" * 68)
    print("       BINARY LOGISTIC REGRESSION (FROM SCRATCH)")
    print("=" * 68)

    n_records = get_positive_int("Enter number of records: ", min_value=2)
    n_features = get_positive_int("Enter number of features: ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} [default: X{j + 1}]: ").strip()
        feature_names.append(name if name else f"X{j + 1}")
    target_name = input("Enter binary target name [default: Label]: ").strip() or "Label"

    X = []
    y = []
    print(f"\nEnter {n_records} records ({', '.join(feature_names)}, {target_name} in {{0, 1}}):")
    for i in range(n_records):
        feats, lbl = get_binary_record(f"  Record {i + 1}: ", n_features)
        X.append(feats)
        y.append(lbl)

    learning_rate = get_positive_float("\nEnter learning rate (e.g., 0.1): ")
    epochs = get_positive_int("Enter number of epochs (e.g., 1000): ", min_value=1)

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print("  ".join(f"{col:>12}" for col in feature_names + [target_name]))
    for row, lbl in zip(X, y):
        print("  ".join(f"{v:12.3f}" for v in row) + f"  {lbl:>12}")

    # Standardize and train
    X_scaled, means, stds = standardize(X)
    weights, bias, history = train_logistic_regression(X_scaled, y, learning_rate, epochs)

    print("\n" + "-" * 68)
    print("TRAINING PROGRESS (BINARY CROSS-ENTROPY LOSS)")
    print("-" * 68)
    for ep, loss in history:
        print(f"  Epoch {ep:<6d} -> BCE Loss: {loss:.6f}")

    # Convert weights back to original scale for interpretability
    orig_w = [weights[j] / stds[j] for j in range(n_features)]
    orig_b = bias - sum((weights[j] * means[j]) / stds[j] for j in range(n_features))

    print("\n" + "-" * 68)
    print("LEARNED PARAMETERS & TRAINING EVALUATION")
    print("-" * 68)
    print(f"Bias (b): {orig_b:.6f}")
    for fname, w in zip(feature_names, orig_w):
        print(f"Weight ({fname}): {w:.6f}")

    correct = 0
    print("\nTraining Predictions:")
    print(f"{'Actual':>8} {'Prob(y=1)':>12} {'Predicted':>12}")
    for row, actual in zip(X, y):
        z = orig_b + sum(orig_w[j] * row[j] for j in range(n_features))
        prob = sigmoid(z)
        pred = 1 if prob >= 0.5 else 0
        if pred == actual:
            correct += 1
        print(f"{actual:>8} {prob:12.4f} {pred:>12}")

    print(f"\nTraining Accuracy: {correct}/{n_records} ({(correct / n_records) * 100:.2f}%)")

    # Interactive prediction
    print("\n" + "-" * 68)
    print("PREDICT NEW SAMPLE")
    print("-" * 68)
    while True:
        sample = get_feature_vector(f"Enter new sample ({', '.join(feature_names)}): ", n_features)
        z = orig_b + sum(orig_w[j] * sample[j] for j in range(n_features))
        prob = sigmoid(z)
        pred = 1 if prob >= 0.5 else 0
        print(f"Linear score (z)     : {z:.4f}")
        print(f"Probability P(y=1|x) : {prob:.4f}")
        print(f"Predicted {target_name}     : {pred}")
        if input("\nPredict another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
