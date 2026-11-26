"""
Practical: Logistic Regression for Binary Classification
Description:
    Implements binary classification using the Sigmoid (logistic) function:
    p = 1 / (1 + exp(-(w * x + b)))
    Learns weight (w) and bias (b) via gradient descent.
    Accepts interactive user input for training data, labels, and test values.
"""

import math

def parse_float_list(prompt_text, default_list):
    default_str = ", ".join(str(v) for v in default_list)
    raw = input(f"{prompt_text} [default: {default_str}]: ").strip()
    if not raw:
        return default_list
    try:
        parts = raw.replace(",", " ").split()
        return [float(p) for p in parts]
    except ValueError:
        print("  Invalid format. Using default values.")
        return default_list

def sigmoid(z):
    z = max(-500.0, min(500.0, z))
    return 1.0 / (1.0 + math.exp(-z))

def main():
    print("=" * 60)
    print("               TWO-CLASS PROBABILITY MODEL")
    print("=" * 60)

    print("--- MODEL INPUTS ---")
    X = parse_float_list("Observed measurements (for example, study hours)", [1, 2, 3, 7, 8, 9])
    raw_Y = parse_float_list("Matching class codes (0 or 1)", [0, 0, 0, 1, 1, 1])
    Y = [int(y) for y in raw_Y]

    if len(X) != len(Y) or len(X) < 2 or not all(y in (0, 1) for y in Y):
        print("Measurements and labels must align, and labels must be binary.")
        print("The example dataset will be restored.")
        X = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0]
        Y = [0, 0, 0, 1, 1, 1]

    test_points = parse_float_list("\nMeasurements to score", [2.5, 5.0, 8.0])

    raw_lr = input("Step size for training [0.1]: ").strip()
    learning_rate = float(raw_lr) if raw_lr else 0.1

    raw_epochs = input("Training passes [2000]: ").strip()
    epochs = int(raw_epochs) if raw_epochs else 2000

    w = 0.0
    b = 0.0

    print("\n" + "-" * 60)
    print("REFERENCE EXAMPLES")
    for xi, yi in zip(X, Y):
        print(f"  measurement {xi}  =>  class {yi}")

    # Gradient Descent
    for epoch in range(epochs):
        dw = 0.0
        db = 0.0

        for i in range(len(X)):
            z = w * X[i] + b
            pred = sigmoid(z)
            error = pred - Y[i]

            dw += error * X[i]
            db += error

        w -= learning_rate * (dw / len(X))
        b -= learning_rate * (db / len(X))

    print(f"\nLearned coefficients: weight={w:.4f}, offset={b:.4f}")

    # Predictions on test points
    print("\nSCORED MEASUREMENTS")
    print(f"{'Measurement':<15} {'Chance of class 1':<25} {'Assigned class':<15}")
    print("-" * 60)
    for tx in test_points:
        prob = sigmoid(w * tx + b)
        pred_class = 1 if prob >= 0.5 else 0
        print(f"{tx:<15} {prob:<25.4f} {'Class ' + str(pred_class):<15}")
    print("=" * 60)

if __name__ == "__main__":
    main()
