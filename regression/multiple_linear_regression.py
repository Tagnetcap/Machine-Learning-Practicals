"""
Practical: Multiple Linear Regression using Gradient Descent
Description:
    Models relationship between multiple independent features and target y:
    y = b + w1*x1 + w2*x2 + ... + wn*xn
    Optimizes weights and bias using Batch Gradient Descent.
    Accepts interactive user input for training data, hyperparameters, and prediction.
"""

def main():
    print("=" * 60)
    print("             MULTI-INPUT VALUE ESTIMATOR")
    print("=" * 60)

    # Default dataset
    default_X = [
        [1500.0, 3.0, 2.0],
        [1800.0, 4.0, 3.0],
        [2400.0, 5.0, 2.0],
        [3000.0, 5.0, 4.0],
        [3500.0, 6.0, 3.0]
    ]
    default_y = [300.0, 400.0, 500.0, 650.0, 700.0]
    default_new_x = [2000.0, 4.0, 3.0]

    choice = input("Provide your own observations? (y/n, default n): ").strip().lower()

    if choice == 'y':
        try:
            raw_f = input("How many input measurements per row? [3]: ").strip()
            n_features = int(raw_f) if raw_f else 3

            raw_s = input("How many rows will you provide? [5]: ").strip()
            n_samples = int(raw_s) if raw_s else 5

            X = []
            y = []
            print(f"For each row, enter {n_features} measurements and then its outcome:")

            for i in range(n_samples):
                row_raw = input(f"  Observation {i + 1} >> ").strip().replace(",", " ")
                parts = [float(p) for p in row_raw.split()]
                if len(parts) != n_features + 1:
                    raise ValueError(f"Expected {n_features + 1} values, got {len(parts)}")
                X.append(parts[:n_features])
                y.append(parts[-1])
        except Exception as e:
            print(f"Could not load those rows ({e}); returning to the example data.")
            X = default_X
            y = default_y
            n_features = len(X[0])
            n_samples = len(X)
    else:
        X = default_X
        y = default_y
        n_features = len(X[0])
        n_samples = len(X)

    # Hyperparameters
    raw_lr = input("Training step size [0.0000001]: ").strip()
    learning_rate = float(raw_lr) if raw_lr else 0.0000001

    raw_epochs = input("Number of training passes [10000]: ").strip()
    epochs = int(raw_epochs) if raw_epochs else 10000

    # Prediction point
    default_new_str = ", ".join(str(v) for v in default_new_x[:n_features])
    raw_new_x = input(f"New measurements ({n_features} values) [{default_new_str}]: ").strip()
    if raw_new_x:
        try:
            new_x = [float(p) for p in raw_new_x.replace(",", " ").split()]
            if len(new_x) != n_features:
                print(f"Expected {n_features} numbers; using the suggested measurements.")
                new_x = default_new_x[:n_features]
        except ValueError:
            print("Could not read those numbers; using the suggested measurements.")
            new_x = default_new_x[:n_features]
    else:
        new_x = default_new_x[:n_features]

    print("\n" + "-" * 60)
    print(f"OBSERVATIONS  |  {n_samples} rows, {n_features} measurements")
    for i in range(n_samples):
        print(f"  Row {i + 1}: inputs {X[i]}  |  outcome {y[i]}")

    # Initialize parameters
    weights = [0.0] * n_features
    bias = 0.0

    # Gradient Descent Training
    for epoch in range(epochs):
        dw = [0.0] * n_features
        db = 0.0

        for i in range(n_samples):
            pred = bias + sum(weights[j] * X[i][j] for j in range(n_features))
            error = pred - y[i]

            for j in range(n_features):
                dw[j] += error * X[i][j]
            db += error

        for j in range(n_features):
            weights[j] -= (learning_rate * dw[j]) / n_samples
        bias -= (learning_rate * db) / n_samples

        if epoch % 2000 == 0:
            mse = sum((y[i] - (bias + sum(weights[j] * X[i][j] for j in range(n_features)))) ** 2 for i in range(n_samples)) / n_samples
            print(f"  Pass {epoch:>5}/{epochs} | average squared error: {mse:.4f}")

    print("\nFITTED MODEL")
    for j in range(n_features):
        print(f"  Input {j + 1} influence : {weights[j]:.6f}")
    print(f"  Constant offset       : {bias:.4f}")

    # Make prediction on new data point
    pred_new = bias + sum(weights[j] * new_x[j] for j in range(n_features))

    print("-" * 60)
    print(f"Estimated outcome for {new_x}: {pred_new:.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
