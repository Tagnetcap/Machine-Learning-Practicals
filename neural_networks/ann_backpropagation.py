"""
Artificial Neural Network (Multi-Layer Perceptron with Backpropagation) - From Scratch.

Implements a 2-layer feed-forward neural network (Input -> Hidden -> Output)
using Sigmoid activation, Mean Squared Error (MSE) loss, and Backpropagation
with gradient descent. Supports user-defined training datasets, network size,
and optional custom initial weights/biases.
"""

import math
import random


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


def get_floats_row(prompt, count):
    """Prompt for exact count of finite floats."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != count:
            print(f"  Expected {count} values, got {len(parts)}. Try again.")
            continue
        try:
            vals = [float(p) for p in parts]
            if not all(math.isfinite(v) for v in vals):
                print("  All values must be finite numbers.")
                continue
            return vals
        except ValueError:
            print("  Invalid number format.")


def sigmoid(z):
    """Numerically stable sigmoid activation."""
    z_c = max(-500.0, min(500.0, z))
    return 1.0 / (1.0 + math.exp(-z_c))


def sigmoid_derivative_from_output(a):
    """Derivative sigma'(z) expressed in terms of activation a = sigma(z)."""
    return a * (1.0 - a)


def forward_pass(x, w_ih, b_h, w_ho, b_o):
    """Compute hidden and output layer activations for one sample."""
    n_hidden = len(b_h)
    n_inputs = len(x)

    hidden_out = []
    for h in range(n_hidden):
        z_h = b_h[h] + sum(w_ih[i][h] * x[i] for i in range(n_inputs))
        hidden_out.append(sigmoid(z_h))

    z_o = b_o + sum(w_ho[h] * hidden_out[h] for h in range(n_hidden))
    y_hat = sigmoid(z_o)
    return hidden_out, y_hat


def train_ann(X, y, n_hidden, learning_rate, epochs, w_ih, b_h, w_ho, b_o):
    """Train the 2-layer MLP using sample-by-sample backpropagation."""
    n_samples = len(X)
    n_inputs = len(X[0])
    history = []
    log_every = max(1, epochs // 10)

    for epoch in range(1, epochs + 1):
        total_mse = 0.0

        for s in range(n_samples):
            x_s = X[s]
            target = y[s]

            # 1. Forward pass
            hidden_out, y_hat = forward_pass(x_s, w_ih, b_h, w_ho, b_o)
            error = y_hat - target
            total_mse += 0.5 * (error * error)

            # 2. Output layer delta
            delta_out = error * sigmoid_derivative_from_output(y_hat)

            # 3. Hidden layer deltas
            delta_hidden = [
                (delta_out * w_ho[h]) * sigmoid_derivative_from_output(hidden_out[h])
                for h in range(n_hidden)
            ]

            # 4. Update hidden -> output weights and bias
            for h in range(n_hidden):
                w_ho[h] -= learning_rate * delta_out * hidden_out[h]
            b_o -= learning_rate * delta_out

            # 5. Update input -> hidden weights and biases
            for i in range(n_inputs):
                for h in range(n_hidden):
                    w_ih[i][h] -= learning_rate * delta_hidden[h] * x_s[i]
            for h in range(n_hidden):
                b_h[h] -= learning_rate * delta_hidden[h]

        avg_loss = total_mse / n_samples
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            history.append((epoch, avg_loss))

    return w_ih, b_h, w_ho, b_o, history


def main():
    print("=" * 70)
    print("   ARTIFICIAL NEURAL NETWORK (BACKPROPAGATION - FROM SCRATCH)")
    print("=" * 70)

    random.seed(42)

    n_samples = get_positive_int("Enter number of training records: ", min_value=1)
    n_inputs = get_positive_int("Enter number of input features: ", min_value=1)

    feature_names = []
    print("\nEnter input feature names:")
    for j in range(n_inputs):
        name = input(f"  Feature {j + 1} [default: X{j + 1}]: ").strip()
        feature_names.append(name if name else f"X{j + 1}")
    target_name = input("Enter target name (0 to 1) [default: Target]: ").strip() or "Target"

    X = []
    y = []
    print(f"\nEnter {n_samples} records ({', '.join(feature_names)}, {target_name}):")
    for i in range(n_samples):
        vals = get_floats_row(f"  Record {i + 1}: ", n_inputs + 1)
        X.append(vals[:-1])
        y.append(vals[-1])

    n_hidden = get_positive_int("\nEnter number of hidden neurons (e.g., 2): ", min_value=1)
    learning_rate = get_positive_float("Enter learning rate (e.g., 0.5): ")
    epochs = get_positive_int("Enter number of training epochs (e.g., 5000): ", min_value=1)

    custom_w = input("Enter custom initial weights/biases? (y/n) [default: n]: ").strip().lower()
    if custom_w == "y":
        print(f"\nEnter {n_inputs * n_hidden} input->hidden weights:")
        flat_ih = get_floats_row("  Weights: ", n_inputs * n_hidden)
        w_ih = [flat_ih[i * n_hidden:(i + 1) * n_hidden] for i in range(n_inputs)]
        b_h = get_floats_row(f"Enter {n_hidden} hidden biases: ", n_hidden)
        w_ho = get_floats_row(f"Enter {n_hidden} hidden->output weights: ", n_hidden)
        b_o = get_floats_row("Enter 1 output bias: ", 1)[0]
    else:
        w_ih = [[random.uniform(-1.0, 1.0) for _ in range(n_hidden)] for _ in range(n_inputs)]
        b_h = [random.uniform(-0.5, 0.5) for _ in range(n_hidden)]
        w_ho = [random.uniform(-1.0, 1.0) for _ in range(n_hidden)]
        b_o = random.uniform(-0.5, 0.5)

    print("\n" + "-" * 70)
    print("INITIAL WEIGHTS & BIASES")
    print("-" * 70)
    print(f"Input -> Hidden Weights : {[[round(v, 4) for v in row] for row in w_ih]}")
    print(f"Hidden Biases           : {[round(v, 4) for v in b_h]}")
    print(f"Hidden -> Output Weights: {[round(v, 4) for v in w_ho]}")
    print(f"Output Bias             : {b_o:.4f}")

    w_ih, b_h, w_ho, b_o, history = train_ann(
        X, y, n_hidden, learning_rate, epochs, w_ih, b_h, w_ho, b_o
    )

    print("\n" + "-" * 70)
    print("TRAINING LOSS PROGRESSION")
    print("-" * 70)
    for ep, loss in history:
        print(f"  Epoch {ep:<6d} -> Mean Loss: {loss:.6f}")

    print("\n" + "-" * 70)
    print("FINAL LEARNED WEIGHTS & BIASES")
    print("-" * 70)
    print(f"Input -> Hidden Weights : {[[round(v, 4) for v in row] for row in w_ih]}")
    print(f"Hidden Biases           : {[round(v, 4) for v in b_h]}")
    print(f"Hidden -> Output Weights: {[round(v, 4) for v in w_ho]}")
    print(f"Output Bias             : {b_o:.4f}")

    print("\nTraining Set Predictions:")
    print(f"{'Inputs':<24} {'Target':>10} {'Predicted':>12} {'Rounded':>10}")
    for x_s, target in zip(X, y):
        _, y_hat = forward_pass(x_s, w_ih, b_h, w_ho, b_o)
        rounded = 1 if y_hat >= 0.5 else 0
        print(f"{str(x_s):<24} {target:10.4f} {y_hat:12.6f} {rounded:>10}")

    # Interactive prediction
    print("\n" + "-" * 70)
    print("PREDICT NEW SAMPLE")
    print("-" * 70)
    while True:
        sample = get_floats_row(
            f"Enter new input ({', '.join(feature_names)}): ", n_inputs
        )
        hidden_out, y_hat = forward_pass(sample, w_ih, b_h, w_ho, b_o)
        print(f"Hidden Layer Activations : {[round(h, 4) for h in hidden_out]}")
        print(f"Output Activation        : {y_hat:.6f}")
        print(f"Predicted Binary Class   : {1 if y_hat >= 0.5 else 0}")
        if input("\nPredict another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
