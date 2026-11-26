"""Artificial Neural Network (2-Layer MLP with Backpropagation) - From Scratch."""
import math
import random


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))


def forward(x, w_ih, b_h, w_ho, b_o):
    h_out = [sigmoid(b_h[h] + sum(w_ih[i][h] * x[i] for i in range(len(x)))) for h in range(len(b_h))]
    y_hat = sigmoid(b_o + sum(w_ho[h] * h_out[h] for h in range(len(b_h))))
    return h_out, y_hat


def main():
    print("=== Artificial Neural Network (Backpropagation) ===")
    random.seed(42)
    n = max(1, int(input("Number of training records: ")))
    d = max(1, int(input("Number of input features: ")))
    names = [input(f"  Feature {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]
    target = input("Target name [Target]: ").strip() or "Target"

    X, y = [], []
    for i in range(n):
        vals = [float(v) for v in input(f"  Record {i + 1} ({', '.join(names)}, {target}): ").replace(",", " ").split()]
        X.append(vals[:d])
        y.append(vals[d])

    n_hid = max(1, int(input("Hidden neurons [2]: ") or 2))
    lr = float(input("Learning rate [0.5]: ") or 0.5)
    epochs = int(input("Epochs [4000]: ") or 4000)

    if input("Custom initial weights/biases? (y/n) [n]: ").strip().lower() == "y":
        flat = [float(v) for v in input(f"  Enter {d * n_hid} input->hidden weights: ").replace(",", " ").split()]
        w_ih = [flat[i * n_hid:(i + 1) * n_hid] for i in range(d)]
        b_h = [float(v) for v in input(f"  Enter {n_hid} hidden biases: ").replace(",", " ").split()]
        w_ho = [float(v) for v in input(f"  Enter {n_hid} hidden->output weights: ").replace(",", " ").split()]
        b_o = float(input("  Enter 1 output bias: "))
    else:
        w_ih = [[random.uniform(-1, 1) for _ in range(n_hid)] for _ in range(d)]
        b_h = [random.uniform(-0.5, 0.5) for _ in range(n_hid)]
        w_ho = [random.uniform(-1, 1) for _ in range(n_hid)]
        b_o = random.uniform(-0.5, 0.5)

    for ep in range(1, epochs + 1):
        loss = 0.0
        for x_s, t in zip(X, y):
            h_out, y_hat = forward(x_s, w_ih, b_h, w_ho, b_o)
            err = y_hat - t
            loss += 0.5 * err * err
            d_out = err * y_hat * (1.0 - y_hat)
            d_hid = [(d_out * w_ho[h]) * h_out[h] * (1.0 - h_out[h]) for h in range(n_hid)]
            for h in range(n_hid):
                w_ho[h] -= lr * d_out * h_out[h]
                b_h[h] -= lr * d_hid[h]
                for i in range(d):
                    w_ih[i][h] -= lr * d_hid[h] * x_s[i]
            b_o -= lr * d_out
        if ep == 1 or ep % max(1, epochs // 5) == 0:
            print(f"  Epoch {ep:<5d} | Loss = {loss / n:.6f}")

    print("\nTraining Predictions:")
    for x_s, t in zip(X, y):
        _, yh = forward(x_s, w_ih, b_h, w_ho, b_o)
        print(f"  Input {x_s} -> Target={t:.2f}, Output={yh:.4f} (Class={1 if yh >= 0.5 else 0})")

    sample = [float(v) for v in input(f"\nEnter new input ({', '.join(names)}): ").replace(",", " ").split()]
    _, yh = forward(sample, w_ih, b_h, w_ho, b_o)
    print(f"Output = {yh:.4f} | Predicted Class = {1 if yh >= 0.5 else 0}")


if __name__ == "__main__":
    main()
