"""Binary Logistic Regression (Sigmoid + Gradient Descent) - From Scratch."""
import math


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))


def main():
    print("=== Binary Logistic Regression ===")
    n = max(2, int(input("Number of records: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]
    target = input("Binary target name [Label]: ").strip() or "Label"

    X, y = [], []
    for i in range(n):
        toks = input(f"  Record {i + 1} ({', '.join(names)}, {target} in {{0,1}}): ").replace(",", " ").split()
        X.append([float(v) for v in toks[:d]])
        y.append(int(toks[d]))

    lr = float(input("Learning rate [0.1]: ") or 0.1)
    epochs = int(input("Epochs [500]: ") or 500)

    # Standardize features for stable convergence
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = [max(1e-12, math.sqrt(sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n)) for j in range(d)]
    Xs = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]

    w, b = [0.0] * d, 0.0
    for ep in range(1, epochs + 1):
        gw, gb, loss = [0.0] * d, 0.0, 0.0
        for i in range(n):
            p = sigmoid(b + sum(w[j] * Xs[i][j] for j in range(d)))
            p_safe = max(1e-12, min(1.0 - 1e-12, p))
            loss -= y[i] * math.log(p_safe) + (1 - y[i]) * math.log(1.0 - p_safe)
            err = p - y[i]
            gb += err
            for j in range(d):
                gw[j] += err * Xs[i][j]
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * (gw[j] / n)
        if ep == 1 or ep % max(1, epochs // 5) == 0:
            print(f"  Epoch {ep:<4d} | BCE Loss = {loss / n:.4f}")

    orig_w = [w[j] / stds[j] for j in range(d)]
    orig_b = b - sum(w[j] * means[j] / stds[j] for j in range(d))
    print(f"\nBias = {orig_b:.4f}, Weights = {[round(v, 4) for v in orig_w]}")

    sample = [float(v) for v in input(f"\nEnter new sample ({', '.join(names)}): ").replace(",", " ").split()]
    z = orig_b + sum(orig_w[j] * sample[j] for j in range(d))
    prob = sigmoid(z)
    print(f"z = {z:.4f} | P(y=1|x) = {prob:.4f} | Predicted {target} = {1 if prob >= 0.5 else 0}")


if __name__ == "__main__":
    main()
