"""Multiple Linear Regression (Batch Gradient Descent) - From Scratch."""
import math


def read_floats(prompt, count):
    while True:
        try:
            vals = [float(x) for x in input(prompt).replace(",", " ").split()]
            if len(vals) != count:
                print(f"  Expected {count} numbers.")
                continue
            return vals
        except ValueError:
            print("  Invalid numbers. Try again.")


def main():
    print("=== Multiple Linear Regression (Gradient Descent) ===")
    n = max(2, int(input("Number of records: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} name [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]
    target = input("Target name [Y]: ").strip() or "Y"

    X, y = [], []
    for i in range(n):
        row = read_floats(f"  Record {i + 1} ({', '.join(names)}, {target}): ", d + 1)
        X.append(row[:-1])
        y.append(row[-1])

    lr = float(input("Learning rate [0.1]: ") or 0.1)
    epochs = int(input("Epochs [500]: ") or 500)

    # Standardize features so gradient descent converges for any scale
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = [max(1e-12, math.sqrt(sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n)) for j in range(d)]
    Xs = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]

    w = [0.0] * d
    b = 0.0
    for ep in range(1, epochs + 1):
        gw, gb, mse = [0.0] * d, 0.0, 0.0
        for i in range(n):
            err = (b + sum(w[j] * Xs[i][j] for j in range(d))) - y[i]
            mse += err * err
            gb += err
            for j in range(d):
                gw[j] += err * Xs[i][j]
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * (gw[j] / n)
        if ep == 1 or ep % max(1, epochs // 5) == 0:
            print(f"  Epoch {ep:<4d} | MSE = {mse / n:.4f}")

    # Convert back to original feature scale
    orig_w = [w[j] / stds[j] for j in range(d)]
    orig_b = b - sum(w[j] * means[j] / stds[j] for j in range(d))

    terms = " + ".join(f"{orig_w[j]:.4f}*{names[j]}" for j in range(d))
    print(f"\nEquation: {target} = {orig_b:.4f} + {terms}")

    sample = read_floats(f"\nEnter new sample ({', '.join(names)}): ", d)
    pred = orig_b + sum(orig_w[j] * sample[j] for j in range(d))
    print(f"Predicted {target} = {pred:.4f}")


if __name__ == "__main__":
    main()
