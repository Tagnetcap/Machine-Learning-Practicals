"""Naive Bayes Classifier (Categorical + Gaussian) - From Scratch."""
import math
from collections import Counter


def is_numeric(vals):
    try:
        return all(math.isfinite(float(v)) for v in vals)
    except ValueError:
        return False


def gaussian_pdf(x, mean, var):
    var = max(var, 1e-6)
    return math.exp(-((x - mean) ** 2) / (2.0 * var)) / math.sqrt(2.0 * math.pi * var)


def main():
    print("=== Naive Bayes Classifier ===")
    n = max(2, int(input("Number of records: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [F{j + 1}]: ").strip() or f"F{j + 1}" for j in range(d)]
    target = input("Target name [Class]: ").strip() or "Class"

    rows, labels = [], []
    for i in range(n):
        toks = input(f"  Record {i + 1} ({', '.join(names)}, {target}): ").replace(",", " ").split()
        rows.append(toks[:d])
        labels.append(toks[d])

    num_flags = [is_numeric([r[j] for r in rows]) for j in range(d)]
    classes = sorted(set(labels))
    priors = {c: labels.count(c) / n for c in classes}
    vocab = [len(set(r[j] for r in rows)) for j in range(d)]

    print("\nClass Priors:", {c: round(p, 4) for c, p in priors.items()})
    sample = input(f"\nEnter new sample ({', '.join(names)}): ").replace(",", " ").split()

    scores = {}
    for c in classes:
        c_rows = [rows[i] for i in range(n) if labels[i] == c]
        prob = priors[c]
        for j in range(d):
            if num_flags[j]:
                vals = [float(r[j]) for r in c_rows]
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / len(vals)
                lik = gaussian_pdf(float(sample[j]), mean, var)
            else:
                cnt = sum(1 for r in c_rows if r[j] == sample[j])
                lik = (cnt + 1) / (len(c_rows) + max(1, vocab[j]))
            prob *= lik
        scores[c] = prob

    total = sum(scores.values())
    norm = {c: (scores[c] / total if total > 0 else 1.0 / len(classes)) for c in classes}
    for c in classes:
        print(f"  Class '{c}': Score = {scores[c]:.6f} | Posterior P({c}|X) = {norm[c]:.4f}")

    pred = max(classes, key=lambda c: norm[c])
    print(f"Predicted {target} = {pred}")


if __name__ == "__main__":
    main()
