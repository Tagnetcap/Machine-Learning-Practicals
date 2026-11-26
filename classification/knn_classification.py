"""K-Nearest Neighbors (KNN) Classifier - From Scratch."""
import math
from collections import Counter


def euclidean_dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    print("=== K-Nearest Neighbors (KNN) Classifier ===")
    n = max(2, int(input("Number of records: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [F{j + 1}]: ").strip() or f"F{j + 1}" for j in range(d)]
    target = input("Target name [Class]: ").strip() or "Class"

    X, y = [], []
    for i in range(n):
        toks = input(f"  Record {i + 1} ({', '.join(names)}, {target}): ").replace(",", " ").split()
        X.append([float(v) for v in toks[:d]])
        y.append(toks[d])

    k = max(1, min(n, int(input(f"Enter K (1 to {n}): "))))
    query = [float(v) for v in input(f"\nEnter new sample ({', '.join(names)}): ").replace(",", " ").split()]

    dists = sorted([(euclidean_dist(row, query), lbl, idx + 1) for idx, (row, lbl) in enumerate(zip(X, y))])
    print("\nDistances (sorted):")
    for dist, lbl, rid in dists:
        print(f"  Record {rid} ({lbl}): distance = {dist:.4f}")

    neighbors = dists[:k]
    votes = Counter(lbl for _, lbl, _ in neighbors)
    pred = sorted(votes.keys(), key=lambda c: (-votes[c], sum(d for d, l, _ in neighbors if l == c), c))[0]

    print(f"\nTop K={k} Votes: {dict(votes)}")
    print(f"Predicted {target} = {pred}")


if __name__ == "__main__":
    main()
