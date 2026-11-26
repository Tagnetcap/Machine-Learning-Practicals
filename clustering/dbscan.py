"""DBSCAN Clustering - From Scratch."""
import math
from collections import deque


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    print("=== DBSCAN Clustering ===")
    n = max(2, int(input("Number of points: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Point {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    eps = max(1e-9, float(input("Epsilon radius (eps): ")))
    min_pts = max(1, int(input("MinPts: ")))

    neighbors = [[j for j in range(n) if dist(points[i], points[j]) <= eps + 1e-12] for i in range(n)]
    is_core = [len(nb) >= min_pts for nb in neighbors]
    labels = [None] * n
    cid = 0

    for i in range(n):
        if labels[i] is not None:
            continue
        if not is_core[i]:
            labels[i] = -1
            continue
        cid += 1
        labels[i] = cid
        q = deque(neighbors[i])
        while q:
            nb = q.popleft()
            if labels[nb] == -1:
                labels[nb] = cid
            elif labels[nb] is None:
                labels[nb] = cid
                if is_core[nb]:
                    q.extend(x for x in neighbors[nb] if labels[x] in (None, -1))

    print("\nPoint Classification:")
    for i in range(n):
        role = "Core" if is_core[i] else ("Border" if labels[i] != -1 else "Noise")
        print(f"  P{i + 1}: {role:<6} | Cluster = {'Noise' if labels[i] == -1 else labels[i]} | Neighbors = {[x + 1 for x in neighbors[i]]}")

    print("\nFinal Clusters:")
    for c in sorted(set(l for l in labels if l != -1)):
        print(f"  Cluster {c}: Points {[i + 1 for i, l in enumerate(labels) if l == c]}")
    print(f"  Noise Points: {[i + 1 for i, l in enumerate(labels) if l == -1]}")


if __name__ == "__main__":
    main()
