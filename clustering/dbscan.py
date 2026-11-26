"""DBSCAN Clustering - From Scratch."""
import math
from collections import deque


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    print("DENSITY SCAN  |  CORE, EDGE & OUTLIER REVIEW")
    n = max(2, int(input("How many observations should be scanned? ")))
    d = max(1, int(input("Dimensions recorded per observation? ")))
    names = [input(f"  Dimension {j + 1} label [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Record {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    eps = max(1e-9, float(input("Neighborhood radius (epsilon): ")))
    min_pts = max(1, int(input("Minimum neighbors for a core point: ")))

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

    print("\nNEIGHBORHOOD AUDIT")
    for i in range(n):
        role = "Core" if is_core[i] else ("Border" if labels[i] != -1 else "Noise")
        print(f"  Record {i + 1}: {role:<6} | group {'Outlier' if labels[i] == -1 else labels[i]} | nearby {[x + 1 for x in neighbors[i]]}")

    print("\nDENSITY GROUPS")
    for c in sorted(set(l for l in labels if l != -1)):
        print(f"  Group {c}: records {[i + 1 for i, l in enumerate(labels) if l == c]}")
    print(f"  Unassigned outliers: {[i + 1 for i, l in enumerate(labels) if l == -1]}")


if __name__ == "__main__":
    main()
