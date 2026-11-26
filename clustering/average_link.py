"""Hierarchical Clustering (Average Linkage) - From Scratch."""
import math


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    print("=== Hierarchical Clustering: Average Linkage ===")
    n = max(2, int(input("Number of points: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Point {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    target_k = max(1, min(n, int(input(f"Target clusters K (1 to {n}): "))))

    dmat = [[dist(points[i], points[j]) for j in range(n)] for i in range(n)]
    clusters = [[i] for i in range(n)]

    step = 0
    while len(clusters) > target_k:
        step += 1
        best_d, pair = float("inf"), (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                link_d = sum(dmat[a][b] for a in clusters[i] for b in clusters[j]) / (len(clusters[i]) * len(clusters[j]))
                if link_d < best_d:
                    best_d, pair = link_d, (i, j)
        a, b = pair
        merged = sorted(clusters[a] + clusters[b])
        print(f"Step {step}: Merge {[x + 1 for x in clusters[a]]} & {[x + 1 for x in clusters[b]]} (dist = {best_d:.4f})")
        clusters.pop(b)
        clusters.pop(a)
        clusters.append(merged)

    print(f"\nFinal {target_k} Clusters:")
    for idx, c in enumerate(clusters, start=1):
        print(f"  Cluster {idx}: Points {[x + 1 for x in c]}")


if __name__ == "__main__":
    main()
