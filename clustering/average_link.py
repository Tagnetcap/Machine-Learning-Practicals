"""Hierarchical Clustering (Average Linkage) - From Scratch."""
import math


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    print("HIERARCHY MAP  |  AVERAGE-LINK MERGES")
    n = max(2, int(input("Observation count: ")))
    d = max(1, int(input("Measurement dimensions per row: ")))
    names = [input(f"  Dimension {j + 1} label [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Row {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    target_k = max(1, min(n, int(input(f"Stop when this many groups remain (1-{n}): "))))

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
        print(f"Join {step:02}: {[x + 1 for x in clusters[a]]} + {[x + 1 for x in clusters[b]]} | mean gap {best_d:.4f}")
        clusters.pop(b)
        clusters.pop(a)
        clusters.append(merged)

    print(f"\nRESULTING GROUPS ({target_k})")
    for idx, c in enumerate(clusters, start=1):
        print(f"  Branch {idx}: observations {[x + 1 for x in c]}")


if __name__ == "__main__":
    main()
