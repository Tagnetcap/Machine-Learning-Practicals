"""K-Means Clustering - From Scratch."""
import math


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    print("K-MEANS  |  GROUPING BY NEAREST CENTER")
    n = max(2, int(input("How many observations? ")))
    d = max(1, int(input("Dimensions per observation? ")))
    names = [input(f"  Name dimension {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Observation {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    k = max(1, min(n, int(input(f"How many groups should be formed? (1-{n}): "))))

    centroids = [p[:] for p in points[:k]]
    assign = [-1] * n

    for it in range(1, 51):
        new_assign = [min(range(k), key=lambda c: dist(p, centroids[c])) for p in points]
        new_centroids = []
        for c in range(k):
            grp = [points[i] for i in range(n) if new_assign[i] == c]
            if not grp:
                far = max(range(n), key=lambda i: dist(points[i], centroids[new_assign[i]]))
                new_centroids.append(points[far][:])
            else:
                new_centroids.append([sum(p[j] for p in grp) / len(grp) for j in range(d)])

        print(f"Round {it:02} | updated centers: {[[round(v, 3) for v in c] for c in new_centroids]}")
        if new_assign == assign and all(dist(centroids[c], new_centroids[c]) < 1e-9 for c in range(k)):
            print(f"Centers settled after round {it}.")
            centroids, assign = new_centroids, new_assign
            break
        centroids, assign = new_centroids, new_assign

    wcss = sum(dist(points[i], centroids[assign[i]]) ** 2 for i in range(n))
    print("\nGROUP ASSIGNMENTS")
    for c in range(k):
        members = [i + 1 for i in range(n) if assign[i] == c]
        print(f"  Group {c + 1} | center {[round(v, 3) for v in centroids[c]]} | observations {members}")
    print(f"Within-group squared distance: {wcss:.4f}")


if __name__ == "__main__":
    main()
