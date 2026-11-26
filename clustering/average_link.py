"""
Agglomerative Hierarchical Clustering (Average Linkage / UPGMA) - From Scratch.

Starts with each data point as its own cluster and repeatedly merges the two
clusters with the smallest average pairwise distance between all cross-cluster
pairs until the desired number of clusters K is reached.
"""

import math


def get_positive_int(prompt, min_value=1, max_value=None):
    """Prompt until the user enters an integer within bounds."""
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
            if val < min_value or (max_value is not None and val > max_value):
                bound = f"between {min_value} and {max_value}" if max_value else f">= {min_value}"
                print(f"  Please enter an integer {bound}.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid integer.")


def get_point(prompt, n_features):
    """Prompt for n_features numeric coordinates."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != n_features:
            print(f"  Expected {n_features} coordinates, got {len(parts)}. Try again.")
            continue
        try:
            coords = [float(p) for p in parts]
            if not all(math.isfinite(c) for c in coords):
                print("  Coordinates must be finite numbers.")
                continue
            return coords
        except ValueError:
            print("  Invalid number format.")


def euclidean_distance(a, b):
    """Compute Euclidean distance manually."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def average_linkage_distance(cluster_a, cluster_b, dist_matrix):
    """D_avg(A, B) = (1 / (|A| * |B|)) * sum_{i in A, j in B} d(i, j)."""
    total = 0.0
    for i in cluster_a:
        for j in cluster_b:
            total += dist_matrix[i][j]
    return total / (len(cluster_a) * len(cluster_b))


def run_average_linkage(points, target_k):
    """Perform agglomerative clustering with Average Linkage down to target_k."""
    n = len(points)
    dist_matrix = [
        [euclidean_distance(points[i], points[j]) for j in range(n)]
        for i in range(n)
    ]

    print("\nInitial Pairwise Euclidean Distance Matrix:")
    header = "      " + "  ".join(f"{'P' + str(j + 1):>7}" for j in range(n))
    print(header)
    for i in range(n):
        row_str = "  ".join(f"{dist_matrix[i][j]:7.3f}" for j in range(n))
        print(f"P{i + 1:<4} {row_str}")

    clusters = [[i] for i in range(n)]
    step = 0
    print("\nMerge Steps:")
    while len(clusters) > target_k:
        step += 1
        best_dist = float("inf")
        best_pair = (0, 1)

        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = average_linkage_distance(clusters[i], clusters[j], dist_matrix)
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)

        idx_a, idx_b = best_pair
        merged = sorted(clusters[idx_a] + clusters[idx_b])
        name_a = [p + 1 for p in clusters[idx_a]]
        name_b = [p + 1 for p in clusters[idx_b]]

        clusters.pop(idx_b)
        clusters.pop(idx_a)
        clusters.append(merged)

        print(
            f"  Step {step}: Merged {name_a} and {name_b} "
            f"(Average-Link Distance = {best_dist:.4f}) -> {len(clusters)} clusters"
        )

    return clusters


def main():
    print("=" * 68)
    print("    HIERARCHICAL CLUSTERING - AVERAGE LINKAGE (FROM SCRATCH)")
    print("=" * 68)

    n_points = get_positive_int("Enter number of data points: ", min_value=2)
    n_features = get_positive_int("Enter number of features: ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} [default: X{j + 1}]: ").strip()
        feature_names.append(name if name else f"X{j + 1}")

    points = []
    print(f"\nEnter {n_points} data points ({', '.join(feature_names)}):")
    for i in range(n_points):
        points.append(get_point(f"  Point {i + 1}: ", n_features))

    target_k = get_positive_int(
        f"\nEnter desired number of clusters K (1 to {n_points}): ",
        min_value=1,
        max_value=n_points,
    )

    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print(f"{'ID':<6}" + "  ".join(f"{name:>12}" for name in feature_names))
    for i, pt in enumerate(points, start=1):
        print(f"{i:<6}" + "  ".join(f"{v:12.3f}" for v in pt))

    clusters = run_average_linkage(points, target_k)

    print("\n" + "-" * 68)
    print(f"FINAL {target_k} CLUSTERS (AVERAGE LINKAGE)")
    print("-" * 68)
    for c_num, members in enumerate(clusters, start=1):
        ids = [m + 1 for m in members]
        pts = [points[m] for m in members]
        print(f"Cluster {c_num}: Point IDs = {ids} | Points = {pts}")


if __name__ == "__main__":
    main()
