"""
K-Means Clustering - Implemented From Scratch.

Partitions multi-dimensional data points into K clusters by iteratively:
1. Assigning each point to its nearest centroid (Euclidean distance).
2. Recomputing centroids as the mean of assigned points.
Handles empty clusters safely by relocating an empty centroid to the farthest point.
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


def compute_mean_point(points, n_features):
    """Compute component-wise centroid of a non-empty list of points."""
    count = len(points)
    return [sum(p[j] for p in points) / count for j in range(n_features)]


def kmeans_cluster(points, k, max_iters=50):
    """Run K-Means clustering and return centroids, assignments, and inertia."""
    n = len(points)
    n_features = len(points[0])

    # Initialize centroids deterministically using the first K distinct points (or first K)
    centroids = [p[:] for p in points[:k]]
    print("\nInitial Centroids:")
    for c_idx, c in enumerate(centroids, start=1):
        print(f"  Centroid {c_idx}: {[round(v, 4) for v in c]}")

    assignments = [-1] * n
    for iteration in range(1, max_iters + 1):
        new_assignments = []
        point_dists = []

        # Step 1: Assignment step
        for p in points:
            dists = [euclidean_distance(p, c) for c in centroids]
            nearest = min(range(k), key=lambda idx: dists[idx])
            new_assignments.append(nearest)
            point_dists.append(dists)

        print(f"\n--- Iteration {iteration} ---")
        for i, (p, dists, cid) in enumerate(zip(points, point_dists, new_assignments), start=1):
            d_str = ", ".join(f"C{j + 1}={d:.3f}" for j, d in enumerate(dists))
            print(f"  Point {i} {p}: [{d_str}] -> Cluster {cid + 1}")

        # Step 2: Update centroids (with empty-cluster recovery)
        new_centroids = []
        for c_idx in range(k):
            cluster_pts = [points[i] for i in range(n) if new_assignments[i] == c_idx]
            if not cluster_pts:
                # Empty cluster: pick point farthest from its assigned centroid
                farthest_idx = max(
                    range(n),
                    key=lambda idx: point_dists[idx][new_assignments[idx]],
                )
                new_centroids.append(points[farthest_idx][:])
                print(f"  [Notice] Cluster {c_idx + 1} was empty; reinitialized to Point {farthest_idx + 1}.")
            else:
                new_centroids.append(compute_mean_point(cluster_pts, n_features))

        print("Updated Centroids:")
        for c_idx, c in enumerate(new_centroids, start=1):
            print(f"  Centroid {c_idx}: {[round(v, 4) for v in c]}")

        converged = (new_assignments == assignments) and all(
            euclidean_distance(centroids[j], new_centroids[j]) < 1e-9
            for j in range(k)
        )
        assignments = new_assignments
        centroids = new_centroids

        if converged:
            print(f"\nConverged at Iteration {iteration}.")
            break

    # Compute Within-Cluster Sum of Squares (Inertia)
    inertia = sum(
        euclidean_distance(points[i], centroids[assignments[i]]) ** 2
        for i in range(n)
    )
    return centroids, assignments, inertia


def main():
    print("=" * 68)
    print("             K-MEANS CLUSTERING (FROM SCRATCH)")
    print("=" * 68)

    n_points = get_positive_int("Enter number of data points: ", min_value=2)
    n_features = get_positive_int("Enter number of features (dimensions): ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} [default: X{j + 1}]: ").strip()
        feature_names.append(name if name else f"X{j + 1}")

    points = []
    print(f"\nEnter {n_points} data points ({', '.join(feature_names)}):")
    for i in range(n_points):
        points.append(get_point(f"  Point {i + 1}: ", n_features))

    k = get_positive_int(
        f"\nEnter number of clusters K (1 to {n_points}): ",
        min_value=1,
        max_value=n_points,
    )

    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print(f"{'ID':<6}" + "  ".join(f"{name:>12}" for name in feature_names))
    for i, pt in enumerate(points, start=1):
        print(f"{i:<6}" + "  ".join(f"{v:12.3f}" for v in pt))

    print("\n" + "-" * 68)
    print("ITERATION-WISE K-MEANS CLUSTERING")
    print("-" * 68)
    centroids, assignments, inertia = kmeans_cluster(points, k)

    print("\n" + "-" * 68)
    print("FINAL CLUSTERING RESULTS")
    print("-" * 68)
    for c_idx in range(k):
        members = [i + 1 for i, cid in enumerate(assignments) if cid == c_idx]
        member_pts = [points[i] for i, cid in enumerate(assignments) if cid == c_idx]
        print(f"Cluster {c_idx + 1} (Centroid = {[round(v, 4) for v in centroids[c_idx]]}):")
        print(f"  Point IDs : {members}")
        print(f"  Points    : {member_pts}")
    print(f"\nTotal Within-Cluster Sum of Squares (WCSS / Inertia): {inertia:.4f}")


if __name__ == "__main__":
    main()
