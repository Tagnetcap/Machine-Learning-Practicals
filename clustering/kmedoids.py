"""
K-Medoids Clustering (PAM Algorithm) - Implemented From Scratch.

Unlike K-Means, K-Medoids restricts cluster centers to actual data points
(medoids), making it more robust to outliers. Uses Euclidean distance and
iteratively swaps medoids with non-medoid points to minimize total cost.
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
    """Compute Euclidean distance between two points."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def assign_and_compute_cost(dist_matrix, medoid_indices):
    """Assign each point to nearest medoid and return (assignments, total_cost)."""
    n = len(dist_matrix)
    assignments = []
    total_cost = 0.0
    for i in range(n):
        best_m = min(medoid_indices, key=lambda m: dist_matrix[i][m])
        assignments.append(best_m)
        total_cost += dist_matrix[i][best_m]
    return assignments, total_cost


def kmedoids_pam(points, k, max_iters=50):
    """Run PAM K-Medoids clustering and log iteration-wise medoid swaps."""
    n = len(points)
    dist_matrix = [
        [euclidean_distance(points[i], points[j]) for j in range(n)]
        for i in range(n)
    ]

    # Initialize medoids to the first K points
    medoids = list(range(k))
    assignments, current_cost = assign_and_compute_cost(dist_matrix, medoids)
    print(f"Initial Medoids (Point IDs): {[m + 1 for m in medoids]} | Total Cost = {current_cost:.4f}")

    for iteration in range(1, max_iters + 1):
        best_medoids = None
        best_cost = current_cost
        swap_info = None

        non_medoids = [i for i in range(n) if i not in medoids]
        for m_pos in range(k):
            for candidate in non_medoids:
                trial_medoids = medoids[:]
                trial_medoids[m_pos] = candidate
                _, trial_cost = assign_and_compute_cost(dist_matrix, trial_medoids)
                if trial_cost < best_cost - 1e-9:
                    best_cost = trial_cost
                    best_medoids = trial_medoids
                    swap_info = (medoids[m_pos] + 1, candidate + 1)

        if best_medoids is None:
            print(f"\nNo improving swap found at Iteration {iteration}. Converged.")
            break

        medoids = best_medoids
        current_cost = best_cost
        assignments, current_cost = assign_and_compute_cost(dist_matrix, medoids)
        print(
            f"Iteration {iteration}: Swapped Medoid P{swap_info[0]} -> P{swap_info[1]} | "
            f"Medoids = {[m + 1 for m in medoids]} | Total Cost = {current_cost:.4f}"
        )

    return medoids, assignments, current_cost


def main():
    print("=" * 68)
    print("             K-MEDOIDS CLUSTERING (PAM - FROM SCRATCH)")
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
    print("PAM MEDOID OPTIMIZATION")
    print("-" * 68)
    medoids, assignments, final_cost = kmedoids_pam(points, k)

    print("\n" + "-" * 68)
    print("FINAL K-MEDOIDS CLUSTERS")
    print("-" * 68)
    for idx, m in enumerate(medoids, start=1):
        members = [i + 1 for i, assigned_m in enumerate(assignments) if assigned_m == m]
        print(f"Cluster {idx} (Medoid = Point {m + 1}: {points[m]}):")
        print(f"  Assigned Point IDs: {members}")
    print(f"\nFinal Total Absolute Cost: {final_cost:.4f}")


if __name__ == "__main__":
    main()
