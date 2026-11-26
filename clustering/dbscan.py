"""
DBSCAN Clustering (Density-Based Spatial Clustering) - Implemented From Scratch.

Classifies points into Core, Border, and Noise using Epsilon (radius) and
MinPts (minimum points in epsilon-neighborhood, including the point itself).
"""

import math
from collections import deque


def get_positive_int(prompt, min_value=1):
    """Prompt until the user enters an integer >= min_value."""
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
            if val < min_value:
                print(f"  Please enter an integer >= {min_value}.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid integer.")


def get_positive_float(prompt):
    """Prompt until the user enters a positive finite float."""
    while True:
        raw = input(prompt).strip()
        try:
            val = float(raw)
            if not math.isfinite(val) or val <= 0:
                print("  Please enter a positive finite number.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid number.")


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


def region_query(points, point_idx, eps):
    """Return indices of all points within distance <= eps of point_idx."""
    neighbors = []
    target = points[point_idx]
    for idx, pt in enumerate(points):
        if euclidean_distance(target, pt) <= eps + 1e-12:
            neighbors.append(idx)
    return neighbors


def run_dbscan(points, eps, min_pts):
    """Execute DBSCAN and return cluster labels (-1 = Noise) and neighborhood info."""
    n = len(points)
    labels = [None] * n  # None = unvisited, -1 = noise, 1..C = cluster ID
    neighborhoods = [region_query(points, i, eps) for i in range(n)]
    core_flags = [len(nb) >= min_pts for nb in neighborhoods]

    cluster_id = 0
    for i in range(n):
        if labels[i] is not None:
            continue

        if not core_flags[i]:
            labels[i] = -1
            continue

        cluster_id += 1
        labels[i] = cluster_id
        queue = deque(neighborhoods[i])

        while queue:
            nb_idx = queue.popleft()
            if labels[nb_idx] == -1:
                # Border point previously marked noise becomes part of this cluster
                labels[nb_idx] = cluster_id
            elif labels[nb_idx] is None:
                labels[nb_idx] = cluster_id
                if core_flags[nb_idx]:
                    for next_nb in neighborhoods[nb_idx]:
                        if labels[next_nb] is None or labels[next_nb] == -1:
                            queue.append(next_nb)

    return labels, neighborhoods, core_flags


def main():
    print("=" * 68)
    print("             DBSCAN CLUSTERING (FROM SCRATCH)")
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

    eps = get_positive_float("\nEnter Epsilon radius (eps > 0): ")
    min_pts = get_positive_int("Enter MinPts (>= 1): ", min_value=1)

    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print(f"{'ID':<6}" + "  ".join(f"{name:>12}" for name in feature_names))
    for i, pt in enumerate(points, start=1):
        print(f"{i:<6}" + "  ".join(f"{v:12.3f}" for v in pt))

    labels, neighborhoods, core_flags = run_dbscan(points, eps, min_pts)

    print("\n" + "-" * 68)
    print(f"NEIGHBORHOOD ANALYSIS (eps = {eps}, MinPts = {min_pts})")
    print("-" * 68)
    print(f"{'Point':<8}{'Role':<10}{'Cluster':<10}{'Epsilon-Neighbors (IDs)'}")
    for i in range(n_points):
        if core_flags[i]:
            role = "Core"
        elif labels[i] != -1:
            role = "Border"
        else:
            role = "Noise"
        c_str = "Noise" if labels[i] == -1 else f"C{labels[i]}"
        nb_ids = [idx + 1 for idx in neighborhoods[i]]
        print(f"P{i + 1:<7}{role:<10}{c_str:<10}{nb_ids}")

    print("\n" + "-" * 68)
    print("FINAL DBSCAN CLUSTERS")
    print("-" * 68)
    cluster_ids = sorted(set(lbl for lbl in labels if lbl != -1))
    if not cluster_ids:
        print("No dense clusters formed; all points are Noise.")
    else:
        for cid in cluster_ids:
            members = [i + 1 for i, lbl in enumerate(labels) if lbl == cid]
            print(f"Cluster {cid}: Point IDs = {members}")

    noise_pts = [i + 1 for i, lbl in enumerate(labels) if lbl == -1]
    print(f"Noise Points: {noise_pts if noise_pts else 'None'}")


if __name__ == "__main__":
    main()
