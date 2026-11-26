"""
K-Nearest Neighbors (KNN) Classifier - Implemented From Scratch.

Computes Euclidean distances manually between a query sample and all training
records, selects the K closest neighbors, and classifies by majority vote
(breaking ties using the smallest sum of neighbor distances).
"""

import math
from collections import Counter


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


def get_record(prompt, n_features, expect_label=True):
    """Prompt for n_features numeric values (and optional class label at end)."""
    expected = n_features + (1 if expect_label else 0)
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != expected:
            print(f"  Expected {expected} values, got {len(parts)}. Try again.")
            continue
        try:
            feats = [float(p) for p in parts[:n_features]]
            if not all(math.isfinite(x) for x in feats):
                print("  Feature values must be finite numbers.")
                continue
            if expect_label:
                return feats, parts[-1]
            return feats
        except ValueError:
            print("  Invalid number format in feature values.")


def euclidean_distance(point_a, point_b):
    """Calculate Euclidean distance between two feature vectors manually."""
    sq_sum = 0.0
    for a, b in zip(point_a, point_b):
        diff = a - b
        sq_sum += diff * diff
    return math.sqrt(sq_sum)


def knn_predict(X_train, y_train, query_point, k):
    """
    Find K nearest neighbors to query_point and return:
    (predicted_class, all_distances_sorted, k_neighbors, vote_counts)
    """
    distances = []
    for idx, (x_row, label) in enumerate(zip(X_train, y_train)):
        dist = euclidean_distance(x_row, query_point)
        distances.append((idx + 1, x_row, label, dist))

    distances.sort(key=lambda item: item[3])
    k_neighbors = distances[:k]

    vote_counts = Counter(item[2] for item in k_neighbors)
    # Break ties using smallest total distance among tied classes
    dist_sums = {}
    for _, _, lbl, d in k_neighbors:
        dist_sums[lbl] = dist_sums.get(lbl, 0.0) + d

    predicted_class = sorted(
        vote_counts.keys(),
        key=lambda lbl: (-vote_counts[lbl], dist_sums[lbl], lbl),
    )[0]
    return predicted_class, distances, k_neighbors, dict(vote_counts)


def main():
    print("=" * 68)
    print("       K-NEAREST NEIGHBORS (KNN) CLASSIFIER (FROM SCRATCH)")
    print("=" * 68)

    n_records = get_positive_int("Enter number of records: ", min_value=2)
    n_features = get_positive_int("Enter number of features: ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} [default: F{j + 1}]: ").strip()
        feature_names.append(name if name else f"F{j + 1}")
    target_name = input("Enter target class name [default: Class]: ").strip() or "Class"

    X_train = []
    y_train = []
    print(f"\nEnter {n_records} records ({', '.join(feature_names)}, {target_name}):")
    for i in range(n_records):
        feats, label = get_record(f"  Record {i + 1}: ", n_features, expect_label=True)
        X_train.append(feats)
        y_train.append(label)

    k = get_positive_int(
        f"\nEnter K (number of neighbors, 1 to {n_records}): ",
        min_value=1,
        max_value=n_records,
    )

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print(f"{'ID':<5}" + "  ".join(f"{name:>12}" for name in feature_names + [target_name]))
    for idx, (row, lbl) in enumerate(zip(X_train, y_train), start=1):
        vals_str = "  ".join(f"{v:12.3f}" for v in row)
        print(f"{idx:<5}{vals_str}  {lbl:>12}")

    # Interactive prediction
    print("\n" + "-" * 68)
    print("CLASSIFY NEW SAMPLE")
    print("-" * 68)
    while True:
        query = get_record(
            f"Enter new sample ({', '.join(feature_names)}): ",
            n_features,
            expect_label=False,
        )
        pred, all_dists, k_neighbors, votes = knn_predict(X_train, y_train, query, k)

        print("\nEuclidean Distances (sorted nearest to farthest):")
        print(f"{'ID':<5}{'Features':<28}{'Class':<12}{'Distance':>12}")
        for rec_id, row, lbl, dist in all_dists:
            feat_str = ", ".join(f"{v:.2f}" for v in row)
            print(f"{rec_id:<5}{feat_str:<28}{lbl:<12}{dist:12.4f}")

        print(f"\nTop K={k} Neighbors:")
        for rec_id, row, lbl, dist in k_neighbors:
            print(f"  Record {rec_id}: {row} -> Class = {lbl} (dist = {dist:.4f})")

        print(f"\nVote Counts       : {votes}")
        print(f"Predicted {target_name}: {pred}")

        if input("\nClassify another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
