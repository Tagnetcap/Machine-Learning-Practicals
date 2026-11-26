"""
Random Forest Classifier (Bootstrap Aggregation + Feature Subsampling) - From Scratch.

Builds an ensemble of decision trees using:
1. Bootstrap sampling (sampling with replacement) for each tree.
2. Random feature subset selection at each split (sqrt(num_features)).
3. Majority voting across all trees for final classification.
"""

import math
import random
from collections import Counter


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


def get_tokens(prompt, expected_count):
    """Prompt for space- or comma-separated tokens of exact count."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != expected_count:
            print(f"  Expected {expected_count} values, got {len(parts)}. Try again.")
            continue
        return parts


def is_numeric_column(values):
    """Check whether all values in a column can be parsed as finite floats."""
    try:
        for v in values:
            num = float(v)
            if not math.isfinite(num):
                return False
        return True
    except ValueError:
        return False


def gini_impurity(labels):
    """Compute Gini Impurity: G = 1 - sum(p_k^2)."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def majority_vote(labels):
    """Return most frequent label with deterministic tie-breaking."""
    counts = Counter(labels)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def best_split_random_subset(rows, labels, feature_indices, numeric_flags, max_features):
    """Select a random subset of features and find the split minimizing Gini impurity."""
    n = len(rows)
    k = min(max_features, len(feature_indices))
    candidate_features = random.sample(feature_indices, k)

    best_gini = float("inf")
    best_split = None

    for feat_idx in candidate_features:
        if numeric_flags[feat_idx]:
            vals = sorted(set(float(r[feat_idx]) for r in rows))
            if len(vals) < 2:
                continue
            thresholds = [(vals[i] + vals[i + 1]) / 2.0 for i in range(len(vals) - 1)]
            for thresh in thresholds:
                left = [i for i, r in enumerate(rows) if float(r[feat_idx]) <= thresh]
                right = [i for i, r in enumerate(rows) if float(r[feat_idx]) > thresh]
                if not left or not right:
                    continue
                g = (
                    (len(left) / n) * gini_impurity([labels[i] for i in left])
                    + (len(right) / n) * gini_impurity([labels[i] for i in right])
                )
                if g < best_gini:
                    best_gini = g
                    best_split = ("numeric", feat_idx, thresh, (left, right))
        else:
            groups = {}
            for i, r in enumerate(rows):
                groups.setdefault(r[feat_idx], []).append(i)
            if len(groups) < 2:
                continue
            g = sum(
                (len(idxs) / n) * gini_impurity([labels[i] for i in idxs])
                for idxs in groups.values()
            )
            if g < best_gini:
                best_gini = g
                best_split = ("categorical", feat_idx, None, groups)

    return best_gini, best_split


def build_rf_tree(rows, labels, feature_indices, numeric_flags, max_features, depth=0, max_depth=8):
    """Recursively grow a single tree in the Random Forest."""
    if len(set(labels)) == 1 or depth >= max_depth or len(rows) < 2:
        return {"type": "leaf", "label": majority_vote(labels)}

    parent_gini = gini_impurity(labels)
    best_gini, best_split = best_split_random_subset(
        rows, labels, feature_indices, numeric_flags, max_features
    )

    if best_split is None or best_gini >= parent_gini - 1e-12:
        return {"type": "leaf", "label": majority_vote(labels)}

    kind, feat_idx, thresh, partition = best_split
    if kind == "numeric":
        left_idx, right_idx = partition
        return {
            "type": "numeric",
            "feat_idx": feat_idx,
            "threshold": thresh,
            "left": build_rf_tree(
                [rows[i] for i in left_idx],
                [labels[i] for i in left_idx],
                feature_indices,
                numeric_flags,
                max_features,
                depth + 1,
                max_depth,
            ),
            "right": build_rf_tree(
                [rows[i] for i in right_idx],
                [labels[i] for i in right_idx],
                feature_indices,
                numeric_flags,
                max_features,
                depth + 1,
                max_depth,
            ),
        }
    else:
        children = {}
        for val, idxs in partition.items():
            children[val] = build_rf_tree(
                [rows[i] for i in idxs],
                [labels[i] for i in idxs],
                feature_indices,
                numeric_flags,
                max_features,
                depth + 1,
                max_depth,
            )
        return {
            "type": "categorical",
            "feat_idx": feat_idx,
            "default": majority_vote(labels),
            "children": children,
        }


def predict_tree(node, sample):
    """Predict class label for a sample using one tree."""
    if node["type"] == "leaf":
        return node["label"]
    idx = node["feat_idx"]
    if node["type"] == "numeric":
        if float(sample[idx]) <= node["threshold"]:
            return predict_tree(node["left"], sample)
        return predict_tree(node["right"], sample)
    else:
        val = sample[idx]
        if val in node["children"]:
            return predict_tree(node["children"][val], sample)
        return node["default"]


def main():
    print("=" * 68)
    print("       RANDOM FOREST CLASSIFIER (BAGGING - FROM SCRATCH)")
    print("=" * 68)

    random.seed(42)

    n_records = get_positive_int("Enter number of records: ", min_value=2)
    n_features = get_positive_int("Enter number of features: ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} [default: F{j + 1}]: ").strip()
        feature_names.append(name if name else f"F{j + 1}")
    target_name = input("Enter target class name [default: Class]: ").strip() or "Class"

    rows = []
    labels = []
    print(f"\nEnter {n_records} records ({', '.join(feature_names)}, {target_name}):")
    for i in range(n_records):
        tokens = get_tokens(f"  Record {i + 1}: ", n_features + 1)
        rows.append(tokens[:-1])
        labels.append(tokens[-1])

    n_trees = get_positive_int("\nEnter number of trees in the forest (e.g., 5): ", min_value=1)

    numeric_flags = [
        is_numeric_column([rows[i][j] for i in range(n_records)])
        for j in range(n_features)
    ]
    max_features = max(1, int(math.sqrt(n_features)))

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print("  ".join(f"{col:>12}" for col in feature_names + [target_name]))
    for r, lbl in zip(rows, labels):
        print("  ".join(f"{val:>12}" for val in r + [lbl]))

    # Train ensemble
    print("\n" + "-" * 68)
    print(f"TRAINING {n_trees} BOOTSTRAP TREES (max_features = {max_features})")
    print("-" * 68)
    forest = []
    all_features = list(range(n_features))

    for t in range(n_trees):
        boot_indices = [random.randrange(n_records) for _ in range(n_records)]
        boot_rows = [rows[idx] for idx in boot_indices]
        boot_labels = [labels[idx] for idx in boot_indices]
        tree = build_rf_tree(boot_rows, boot_labels, all_features, numeric_flags, max_features)
        forest.append(tree)
        print(f"  Tree {t + 1}: Bootstrap record indices = {[idx + 1 for idx in boot_indices]}")

    # Training accuracy
    correct = 0
    for r, lbl in zip(rows, labels):
        votes = [predict_tree(tree, r) for tree in forest]
        if majority_vote(votes) == lbl:
            correct += 1
    print(f"\nTraining Ensemble Accuracy: {correct}/{n_records} ({(correct / n_records) * 100:.2f}%)")

    # Interactive prediction
    print("\n" + "-" * 68)
    print("PREDICT NEW SAMPLE")
    print("-" * 68)
    while True:
        sample = get_tokens(f"Enter new sample ({', '.join(feature_names)}): ", n_features)
        valid = True
        for j, is_num in enumerate(numeric_flags):
            if is_num:
                try:
                    float(sample[j])
                except ValueError:
                    print(f"  Feature '{feature_names[j]}' expects a numeric value.")
                    valid = False
                    break
        if not valid:
            continue

        tree_preds = [predict_tree(tree, sample) for tree in forest]
        vote_counts = Counter(tree_preds)
        final_pred = majority_vote(tree_preds)

        print("\nIndividual Tree Predictions:")
        for t, p in enumerate(tree_preds, start=1):
            print(f"  Tree {t}: {p}")
        print(f"Vote Summary      : {dict(vote_counts)}")
        print(f"Final Prediction  : {final_pred}")

        if input("\nPredict another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
