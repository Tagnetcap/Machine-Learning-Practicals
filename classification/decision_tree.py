"""
Decision Tree Classifier (ID3 / Entropy & Information Gain) - Implemented From Scratch.

Supports both categorical and numerical features automatically:
- Numerical features are split using candidate midpoint thresholds.
- Categorical features are split by each distinct category value.
Displays Entropy and Information Gain calculations during tree construction.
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
                print(f"  Please enter an integer >= {min_value}.")
                continue
            return val
        except ValueError:
            print("  Invalid input. Please enter a valid integer.")


def get_record_values(prompt, expected_count):
    """Prompt for space- or comma-separated tokens of exact count."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != expected_count:
            print(f"  Expected {expected_count} values, got {len(parts)}. Try again.")
            continue
        return parts


def is_float_column(values):
    """Return True if all non-empty strings in values can be parsed as finite floats."""
    try:
        for v in values:
            num = float(v)
            if not math.isfinite(num):
                return False
        return True
    except ValueError:
        return False


def compute_entropy(labels):
    """Calculate Shannon entropy H(S) = -sum(p_i * log2(p_i))."""
    total = len(labels)
    if total == 0:
        return 0.0
    counts = Counter(labels)
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        if prob > 0:
            entropy -= prob * math.log2(prob)
    return entropy


def majority_class(labels):
    """Return the most frequent class label (deterministic tie-break)."""
    counts = Counter(labels)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def find_best_split(rows, labels, available_features, feature_names, numeric_flags, verbose=False):
    """
    Evaluate every available feature and return the split with highest Information Gain.
    Returns (best_gain, best_feat_idx, best_threshold_or_None, branches_dict_or_tuple).
    """
    parent_entropy = compute_entropy(labels)
    total = len(rows)
    best_gain = -1.0
    best_split = None

    if verbose:
        print(f"  Parent Entropy H(S) = {parent_entropy:.4f} (n={total})")

    for feat_idx in available_features:
        fname = feature_names[feat_idx]
        if numeric_flags[feat_idx]:
            # Numeric feature: evaluate candidate midpoint thresholds
            col_vals = sorted(set(float(row[feat_idx]) for row in rows))
            if len(col_vals) < 2:
                continue
            thresholds = [
                (col_vals[i] + col_vals[i + 1]) / 2.0
                for i in range(len(col_vals) - 1)
            ]
            best_feat_gain = -1.0
            best_thresh = None
            best_LR = None

            for thresh in thresholds:
                left_idx = [i for i, r in enumerate(rows) if float(r[feat_idx]) <= thresh]
                right_idx = [i for i, r in enumerate(rows) if float(r[feat_idx]) > thresh]
                if not left_idx or not right_idx:
                    continue

                left_labels = [labels[i] for i in left_idx]
                right_labels = [labels[i] for i in right_idx]
                weighted_ent = (
                    (len(left_idx) / total) * compute_entropy(left_labels)
                    + (len(right_idx) / total) * compute_entropy(right_labels)
                )
                gain = parent_entropy - weighted_ent
                if gain > best_feat_gain:
                    best_feat_gain = gain
                    best_thresh = thresh
                    best_LR = (left_idx, right_idx)

            if best_thresh is not None:
                if verbose:
                    print(
                        f"    Feature '{fname}' (best threshold <= {best_thresh:.4f}): "
                        f"Info Gain = {best_feat_gain:.4f}"
                    )
                if best_feat_gain > best_gain:
                    best_gain = best_feat_gain
                    best_split = ("numeric", feat_idx, best_thresh, best_LR)
        else:
            # Categorical feature: multi-way split on distinct values
            groups = {}
            for i, r in enumerate(rows):
                groups.setdefault(r[feat_idx], []).append(i)

            if len(groups) < 2:
                continue

            weighted_ent = 0.0
            for idxs in groups.values():
                sub_labels = [labels[i] for i in idxs]
                weighted_ent += (len(idxs) / total) * compute_entropy(sub_labels)

            gain = parent_entropy - weighted_ent
            if verbose:
                print(
                    f"    Feature '{fname}' (categorical, {len(groups)} branches): "
                    f"Info Gain = {gain:.4f}"
                )
            if gain > best_gain:
                best_gain = gain
                best_split = ("categorical", feat_idx, None, groups)

    return best_gain, best_split


def build_tree(rows, labels, available_features, feature_names, numeric_flags, depth=0, max_depth=10):
    """Recursively build the decision tree using ID3 Information Gain."""
    # Base case 1: all samples belong to the same class
    if len(set(labels)) == 1:
        return {"type": "leaf", "label": labels[0], "samples": len(labels)}

    # Base case 2: no features left or max depth reached
    if not available_features or depth >= max_depth:
        return {"type": "leaf", "label": majority_class(labels), "samples": len(labels)}

    verbose = depth == 0
    if verbose:
        print("\nRoot Node Split Evaluation:")

    best_gain, best_split = find_best_split(
        rows, labels, available_features, feature_names, numeric_flags, verbose=verbose
    )

    if best_split is None or best_gain <= 1e-12:
        return {"type": "leaf", "label": majority_class(labels), "samples": len(labels)}

    split_kind, feat_idx, threshold, partition = best_split

    if split_kind == "numeric":
        left_idx, right_idx = partition
        left_rows = [rows[i] for i in left_idx]
        left_labels = [labels[i] for i in left_idx]
        right_rows = [rows[i] for i in right_idx]
        right_labels = [labels[i] for i in right_idx]

        return {
            "type": "numeric",
            "feature_idx": feat_idx,
            "feature_name": feature_names[feat_idx],
            "threshold": threshold,
            "gain": best_gain,
            "left": build_tree(
                left_rows, left_labels, available_features, feature_names, numeric_flags, depth + 1, max_depth
            ),
            "right": build_tree(
                right_rows, right_labels, available_features, feature_names, numeric_flags, depth + 1, max_depth
            ),
        }
    else:
        remaining = [f for f in available_features if f != feat_idx]
        children = {}
        for val, idxs in partition.items():
            sub_rows = [rows[i] for i in idxs]
            sub_labels = [labels[i] for i in idxs]
            children[val] = build_tree(
                sub_rows, sub_labels, remaining, feature_names, numeric_flags, depth + 1, max_depth
            )

        return {
            "type": "categorical",
            "feature_idx": feat_idx,
            "feature_name": feature_names[feat_idx],
            "gain": best_gain,
            "default_label": majority_class(labels),
            "children": children,
        }


def print_tree(node, indent=""):
    """Pretty-print the learned decision tree."""
    if node["type"] == "leaf":
        print(f"{indent}-> Predict: {node['label']} (samples={node['samples']})")
        return

    if node["type"] == "numeric":
        fname = node["feature_name"]
        thresh = node["threshold"]
        print(f"{indent}[{fname} <= {thresh:.4f}?] (IG={node['gain']:.4f})")
        print(f"{indent}  Yes:")
        print_tree(node["left"], indent + "    ")
        print(f"{indent}  No:")
        print_tree(node["right"], indent + "    ")
    else:
        fname = node["feature_name"]
        print(f"{indent}[{fname}] (IG={node['gain']:.4f})")
        for val, child in node["children"].items():
            print(f"{indent}  = {val}:")
            print_tree(child, indent + "    ")


def predict_sample(node, sample):
    """Traverse the decision tree to classify a single sample."""
    if node["type"] == "leaf":
        return node["label"]

    idx = node["feature_idx"]
    if node["type"] == "numeric":
        val = float(sample[idx])
        if val <= node["threshold"]:
            return predict_sample(node["left"], sample)
        return predict_sample(node["right"], sample)
    else:
        val = sample[idx]
        if val in node["children"]:
            return predict_sample(node["children"][val], sample)
        return node["default_label"]


def main():
    print("=" * 68)
    print("       DECISION TREE CLASSIFIER (ID3 / ENTROPY - FROM SCRATCH)")
    print("=" * 68)

    n_records = get_positive_int("Enter number of records: ", min_value=2)
    n_features = get_positive_int("Enter number of features: ", min_value=1)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} name [default: F{j + 1}]: ").strip()
        feature_names.append(name if name else f"F{j + 1}")
    target_name = input("Enter target/class column name [default: Class]: ").strip() or "Class"

    rows = []
    labels = []
    print(f"\nEnter {n_records} records (space/comma separated: {', '.join(feature_names)}, {target_name}):")
    for i in range(n_records):
        tokens = get_record_values(f"  Record {i + 1}: ", n_features + 1)
        rows.append(tokens[:-1])
        labels.append(tokens[-1])

    # Detect numeric vs categorical columns
    numeric_flags = [
        is_float_column([rows[i][j] for i in range(n_records)])
        for j in range(n_features)
    ]

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print("  ".join(f"{col:>12}" for col in feature_names + [target_name]))
    for r, lbl in zip(rows, labels):
        print("  ".join(f"{val:>12}" for val in r + [lbl]))

    # Build tree
    print("\n" + "-" * 68)
    print("ENTROPY & INFORMATION GAIN CALCULATIONS")
    print("-" * 68)
    tree = build_tree(rows, labels, list(range(n_features)), feature_names, numeric_flags)

    print("\n" + "-" * 68)
    print("LEARNED DECISION TREE")
    print("-" * 68)
    print_tree(tree)

    # Training accuracy
    correct = sum(1 for r, lbl in zip(rows, labels) if predict_sample(tree, r) == lbl)
    accuracy = (correct / n_records) * 100.0
    print(f"\nTraining Accuracy: {correct}/{n_records} ({accuracy:.2f}%)")

    # Interactive prediction
    print("\n" + "-" * 68)
    print("PREDICT NEW SAMPLE")
    print("-" * 68)
    while True:
        sample = get_record_values(f"Enter new sample ({', '.join(feature_names)}): ", n_features)
        # Validate numeric fields if needed
        valid = True
        for j, is_num in enumerate(numeric_flags):
            if is_num:
                try:
                    float(sample[j])
                except ValueError:
                    print(f"  Feature '{feature_names[j]}' requires a numeric value.")
                    valid = False
                    break
        if not valid:
            continue

        pred = predict_sample(tree, sample)
        print(f"Predicted {target_name}: {pred}")
        if input("Predict another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
