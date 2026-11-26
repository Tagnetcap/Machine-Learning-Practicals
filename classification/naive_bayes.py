"""
Naive Bayes Classifier - Implemented From Scratch.

Automatically handles both categorical features (using Laplace-smoothed
conditional probabilities) and numerical features (using Gaussian likelihoods).
Displays class priors, conditional likelihoods, and posterior probabilities.
"""

import math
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
    """Return True if all values in a column are finite floats."""
    try:
        for v in values:
            num = float(v)
            if not math.isfinite(num):
                return False
        return True
    except ValueError:
        return False


def gaussian_pdf(x, mean, variance):
    """Evaluate Gaussian probability density with small variance floor."""
    var = max(variance, 1e-6)
    exponent = math.exp(-((x - mean) ** 2) / (2.0 * var))
    return (1.0 / math.sqrt(2.0 * math.pi * var)) * exponent


def fit_naive_bayes(rows, labels, numeric_flags):
    """
    Compute prior probabilities P(C) and per-feature likelihood statistics
    for each class C.
    """
    n_records = len(rows)
    n_features = len(rows[0])
    class_counts = Counter(labels)
    classes = sorted(class_counts.keys())

    priors = {c: class_counts[c] / n_records for c in classes}

    # Collect distinct values per categorical feature for Laplace smoothing
    vocab_sizes = []
    for j in range(n_features):
        if numeric_flags[j]:
            vocab_sizes.append(0)
        else:
            vocab_sizes.append(len(set(r[j] for r in rows)))

    model_stats = {c: {} for c in classes}
    for c in classes:
        c_rows = [rows[i] for i in range(n_records) if labels[i] == c]
        for j in range(n_features):
            if numeric_flags[j]:
                vals = [float(r[j]) for r in c_rows]
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / len(vals)
                model_stats[c][j] = ("gaussian", mean, var)
            else:
                val_counts = Counter(r[j] for r in c_rows)
                model_stats[c][j] = ("categorical", val_counts, len(c_rows), vocab_sizes[j])

    return classes, priors, model_stats


def predict_with_details(sample, classes, priors, model_stats, feature_names, numeric_flags):
    """Compute unnormalized and normalized posterior probabilities for each class."""
    unnormalized = {}
    details = {}

    for c in classes:
        prob = priors[c]
        steps = [f"P({c})={priors[c]:.4f}"]
        for j, fname in enumerate(feature_names):
            stat = model_stats[c][j]
            if stat[0] == "gaussian":
                _, mean, var = stat
                lik = gaussian_pdf(float(sample[j]), mean, var)
                steps.append(f"P({fname}={sample[j]}|{c})={lik:.4f}")
            else:
                _, counts, c_total, vocab = stat
                # Laplace smoothing (alpha = 1)
                count_val = counts.get(sample[j], 0)
                lik = (count_val + 1) / (c_total + max(1, vocab))
                steps.append(f"P({fname}={sample[j]}|{c})=({count_val}+1)/({c_total}+{vocab})={lik:.4f}")
            prob *= lik
        unnormalized[c] = prob
        details[c] = steps

    total_prob = sum(unnormalized.values())
    if total_prob > 0:
        normalized = {c: unnormalized[c] / total_prob for c in classes}
    else:
        normalized = {c: 1.0 / len(classes) for c in classes}

    predicted = max(classes, key=lambda c: normalized[c])
    return predicted, unnormalized, normalized, details


def main():
    print("=" * 68)
    print("          NAIVE BAYES CLASSIFIER (FROM SCRATCH)")
    print("=" * 68)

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

    numeric_flags = [
        is_numeric_column([rows[i][j] for i in range(n_records)])
        for j in range(n_features)
    ]

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print("  ".join(f"{col:>12}" for col in feature_names + [target_name]))
    for r, lbl in zip(rows, labels):
        print("  ".join(f"{val:>12}" for val in r + [lbl]))

    # Fit model
    classes, priors, model_stats = fit_naive_bayes(rows, labels, numeric_flags)

    print("\n" + "-" * 68)
    print("CLASS PRIORS & FEATURE STATISTICS")
    print("-" * 68)
    for c in classes:
        print(f"Class '{c}': Prior P({c}) = {priors[c]:.4f}")
        for j, fname in enumerate(feature_names):
            stat = model_stats[c][j]
            if stat[0] == "gaussian":
                print(f"  {fname} (Gaussian): mean = {stat[1]:.4f}, variance = {stat[2]:.4f}")
            else:
                print(f"  {fname} (Categorical counts): {dict(stat[1])}")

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
                    print(f"  Feature '{feature_names[j]}' requires a numeric value.")
                    valid = False
                    break
        if not valid:
            continue

        pred, unnorm, norm, details = predict_with_details(
            sample, classes, priors, model_stats, feature_names, numeric_flags
        )
        print("\nPosterior Probability Calculations:")
        for c in classes:
            print(f"  Class '{c}': {' * '.join(details[c])}")
            print(f"    Unnormalized score = {unnorm[c]:.6e} | Normalized P({c}|X) = {norm[c]:.4f}")

        print(f"\nPredicted {target_name}: {pred}")
        if input("Predict another sample? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
