"""
Practical: Decision Tree Classifier from Scratch (Gini Impurity)
Description:
    Builds a decision tree by evaluating candidate split thresholds using Gini Impurity.
    Gini Impurity = 1 - sum(p_i^2).
    Selects the threshold that minimizes weighted Gini score.
    Accepts interactive user input for training dataset and test values.
"""

def parse_float_list(prompt_text, default_list):
    default_str = ", ".join(str(v) for v in default_list)
    raw = input(f"{prompt_text} [default: {default_str}]: ").strip()
    if not raw:
        return default_list
    try:
        parts = raw.replace(",", " ").split()
        return [float(p) for p in parts]
    except ValueError:
        print("  Invalid format. Using default values.")
        return default_list

def calculate_gini(groups):
    total_samples = sum(len(g) for g in groups)
    if total_samples == 0:
        return 0.0

    gini_score = 0.0
    for group in groups:
        group_size = len(group)
        if group_size == 0:
            continue

        label_counts = {}
        for row in group:
            lbl = row[1]
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        impurity = 1.0 - sum((count / group_size) ** 2 for count in label_counts.values())
        gini_score += (group_size / total_samples) * impurity

    return gini_score

def split_dataset(dataset, threshold):
    left = [row for row in dataset if row[0] < threshold]
    right = [row for row in dataset if row[0] >= threshold]
    return left, right

def find_best_split(dataset):
    unique_values = sorted(list(set(row[0] for row in dataset)))
    best_threshold = None
    best_gini = float("inf")
    best_groups = None

    print(f"\n{'Cut value':<15} {'Below cut':<20} {'At/above cut':<20} {'Gini score':<15}")
    print("-" * 70)

    for i in range(len(unique_values) - 1):
        threshold = (unique_values[i] + unique_values[i + 1]) / 2.0
        left, right = split_dataset(dataset, threshold)
        gini = calculate_gini([left, right])

        left_str = f"{[r[0] for r in left]}"
        right_str = f"{[r[0] for r in right]}"
        print(f"{threshold:<15.2f} {left_str:<20} {right_str:<20} {gini:<15.4f}")

        if gini < best_gini:
            best_gini = gini
            best_threshold = threshold
            best_groups = (left, right)

    return best_threshold, best_gini, best_groups

def majority_class(group):
    if not group:
        return "Unknown"
    counts = {}
    for row in group:
        counts[row[1]] = counts.get(row[1], 0) + 1
    return max(counts, key=counts.get)

def main():
    print("=" * 70)
    print("              DECISION RULE BUILDER | GINI SCORE")
    print("=" * 70)

    default_data = [
        [2.0, "Fail"],
        [3.0, "Fail"],
        [4.0, "Fail"],
        [7.0, "Pass"],
        [8.0, "Pass"],
        [9.0, "Pass"]
    ]

    choice = input("Load your own examples? (y/n, default n): ").strip().lower()
    if choice == 'y':
        try:
            n_points = int(input("How many examples should be added? [6]: ").strip() or "6")
            print("Format each example as: <measurement> <outcome> (for example: 2.5 Fail)")
            custom_data = []
            for i in range(n_points):
                entry = input(f"  Example {i + 1} >> ").strip().split()
                if len(entry) >= 2:
                    custom_data.append([float(entry[0]), entry[1]])
            if len(custom_data) >= 2:
                data = custom_data
            else:
                print("Not enough usable examples; the built-in set will be used.")
                data = default_data
        except Exception as e:
            print(f"Input could not be read ({e}); switching to the built-in set.")
            data = default_data
    else:
        data = default_data

    test_cases = parse_float_list("Which measurements should the rule check?", [3.5, 5.0, 8.5])

    print("\n" + "-" * 70)
    print("OBSERVATIONS  |  measurement -> outcome")
    for row in data:
        print(f"  {row[0]} -> {row[1]}")

    best_thresh, best_gini, groups = find_best_split(data)

    if best_thresh is None:
        print("\nNo decision boundary found: every example has the same measurement.")
        return

    left, right = groups

    print("-" * 70)
    print(f"Chosen rule             : measurement < {best_thresh:.2f}")
    print(f"Best impurity score     : {best_gini:.4f}")
    print(f"Below the cut           : {majority_class(left)}  | values: {[r[0] for r in left]}")
    print(f"At or above the cut     : {majority_class(right)} | values: {[r[0] for r in right]}")
    print("=" * 70)

    # Test predictions
    print("\nRULE CHECKS")
    for val in test_cases:
        pred = majority_class(left) if val < best_thresh else majority_class(right)
        print(f"  measurement {val}  =>  {pred}")
    print("=" * 70)

if __name__ == "__main__":
    main()
