"""
Practical: Random Forest Classifier (Bootstrap Aggregation & Ensemble Voting)
Description:
    Implements an ensemble Random Forest:
      1. Generates multiple bootstrap samples with replacement (Bagging).
      2. Trains individual decision tree stumps on each sample.
      3. Aggregates predictions across all trees via majority voting.
    Accepts interactive user input for training data, number of trees, and test queries.
"""

import random

def calculate_gini(groups, target_labels):
    total = sum(len(g) for g in groups)
    if total == 0:
        return 0.0
    gini = 0.0
    for group in groups:
        size = len(group)
        if size == 0:
            continue
        proportions = []
        for label in target_labels:
            proportions.append(sum(1 for r in group if r[-1] == label) / size)
        impurity = 1.0 - sum(p ** 2 for p in proportions)
        gini += (size / total) * impurity
    return gini

def best_stump(sample, target_labels):
    best_thresh = None
    best_gini = float("inf")
    vals = sorted(list(set(r[0] for r in sample)))

    for i in range(len(vals) - 1):
        thresh = (vals[i] + vals[i + 1]) / 2.0
        left = [r for r in sample if r[0] < thresh]
        right = [r for r in sample if r[0] >= thresh]
        g = calculate_gini([left, right], target_labels)
        if g < best_gini:
            best_gini = g
            best_thresh = thresh

    if best_thresh is None:
        best_thresh = vals[0]

    left = [r for r in sample if r[0] < best_thresh]
    right = [r for r in sample if r[0] >= best_thresh]

    def mode_label(grp):
        if not grp:
            return target_labels[0]
        counts = {}
        for r in grp:
            counts[r[-1]] = counts.get(r[-1], 0) + 1
        return max(counts, key=counts.get)

    return {
        'threshold': best_thresh,
        'left_pred': mode_label(left),
        'right_pred': mode_label(right)
    }

def predict_tree(tree, row):
    return tree['left_pred'] if row[0] < tree['threshold'] else tree['right_pred']

def main():
    print("=" * 65)
    print("               FOREST VOTE REPORT  |  BAGGING")
    print("=" * 65)
    random.seed(42)

    default_data = [
        [2.0, 40.0, "Fail"],
        [3.0, 50.0, "Fail"],
        [4.0, 55.0, "Fail"],
        [7.0, 80.0, "Pass"],
        [8.0, 85.0, "Pass"],
        [9.0, 90.0, "Pass"]
    ]

    choice = input("Use a custom example set? (y/n, default n): ").strip().lower()
    if choice == 'y':
        try:
            n_samples = int(input("Number of rows to provide [6]: ").strip() or "6")
            print("Row format: <measure 1> <measure 2> <class> (example: 3 60 Fail)")
            custom_data = []
            for i in range(n_samples):
                parts = input(f"  Row {i + 1} >> ").strip().split()
                if len(parts) >= 3:
                    custom_data.append([float(parts[0]), float(parts[1]), parts[2]])
            data = custom_data if len(custom_data) >= 2 else default_data
        except Exception as e:
            print(f"Could not use that input ({e}); keeping the example data.")
            data = default_data
    else:
        data = default_data

    raw_trees = input("How many voting trees? [5]: ").strip()
    n_trees = int(raw_trees) if raw_trees else 5

    # Discover unique labels
    target_labels = sorted(list(set(r[-1] for r in data)))

    # Query input
    print("\n--- CLASSIFY A NEW CASE ---")
    raw_query = input("Provide two measurements [default: 5 70]: ").strip()
    if raw_query:
        try:
            q_parts = [float(p) for p in raw_query.replace(",", " ").split()]
            test_queries = [q_parts[:2]]
        except ValueError:
            print("Could not parse that pair; using the standard test cases.")
            test_queries = [[3.0, 50.0], [5.0, 70.0], [8.0, 85.0]]
    else:
        test_queries = [[3.0, 50.0], [5.0, 70.0], [8.0, 85.0]]

    forest = []
    print(f"\nGROWING THE FOREST  |  trees: {n_trees}\n")
    for t_idx in range(n_trees):
        sample = [random.choice(data) for _ in range(len(data))]
        tree = best_stump(sample, target_labels)
        forest.append(tree)
        print(f"  Model {t_idx + 1:02}: boundary {tree['threshold']:.2f} | "
              f"lower side: {tree['left_pred']} | upper side: {tree['right_pred']}")

    print("\n" + "=" * 65)
    print("PREDICTION SUMMARY")
    print("=" * 65)

    for query in test_queries:
        tree_votes = [predict_tree(t, query) for t in forest]
        vote_counts = {}
        for v in tree_votes:
            vote_counts[v] = vote_counts.get(v, 0) + 1
        final_decision = max(vote_counts, key=vote_counts.get)

        print(f"Case {query}:")
        print(f"  Ballots           : {tree_votes} ({vote_counts})")
        print(f"  Forest's decision : {final_decision}\n")
    print("=" * 65)

if __name__ == "__main__":
    main()
