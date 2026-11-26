"""
Practical: K-Nearest Neighbors (KNN) for Classification and Regression
Description:
    Computes distances between a query point and all training points,
    identifies the K closest neighbors, and determines:
      - Classification: Majority vote among K neighbors.
      - Regression: Mean target value among K neighbors.
    Accepts interactive user input for training data, K, and query point.
"""

def distance(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b)
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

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

def knn_predict(X_train, y_train, query_point, k, task_type='classification'):
    distances = []
    for i in range(len(X_train)):
        d = distance(query_point, X_train[i])
        distances.append((d, y_train[i]))

    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]

    print(f"Closest {k} records:")
    for d, val in k_nearest:
        print(f"  gap = {d:.2f}  ->  observed result: {val}")

    if task_type == 'classification':
        votes = {}
        for _, label in k_nearest:
            votes[label] = votes.get(label, 0) + 1
        winner = max(votes, key=votes.get)
        return winner, votes
    else:
        avg_val = sum(float(val) for _, val in k_nearest) / k
        return avg_val, k_nearest

def main():
    print("=" * 60)
    print("              NEIGHBORHOOD LOOKUP  |  KNN")
    print("=" * 60)

    default_X = [1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 9.0]
    default_class = ["Low", "Low", "Medium", "Medium", "High", "High", "High"]
    default_reg = [30.0, 42.0, 55.0, 72.0, 90.0, 115.0, 125.0]

    choice = input("Enter replacement training records? (y/n, default n): ").strip().lower()
    if choice == 'y':
        try:
            X_train = parse_float_list("Training measurements", default_X)
            raw_c = input("Class names, separated by spaces or commas [Low, Low, Medium, Medium, High, High, High]: ").strip()
            y_class = [s.strip() for s in raw_c.replace(",", " ").split()] if raw_c else default_class
            y_reg = parse_float_list("Numeric outcomes for regression", default_reg)
            if not (len(X_train) == len(y_class) == len(y_reg)):
                print("Record counts differ; restoring the built-in examples.")
                X_train, y_class, y_reg = default_X, default_class, default_reg
        except Exception as e:
            print(f"Input issue ({e}); restoring the built-in examples.")
            X_train, y_class, y_reg = default_X, default_class, default_reg
    else:
        X_train, y_class, y_reg = default_X, default_class, default_reg

    # K and query point
    raw_k = input(f"Number of nearby records to consult [3, max {len(X_train)}]: ").strip()
    try:
        k = int(raw_k) if raw_k else 3
        k = max(1, min(k, len(X_train)))
    except ValueError:
        k = 3

    raw_test = input("Measurement to look up [4.5]: ").strip()
    try:
        test_point = float(raw_test) if raw_test else 4.5
    except ValueError:
        test_point = 4.5

    print("\n" + "-" * 60)
    print(f"Looking up measurement {test_point} using {k} neighbors.\n")

    print("--- CATEGORY ESTIMATE ---")
    predicted_class, vote_counts = knn_predict(X_train, y_class, test_point, k, 'classification')
    print(f"Neighbor tally    : {vote_counts}")
    print(f"Suggested category: {predicted_class}\n")

    print("--- NUMERIC ESTIMATE ---")
    predicted_value, _ = knn_predict(X_train, y_reg, test_point, k, 'regression')
    print(f"Estimated outcome : {predicted_value:.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
