"""
Practical: Naive Bayes Classifier from Scratch
Description:
    Implements Naive Bayes on categorical features using Bayes' Theorem:
    P(Class | X) = P(Class) * Product( P(x_i | Class) )
    Assumes conditional independence between features given the class label.
    Accepts user input for query features and optional custom dataset.
"""

default_dataset = [
    ['Sunny', 'Hot', 'No', 'No'],
    ['Sunny', 'Hot', 'Yes', 'No'],
    ['Cloudy', 'Hot', 'No', 'Yes'],
    ['Rainy', 'Mild', 'No', 'Yes'],
    ['Rainy', 'Cool', 'No', 'Yes'],
    ['Rainy', 'Cool', 'Yes', 'No'],
    ['Cloudy', 'Cool', 'Yes', 'Yes'],
    ['Sunny', 'Mild', 'No', 'No'],
    ['Sunny', 'Cool', 'No', 'Yes'],
    ['Rainy', 'Mild', 'No', 'Yes'],
    ['Sunny', 'Mild', 'Yes', 'Yes'],
    ['Cloudy', 'Mild', 'No', 'Yes'],
    ['Cloudy', 'Hot', 'Yes', 'Yes'],
    ['Rainy', 'Mild', 'Yes', 'No']
]

feature_names = ["Outlook", "Temperature", "Windy"]

def calculate_posterior(data, query_features, class_label):
    class_rows = [r for r in data if r[-1] == class_label]
    if not class_rows:
        return 0.0, 0.0, [0.0] * len(query_features)

    p_class = len(class_rows) / len(data)

    conditional_probs = []
    for i, feature_val in enumerate(query_features):
        match_count = sum(1 for r in class_rows if str(r[i]).strip().lower() == str(feature_val).strip().lower())
        # Apply Laplace smoothing if count is 0
        if match_count == 0:
            vocab_size = len(set(r[i] for r in data))
            prob = (match_count + 1) / (len(class_rows) + vocab_size)
        else:
            prob = match_count / len(class_rows)
        conditional_probs.append(prob)

    posterior = p_class
    for p in conditional_probs:
        posterior *= p

    return posterior, p_class, conditional_probs

def main():
    print("=" * 65)
    print("               WEATHER OUTCOME ESTIMATOR")
    print("=" * 65)

    data = default_dataset

    choice = input("Replace the sample records? (y/n, default n): ").strip().lower()
    if choice == 'y':
        try:
            n_rows = int(input("How many records will you enter? [5]: ").strip() or "5")
            print("Give three weather details followed by the outcome.")
            print("Example: Sunny, Hot, No, No")
            custom_data = []
            for i in range(n_rows):
                row_raw = input(f"  Record {i + 1} >> ").strip()
                parts = [p.strip() for p in row_raw.replace(",", " ").split()]
                if len(parts) >= 4:
                    custom_data.append(parts[:4])
            if custom_data:
                data = custom_data
            else:
                print("No complete records were found; retaining the sample records.")
        except Exception as e:
            print(f"Those records could not be loaded ({e}); retaining the sample records.")

    # User input for query sample
    print("\n--- CASE TO REVIEW ---")
    outlook = input("Sky condition (Sunny / Cloudy / Rainy) [Sunny]: ").strip() or "Sunny"
    temperature = input("Air temperature (Hot / Mild / Cool) [Mild]: ").strip() or "Mild"
    windy = input("Wind present? (Yes / No) [No]: ").strip() or "No"

    X_query = [outlook, temperature, windy]
    print(f"\nObserved conditions: {dict(zip(feature_names, X_query))}\n")

    # Discover unique class labels
    classes = sorted(list(set(r[-1] for r in data)))
    if len(classes) < 2:
        classes = ["Yes", "No"]

    posteriors = {}
    print("--- EVIDENCE BY POSSIBLE OUTCOME ---")
    for cls in classes:
        prob, prior, conds = calculate_posterior(data, X_query, cls)
        posteriors[cls] = prob
        print(f"Outcome [{cls}]")
        print(f"  Starting likelihood = {prior:.4f}")
        for fname, fval, cp in zip(feature_names, X_query, conds):
            print(f"  Match for {fname}={fval:<8} : {cp:.4f}")
        print(f"  Combined evidence   : {prob:.6f}\n")

    total_prob = sum(posteriors.values())
    print("=" * 65)
    print("RELATIVE OUTCOME SCORES")
    for cls in classes:
        norm_pct = (posteriors[cls] / total_prob * 100) if total_prob > 0 else 0.0
        print(f"  {cls:<12} : {norm_pct:.2f}%")

    best_class = max(posteriors, key=posteriors.get)
    print("-" * 65)
    print(f"Recommended outcome: {best_class}")
    print("=" * 65)

if __name__ == "__main__":
    main()
