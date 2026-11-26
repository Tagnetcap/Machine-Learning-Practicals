"""
Practical: Polynomial Regression from Scratch
Description:
    Models non-linear relationships by fitting a polynomial curve of degree d:
    y = w0 + w1*x + w2*x^2 + ... + wd*x^d
    Uses gradient descent to optimize polynomial coefficients.
    Accepts interactive user input for training data, degree, and prediction.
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

def main():
    print("=" * 60)
    print("               CURVED TREND FITTER")
    print("=" * 60)

    # Degree input
    raw_deg = input("Curve complexity / degree [2]: ").strip()
    try:
        degree = int(raw_deg) if raw_deg else 2
        if degree < 1:
            print("Degree must be positive; switching to degree 2.")
            degree = 2
    except ValueError:
        print("That degree was not recognized; using 2.")
        degree = 2

    # Data inputs
    print("\n--- OBSERVATION SET ---")
    X = parse_float_list("Input measurements", [1, 2, 3, 4, 5])
    Y = parse_float_list("Observed outcomes", [3, 7, 15, 27, 43])

    if len(X) != len(Y) or len(X) <= degree:
        print(f"At least {degree + 1} paired observations are required.")
        print("Restoring the example data.")
        X = [1.0, 2.0, 3.0, 4.0, 5.0]
        Y = [3.0, 7.0, 15.0, 27.0, 43.0]

    # Query input
    raw_new_x = input("\nInput value for estimation [6]: ").strip()
    try:
        new_x = float(raw_new_x) if raw_new_x else 6.0
    except ValueError:
        print("That input is not numeric; using 6.0.")
        new_x = 6.0

    raw_lr = input("Adjustment step size [0.001]: ").strip()
    learning_rate = float(raw_lr) if raw_lr else 0.001

    raw_epochs = input("Optimization passes [15000]: ").strip()
    epochs = int(raw_epochs) if raw_epochs else 15000

    weights = [0.0] * (degree + 1)

    print("\n" + "-" * 60)
    print("PAIRED OBSERVATIONS")
    for xi, yi in zip(X, Y):
        print(f"  input={xi}  outcome={yi}")

    # Gradient Descent
    for epoch in range(epochs):
        gradients = [0.0] * (degree + 1)

        for i in range(len(X)):
            x = X[i]
            actual = Y[i]

            pred = sum(weights[j] * (x ** j) for j in range(degree + 1))
            error = pred - actual

            for j in range(degree + 1):
                gradients[j] += error * (x ** j)

        for j in range(degree + 1):
            weights[j] -= (learning_rate * gradients[j]) / len(X)

    print("\nCURVE COEFFICIENTS")
    for j in range(degree + 1):
        print(f"  power {j:<2} contribution : {weights[j]:.4f}")

    poly_terms = " + ".join([
        f"{weights[j]:.2f}*x^{j}" if j > 1 else (f"{weights[j]:.2f}*x" if j == 1 else f"{weights[j]:.2f}")
        for j in range(degree + 1)
    ])
    print(f"Curve equation: outcome = {poly_terms}")

    # Predict for new value
    pred_new = sum(weights[j] * (new_x ** j) for j in range(degree + 1))
    print("-" * 60)
    print(f"Estimated outcome at {new_x}: {pred_new:.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
