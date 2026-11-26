"""
Practical: Simple Linear Regression from Scratch
Description:
    Implements Ordinary Least Squares (OLS) to fit a line y = b0 + b1 * x.
    Calculates slope (b1) and intercept (b0) analytically.
    Accepts interactive user input for training data and query points.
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
    print("=" * 55)
    print("                LINE FITTING  |  OLS SUMMARY")
    print("=" * 55)

    # User input for training data
    print("--- PROVIDE OBSERVATIONS ---")
    x = parse_float_list("Input measurements (x)", [2, 4, 6, 8, 10])
    y = parse_float_list("Measured outcomes (y)", [25, 45, 70, 85, 100])

    if len(x) != len(y) or len(x) < 2:
        print("Each measurement needs one outcome, with at least two records.")
        print("Using the built-in observations instead.")
        x = [2.0, 4.0, 6.0, 8.0, 10.0]
        y = [25.0, 45.0, 70.0, 85.0, 100.0]

    raw_new_x = input("Measurement to estimate [7]: ").strip()
    try:
        new_x = float(raw_new_x) if raw_new_x else 7.0
    except ValueError:
        print("  That value is not numeric; using 7.0.")
        new_x = 7.0

    print("\n" + "-" * 55)
    print("OBSERVATION LOG")
    for xi, yi in zip(x, y):
        print(f"  input {xi}  |  observed {yi}")

    # Step 1: Calculate means
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)

    # Step 2: Calculate slope (b1) and intercept (b0)
    numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    denominator = sum((xi - x_mean) ** 2 for xi in x)

    if denominator == 0:
        print("\nCannot fit a line: all input measurements are identical.")
        return

    b1 = numerator / denominator
    b0 = y_mean - b1 * x_mean

    print(f"\nInput average       : {x_mean:.4f}")
    print(f"Outcome average     : {y_mean:.4f}")
    print(f"Cross-product total : {numerator:.4f}")
    print(f"Input spread total  : {denominator:.4f}")

    print("\nFITTED LINE")
    print(f"  Rate of change : {b1:.4f}")
    print(f"  Starting value : {b0:.4f}")
    print(f"  Equation       : outcome = {b0:.2f} + {b1:.2f} * input")

    # Step 3: Predict for the new value
    prediction = b0 + b1 * new_x
    print("-" * 55)
    print(f"Estimated outcome at input {new_x}: {prediction:.2f}")
    print("=" * 55)

if __name__ == "__main__":
    main()
