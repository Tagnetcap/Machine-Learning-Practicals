"""
Principal Component Analysis (PCA) - Implemented From Scratch.

Performs dimensionality reduction on an arbitrary N x D dataset:
1. Computes feature means and mean-centers the dataset.
2. Computes the D x D sample covariance matrix manually.
3. Computes eigenvalues and eigenvectors via the Jacobi eigenvalue algorithm.
4. Sorts principal components by descending eigenvalue (variance explained).
5. Projects data onto the top K principal components.
"""

import math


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


def get_row_floats(prompt, n_features):
    """Prompt for n_features finite floats."""
    while True:
        raw = input(prompt).strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != n_features:
            print(f"  Expected {n_features} values, got {len(parts)}. Try again.")
            continue
        try:
            vals = [float(p) for p in parts]
            if not all(math.isfinite(v) for v in vals):
                print("  All values must be finite numbers.")
                continue
            return vals
        except ValueError:
            print("  Invalid number format.")


def mean_center(X):
    """Subtract column-wise mean from each sample."""
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    X_centered = [[X[i][j] - means[j] for j in range(d)] for i in range(n)]
    return X_centered, means


def compute_covariance_matrix(X_centered):
    """Compute D x D sample covariance matrix: (1 / (n - 1)) * X_c^T * X_c."""
    n = len(X_centered)
    d = len(X_centered[0])
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            s = sum(X_centered[r][i] * X_centered[r][j] for r in range(n))
            val = s / (n - 1)
            cov[i][j] = val
            cov[j][i] = val
    return cov


def jacobi_eigen_symmetric(matrix, max_sweeps=100, tol=1e-10):
    """
    Compute eigenvalues and eigenvectors of a real symmetric D x D matrix
    using the Jacobi rotation method.
    Returns (eigenvalues_list, eigenvectors_columns_list).
    """
    d = len(matrix)
    A = [row[:] for row in matrix]
    V = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]

    for _ in range(max_sweeps):
        # Find largest off-diagonal element
        max_val = 0.0
        p, q = 0, 1
        for i in range(d):
            for j in range(i + 1, d):
                if abs(A[i][j]) > max_val:
                    max_val = abs(A[i][j])
                    p, q = i, j

        if max_val < tol:
            break

        if abs(A[p][p] - A[q][q]) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * A[p][q], A[p][p] - A[q][q])

        c = math.cos(theta)
        s = math.sin(theta)

        # Rotate matrix A
        app = A[p][p]
        aqq = A[q][q]
        apq = A[p][q]

        A[p][p] = c * c * app + 2.0 * c * s * apq + s * s * aqq
        A[q][q] = s * s * app - 2.0 * c * s * apq + c * c * aqq
        A[p][q] = 0.0
        A[q][p] = 0.0

        for r in range(d):
            if r != p and r != q:
                arp = A[r][p]
                arq = A[r][q]
                A[r][p] = c * arp + s * arq
                A[p][r] = A[r][p]
                A[r][q] = -s * arp + c * arq
                A[q][r] = A[r][q]

        # Update eigenvector matrix V
        for r in range(d):
            vrp = V[r][p]
            vrq = V[r][q]
            V[r][p] = c * vrp + s * vrq
            V[r][q] = -s * vrp + c * vrq

    eigenvalues = [A[i][i] for i in range(d)]
    # Extract eigenvectors as list of vectors (columns of V)
    eigenvectors = [[V[r][c] for r in range(d)] for c in range(d)]
    return eigenvalues, eigenvectors


def main():
    print("=" * 68)
    print("       PRINCIPAL COMPONENT ANALYSIS (PCA - FROM SCRATCH)")
    print("=" * 68)

    n_records = get_positive_int("Enter number of records (minimum 2): ", min_value=2)
    n_features = get_positive_int("Enter number of features (minimum 2): ", min_value=2)

    feature_names = []
    print("\nEnter feature names:")
    for j in range(n_features):
        name = input(f"  Feature {j + 1} [default: X{j + 1}]: ").strip()
        feature_names.append(name if name else f"X{j + 1}")

    X = []
    print(f"\nEnter {n_records} records ({', '.join(feature_names)}):")
    for i in range(n_records):
        X.append(get_row_floats(f"  Record {i + 1}: ", n_features))

    k_components = get_positive_int(
        f"\nEnter number of principal components K (1 to {n_features}): ",
        min_value=1,
        max_value=n_features,
    )

    # Display dataset
    print("\n" + "-" * 68)
    print("ENTERED DATASET")
    print("-" * 68)
    print(f"{'ID':<6}" + "  ".join(f"{name:>12}" for name in feature_names))
    for i, row in enumerate(X, start=1):
        print(f"{i:<6}" + "  ".join(f"{v:12.3f}" for v in row))

    # Step 1: Mean centering
    X_centered, means = mean_center(X)
    print("\n" + "-" * 68)
    print("STEP 1: FEATURE MEANS & MEAN-CENTERED DATA")
    print("-" * 68)
    for fname, m in zip(feature_names, means):
        print(f"  Mean({fname}) = {m:.4f}")

    # Step 2: Covariance matrix
    cov = compute_covariance_matrix(X_centered)
    print("\n" + "-" * 68)
    print("STEP 2: SAMPLE COVARIANCE MATRIX")
    print("-" * 68)
    for row in cov:
        print("  [" + "  ".join(f"{v:10.4f}" for v in row) + "]")

    # Step 3: Eigenvalues and eigenvectors
    evals, evecs = jacobi_eigen_symmetric(cov)
    pairs = sorted(zip(evals, evecs), key=lambda item: item[0], reverse=True)
    sorted_evals = [max(0.0, p[0]) for p in pairs]
    sorted_evecs = [p[1] for p in pairs]

    total_var = sum(sorted_evals)
    print("\n" + "-" * 68)
    print("STEP 3: EIGENVALUES, EIGENVECTORS & EXPLAINED VARIANCE")
    print("-" * 68)
    cum_var = 0.0
    for idx, (val, vec) in enumerate(zip(sorted_evals, sorted_evecs), start=1):
        ratio = (val / total_var) * 100.0 if total_var > 1e-12 else (100.0 / n_features)
        cum_var += ratio
        vec_str = ", ".join(f"{v:+.4f}" for v in vec)
        print(
            f"  PC{idx}: Eigenvalue = {val:8.4f} | Variance = {ratio:6.2f}% "
            f"(Cumulative = {cum_var:6.2f}%) | Eigenvector = [{vec_str}]"
        )

    # Step 4: Project onto top K principal components
    top_k_vecs = sorted_evecs[:k_components]
    projected = []
    for row in X_centered:
        proj_row = [
            sum(row[j] * top_k_vecs[c][j] for j in range(n_features))
            for c in range(k_components)
        ]
        projected.append(proj_row)

    print("\n" + "-" * 68)
    print(f"STEP 4: REDUCED-DIMENSIONALITY DATASET (K = {k_components})")
    print("-" * 68)
    pc_headers = [f"PC{c + 1}" for c in range(k_components)]
    print(f"{'ID':<6}" + "  ".join(f"{h:>12}" for h in pc_headers))
    for i, p_row in enumerate(projected, start=1):
        print(f"{i:<6}" + "  ".join(f"{v:12.4f}" for v in p_row))


if __name__ == "__main__":
    main()
