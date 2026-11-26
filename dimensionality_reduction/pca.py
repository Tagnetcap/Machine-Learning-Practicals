"""Principal Component Analysis (PCA) - From Scratch."""
import math


def jacobi_eigen(mat, sweeps=80):
    d = len(mat)
    A = [row[:] for row in mat]
    V = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    for _ in range(sweeps):
        p, q, mx = 0, 1, 0.0
        for i in range(d):
            for j in range(i + 1, d):
                if abs(A[i][j]) > mx:
                    p, q, mx = i, j, abs(A[i][j])
        if mx < 1e-10:
            break
        theta = math.pi / 4.0 if abs(A[p][p] - A[q][q]) < 1e-15 else 0.5 * math.atan2(2 * A[p][q], A[p][p] - A[q][q])
        c, s = math.cos(theta), math.sin(theta)
        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        A[p][p] = c * c * app + 2 * c * s * apq + s * s * aqq
        A[q][q] = s * s * app - 2 * c * s * apq + c * c * aqq
        A[p][q] = A[q][p] = 0.0
        for r in range(d):
            if r != p and r != q:
                arp, arq = A[r][p], A[r][q]
                A[r][p] = A[p][r] = c * arp + s * arq
                A[r][q] = A[q][r] = -s * arp + c * arq
        for r in range(d):
            vrp, vrq = V[r][p], V[r][q]
            V[r][p], V[r][q] = c * vrp + s * vrq, -s * vrp + c * vrq
    return [A[i][i] for i in range(d)], [[V[r][c] for r in range(d)] for c in range(d)]


def main():
    print("PCA WORKSHEET  |  FINDING THE MAIN DIRECTIONS")
    n = max(2, int(input("How many observations are in the table? ")))
    d = max(2, int(input("How many measurements per observation? ")))
    names = [input(f"  Measurement {j + 1} name [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    X = [[float(v) for v in input(f"  Observation {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    k = max(1, min(d, int(input(f"How many summary directions should remain? (1-{d}): "))))

    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    Xc = [[X[i][j] - means[j] for j in range(d)] for i in range(n)]
    cov = [[sum(Xc[r][i] * Xc[r][j] for r in range(n)) / (n - 1) for j in range(d)] for i in range(d)]

    evals, evecs = jacobi_eigen(cov)
    pairs = sorted(zip(evals, evecs), key=lambda p: p[0], reverse=True)
    tot = sum(max(0.0, p[0]) for p in pairs)

    print("\nMEASUREMENT COVARIANCE")
    for row in cov:
        print(" ", [round(v, 4) for v in row])

    print("\nDIRECTIONS RANKED BY EXPLAINED VARIATION")
    for idx, (val, vec) in enumerate(pairs, start=1):
        pct = (max(0.0, val) / tot * 100.0) if tot > 1e-12 else (100.0 / d)
        print(f"  Axis {idx}: strength {val:.4f} ({pct:.2f}%) | direction {[round(v, 4) for v in vec]}")

    top_vecs = [p[1] for p in pairs[:k]]
    print(f"\nLOWER-DIMENSION VIEW  |  {k} direction(s)")
    for i, row in enumerate(Xc, start=1):
        proj = [round(sum(row[j] * top_vecs[c][j] for j in range(d)), 4) for c in range(k)]
        print(f"  Observation {i}: {proj}")


if __name__ == "__main__":
    main()
