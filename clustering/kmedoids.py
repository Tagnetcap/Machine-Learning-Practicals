"""K-Medoids Clustering (PAM) - From Scratch."""
import math


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def total_cost(dmat, medoids):
    assign = [min(medoids, key=lambda m: dmat[i][m]) for i in range(len(dmat))]
    cost = sum(dmat[i][assign[i]] for i in range(len(dmat)))
    return assign, cost


def main():
    print("=== K-Medoids Clustering (PAM) ===")
    n = max(2, int(input("Number of points: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Point {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    k = max(1, min(n, int(input(f"Number of clusters K (1 to {n}): "))))

    dmat = [[dist(points[i], points[j]) for j in range(n)] for i in range(n)]
    medoids = list(range(k))
    assign, cost = total_cost(dmat, medoids)
    print(f"\nInitial Medoids = {[m + 1 for m in medoids]} | Cost = {cost:.4f}")

    for it in range(1, 51):
        best_m, best_c = None, cost
        for pos in range(k):
            for cand in [i for i in range(n) if i not in medoids]:
                trial = medoids[:]
                trial[pos] = cand
                _, c = total_cost(dmat, trial)
                if c < best_c - 1e-9:
                    best_c, best_m = c, trial
        if not best_m:
            print(f"Converged at iteration {it}.")
            break
        medoids = best_m
        assign, cost = total_cost(dmat, medoids)
        print(f"Iteration {it}: Medoids = {[m + 1 for m in medoids]} | Cost = {cost:.4f}")

    print("\nFinal Clusters:")
    for idx, m in enumerate(medoids, start=1):
        members = [i + 1 for i in range(n) if assign[i] == m]
        print(f"  Cluster {idx} (Medoid P{m + 1}: {points[m]}): Points {members}")
    print(f"Final Total Cost = {cost:.4f}")


if __name__ == "__main__":
    main()
