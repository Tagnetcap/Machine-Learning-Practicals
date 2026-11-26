"""K-Medoids Clustering (PAM) - From Scratch."""
import math


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def total_cost(dmat, medoids):
    assign = [min(medoids, key=lambda m: dmat[i][m]) for i in range(len(dmat))]
    cost = sum(dmat[i][assign[i]] for i in range(len(dmat)))
    return assign, cost


def main():
    print("K-MEDOIDS  |  GROUPING AROUND REAL OBSERVATIONS")
    n = max(2, int(input("How many observations are available? ")))
    d = max(1, int(input("Dimensions recorded for each observation? ")))
    names = [input(f"  Label dimension {j + 1} [X{j + 1}]: ").strip() or f"X{j + 1}" for j in range(d)]

    points = [[float(v) for v in input(f"  Record {i + 1} ({', '.join(names)}): ").replace(",", " ").split()] for i in range(n)]
    k = max(1, min(n, int(input(f"Desired group count (1-{n}): "))))

    dmat = [[dist(points[i], points[j]) for j in range(n)] for i in range(n)]
    medoids = list(range(k))
    assign, cost = total_cost(dmat, medoids)
    print(f"\nStarting representatives: {[m + 1 for m in medoids]} | total distance {cost:.4f}")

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
            print(f"No better representative swap found after round {it}.")
            break
        medoids = best_m
        assign, cost = total_cost(dmat, medoids)
        print(f"Round {it:02} | representatives {[m + 1 for m in medoids]} | total distance {cost:.4f}")

    print("\nFINAL GROUPS")
    for idx, m in enumerate(medoids, start=1):
        members = [i + 1 for i in range(n) if assign[i] == m]
        print(f"  Group {idx} | representative record {m + 1}: {points[m]} | members {members}")
    print(f"Final distance total: {cost:.4f}")


if __name__ == "__main__":
    main()
