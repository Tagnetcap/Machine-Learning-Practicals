"""Random Forest Classifier (Bootstrap Aggregation) - From Scratch."""
import math
import random
from collections import Counter


def gini(labels):
    n = len(labels)
    return 1.0 - sum((c / n) ** 2 for c in Counter(labels).values()) if n else 0.0


def is_numeric(vals):
    try:
        return all(math.isfinite(float(v)) for v in vals)
    except ValueError:
        return False


def build_rf_tree(rows, labels, feats, num_flags, k_feats, depth=0):
    if len(set(labels)) == 1 or depth >= 6 or len(rows) < 2:
        return Counter(labels).most_common(1)[0][0]

    best_g, best_split = gini(labels), None
    for f in random.sample(feats, min(k_feats, len(feats))):
        if num_flags[f]:
            vals = sorted(set(float(r[f]) for r in rows))
            for i in range(len(vals) - 1):
                th = (vals[i] + vals[i + 1]) / 2.0
                l = [idx for idx, r in enumerate(rows) if float(r[f]) <= th]
                r_ = [idx for idx, r in enumerate(rows) if float(r[f]) > th]
                if l and r_:
                    g = (len(l) * gini([labels[k] for k in l]) + len(r_) * gini([labels[k] for k in r_])) / len(rows)
                    if g < best_g:
                        best_g, best_split = g, ("num", f, th, (l, r_))
        else:
            groups = {}
            for idx, r in enumerate(rows):
                groups.setdefault(r[f], []).append(idx)
            if len(groups) > 1:
                g = sum((len(ix) / len(rows)) * gini([labels[k] for k in ix]) for ix in groups.values())
                if g < best_g:
                    best_g, best_split = g, ("cat", f, None, groups)

    if not best_split:
        return Counter(labels).most_common(1)[0][0]

    kind, f, th, part = best_split
    if kind == "num":
        l, r_ = part
        return (f, th,
                build_rf_tree([rows[i] for i in l], [labels[i] for i in l], feats, num_flags, k_feats, depth + 1),
                build_rf_tree([rows[i] for i in r_], [labels[i] for i in r_], feats, num_flags, k_feats, depth + 1))
    return (f, Counter(labels).most_common(1)[0][0],
            {v: build_rf_tree([rows[i] for i in ix], [labels[i] for i in ix], feats, num_flags, k_feats, depth + 1) for v, ix in part.items()})


def predict_tree(node, sample):
    if isinstance(node, str):
        return node
    if isinstance(node[1], float):
        return predict_tree(node[2] if float(sample[node[0]]) <= node[1] else node[3], sample)
    return predict_tree(node[2].get(sample[node[0]], node[1]), sample)


def main():
    print("=== Random Forest Classifier ===")
    random.seed(42)
    n = max(2, int(input("Number of records: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [F{j + 1}]: ").strip() or f"F{j + 1}" for j in range(d)]
    target = input("Target name [Class]: ").strip() or "Class"

    rows, labels = [], []
    for i in range(n):
        toks = input(f"  Record {i + 1} ({', '.join(names)}, {target}): ").replace(",", " ").split()
        rows.append(toks[:d])
        labels.append(toks[d])

    n_trees = max(1, int(input("Number of trees [5]: ") or 5))
    num_flags = [is_numeric([r[j] for r in rows]) for j in range(d)]
    k_feats = max(1, int(math.sqrt(d)))

    forest = []
    for t in range(n_trees):
        idx = [random.randrange(n) for _ in range(n)]
        print(f"  Tree {t + 1} bootstrap indices: {[i + 1 for i in idx]}")
        forest.append(build_rf_tree([rows[i] for i in idx], [labels[i] for i in idx], list(range(d)), num_flags, k_feats))

    sample = input(f"\nEnter new sample ({', '.join(names)}): ").replace(",", " ").split()
    votes = [predict_tree(tree, sample) for tree in forest]
    print("Tree predictions:", votes)
    print(f"Vote summary: {dict(Counter(votes))}")
    print(f"Final Predicted {target} = {Counter(votes).most_common(1)[0][0]}")


if __name__ == "__main__":
    main()
