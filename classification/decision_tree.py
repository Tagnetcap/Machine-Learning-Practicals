"""Decision Tree Classifier (ID3 Entropy & Information Gain) - From Scratch."""
import math
from collections import Counter


def entropy(labels):
    n = len(labels)
    return -sum((c / n) * math.log2(c / n) for c in Counter(labels).values() if c > 0)


def is_numeric(vals):
    try:
        return all(math.isfinite(float(v)) for v in vals)
    except ValueError:
        return False


def build_tree(rows, labels, feats, names, num_flags, depth=0):
    if len(set(labels)) == 1 or not feats or depth >= 8:
        return Counter(labels).most_common(1)[0][0]

    parent_ent = entropy(labels)
    best_gain, best_split = -1.0, None

    for f in feats:
        if num_flags[f]:
            vals = sorted(set(float(r[f]) for r in rows))
            for i in range(len(vals) - 1):
                th = (vals[i] + vals[i + 1]) / 2.0
                left = [idx for idx, r in enumerate(rows) if float(r[f]) <= th]
                right = [idx for idx, r in enumerate(rows) if float(r[f]) > th]
                if not left or not right:
                    continue
                g = parent_ent - (len(left) * entropy([labels[k] for k in left]) + len(right) * entropy([labels[k] for k in right])) / len(rows)
                if g > best_gain:
                    best_gain, best_split = g, ("num", f, th, (left, right))
        else:
            groups = {}
            for idx, r in enumerate(rows):
                groups.setdefault(r[f], []).append(idx)
            if len(groups) < 2:
                continue
            g = parent_ent - sum((len(ix) / len(rows)) * entropy([labels[k] for k in ix]) for ix in groups.values())
            if g > best_gain:
                best_gain, best_split = g, ("cat", f, None, groups)
        if depth == 0 and best_split and best_split[1] == f:
            print(f"  Root IG({names[f]}) = {best_gain:.4f}")

    if not best_split or best_gain <= 1e-12:
        return Counter(labels).most_common(1)[0][0]

    kind, f, th, part = best_split
    if kind == "num":
        l_idx, r_idx = part
        return (names[f], f, th,
                build_tree([rows[i] for i in l_idx], [labels[i] for i in l_idx], feats, names, num_flags, depth + 1),
                build_tree([rows[i] for i in r_idx], [labels[i] for i in r_idx], feats, names, num_flags, depth + 1))

    rem = [x for x in feats if x != f]
    branches = {val: build_tree([rows[i] for i in ix], [labels[i] for i in ix], rem, names, num_flags, depth + 1) for val, ix in part.items()}
    return (names[f], f, Counter(labels).most_common(1)[0][0], branches)


def predict(node, sample):
    if isinstance(node, str):
        return node
    if isinstance(node[2], float):
        return predict(node[3] if float(sample[node[1]]) <= node[2] else node[4], sample)
    return predict(node[3].get(sample[node[1]], node[2]), sample)


def main():
    print("=== Decision Tree Classifier (ID3) ===")
    n = max(2, int(input("Number of records: ")))
    d = max(1, int(input("Number of features: ")))
    names = [input(f"  Feature {j + 1} [F{j + 1}]: ").strip() or f"F{j + 1}" for j in range(d)]
    target = input("Target name [Class]: ").strip() or "Class"

    rows, labels = [], []
    for i in range(n):
        toks = input(f"  Record {i + 1} ({', '.join(names)}, {target}): ").replace(",", " ").split()
        rows.append(toks[:d])
        labels.append(toks[d])

    num_flags = [is_numeric([r[j] for r in rows]) for j in range(d)]
    print(f"\nParent Entropy H(S) = {entropy(labels):.4f}")
    tree = build_tree(rows, labels, list(range(d)), names, num_flags)
    print("Tree:", tree)

    acc = sum(1 for r, y in zip(rows, labels) if predict(tree, r) == y) / n * 100
    print(f"Training Accuracy = {acc:.2f}%")

    sample = input(f"\nEnter new sample ({', '.join(names)}): ").replace(",", " ").split()
    print(f"Predicted {target} = {predict(tree, sample)}")


if __name__ == "__main__":
    main()
