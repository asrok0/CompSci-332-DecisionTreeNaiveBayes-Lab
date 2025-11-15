import math
from collections import Counter, defaultdict
import pprint


# S1 = Headache, S2 = Fever, S3 = Flu Status

data = [
    ("Yes", "Yes", "No"),
    ("No", "No", "No"),
    ("Yes", "No", "No"),
    ("No", "Yes", "Yes"),
    ("Yes", "Yes", "Yes"),
    ("No", "No", "No"),
    ("Yes", "Yes", "Yes"),
    ("No", "Yes", "No"),
    ("Yes", "No", "No"),
    ("No", "No", "No")
]

attributes = ["S1", "S2"]

newPatients = [
    ("Yes", "Yes"),
    ("Yes", "No"),
    ("No", "Yes"),
    ("No", "No")
]


# Entropy

def entropy_from_counts(counts: Counter) -> float:
    total = sum(counts.values())

    if total == 0:
        return 0.0

    H = 0.0

    for c in counts.values():
        if c == 0:
            continue
        p = c/total
        H -= p*math.log2(p)

    return H

def entropy_of_labels(label_list):
    return entropy_from_counts(Counter(label_list))


# Conditional Entropy/Information Gain

def conditional_entropy(data, attr_index):
    total = len(data)
    partitions = defaultdict(list)

    for row in data:
        partitions[row[attr_index]].append(row)

    H_cond = 0.0

    for subset in partitions.values():
        labels = [r[2] for r in subset]
        H_cond += (len(subset)/total) * entropy_of_labels(labels)

    return H_cond, partitions

def information_gain(data, attr_index):
    H_full = entropy_of_labels([r[2] for r in data])
    H_cond, _ = conditional_entropy(data, attr_index)
    return H_full - H_cond


# Build Tree

def majority_label(rows):
    return Counter([r[2] for r in rows]).most_common(1)[0][0]

def build_tree(rows, remaining_attrs):
    labels = [r[2] for r in rows]

    if len(set(labels)) == 1:
        return labels[0]

    if not remaining_attrs:
        return majority_label(rows)

    attr_indices = {"S1": 0, "S2": 1}
    gains = {attr: information_gain(rows, attr_indices[attr]) for attr in remaining_attrs}
    best_attr = max(gains, key = gains.get)
    best_index = attr_indices[best_attr]

    tree = {best_attr: {}}
    values = set(r[best_index] for r in rows)

    for v in values:
        subset = [r for r in rows if r[best_index] == v]
        if not subset:
            tree[best_attr][v] = majority_label(rows)
        else:
            next_attrs = [a for a in remaining_attrs if a != best_attr]
            tree[best_attr][v] = build_tree(subset, next_attrs)

    return tree

def classify_tree(tree, sample):
    if isinstance(tree, str):
        return tree

    root_attr = next(iter(tree))
    idx = 0 if root_attr == "S1" else 1
    val = sample[idx]
    branch = tree[root_attr].get(val)

    if branch is None:
        return majority_label(data)

    return classify_tree(branch, sample)


#Naive Bayes

def train_naive_bayes(rows, laplace=0.0):
    total = len(rows)
    class_counts = Counter([r[2] for r in rows])
    priors = {c: class_counts[c]/total for c in class_counts}
    cond_counts = {c: {"S1": Counter(), "S2": Counter()} for c in class_counts}

    for r in rows:
        cls = r[2]
        cond_counts[cls]["S1"][r[0]] += 1
        cond_counts[cls]["S2"][r[1]] += 1

    cond_probs = {c: {"S1": {}, "S2": {}} for c in class_counts}

    for c in class_counts:
        n = class_counts[c]
        for attr in ["S1", "S2"]:
            for val in ["Yes", "No"]:
                cond_probs[c][attr][val] = (cond_counts[c][attr][val] + laplace) / (n + laplace*2)

    return priors, cond_probs

def classify_naive_bayes(priors, cond_probs, sample):
    scores = {}

    for cls in priors:
        score = priors[cls]
        score *= cond_probs[cls]["S1"][sample[0]]
        score *= cond_probs[cls]["S2"][sample[1]]
        scores[cls] = score

    return max(scores, key = scores.get)


# Run and Print

if __name__ == "__main__":

    # Part 1
    print("--- Part 1: Decision Tree Construction ---\n")
    full_labels = [r[2] for r in data]
    H_full = entropy_of_labels(full_labels)
    print(f"1) Entropy H(Flu) = {H_full:.6f} bits\n")

    print("2) Conditional Entropy and Information Gain for each attribute:")
    for i, attr in enumerate(attributes):
        H_cond, partitions = conditional_entropy(data, i)
        IG = H_full - H_cond
        print(f"Attribute: {attr}")
        print(f"  Conditional Entropy H(Flu|{attr}) = {H_cond:.6f} bits")
        print(f"  Information Gain IG({attr}) = {IG:.6f} bits")
        for val, rows in partitions.items():
            print(f"    {attr} = {val}: {len(rows)} samples, Flu counts = {Counter([r[2] for r in rows])}")
        print()

    root_attr = "S1" if information_gain(data, 0) > information_gain(data, 1) else "S2"
    print(f"3) Root chosen by highest IG: {root_attr}\n")

    tree = build_tree(data, attributes.copy())
    print("4) Final tree (text):")
    pprint.pprint(tree)
    print()

    print("5) Final Tree (readable):")

    def pretty_print_tree(t, indent = 0):
        if isinstance(t, str):
            print(" " * indent + f"-> Leaf: Flu = {t}")
            return
        root = next(iter(t))
        print(" " * indent + f"[{root}]")
        for val, subtree in t[root].items():
            print(" " * (indent+1) + f"if {root} == {val}:")
            pretty_print_tree(subtree, indent+2)

    pretty_print_tree(tree)
    print("\n" + "="*60 + "\n")


    # Part 2
    print("--- Part 2: Classify new queries using Decision Tree ---")
    for i, q in enumerate(newPatients, start=1):
        pred = classify_tree(tree, q)
        print(f"Q{i} {q} -> Predicted Flu Status: {pred}")
    print("\n" + "="*60 + "\n")


    #Part 3
    print("--- Part 3: Naive Bayes ---")
    priors, cond_probs = train_naive_bayes(data, laplace = 0.0)

    print("1) Prior Probabilities:")
    for cls, p in priors.items():
        print(f"  P(Flu={cls}) = {p:.4f}")
    print()

    print("2) Conditional Probabilities P(attr=value | class): ")
    for cls in cond_probs:
        print(f"  Given Flu = {cls}:")
        for attr in ["S1", "S2"]:
            print(f"    {attr}: Yes = {cond_probs[cls][attr]['Yes']:.4f}, No = {cond_probs[cls][attr]['No']:.4f}")
    print()

    print("3) Classify New Patients:")
    for i, q in enumerate(newPatients, start=1):
        pred = classify_naive_bayes(priors, cond_probs, q)
        print(f"Q{i} {q} -> Predicted: {pred}")
    print()

    print("4) Compare Naive Bayes to Decision Tree:")
    for i, q in enumerate(newPatients, start=1):
        dt_pred = classify_tree(tree, q)
        nb_pred = classify_naive_bayes(priors, cond_probs, q)
        match = "SAME" if dt_pred == nb_pred else "DIFFER"
        print(f"Q{i} {q}: Decision Tree = {dt_pred}, Naive Bayes = {nb_pred} -> {match}")