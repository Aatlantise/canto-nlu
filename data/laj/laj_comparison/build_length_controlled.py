"""Build a length-controlled subset of the comparison LAJ test set.

In most pairs the acceptable (reference) sentence is longer than the unacceptable (MT) one, so
a "pick the longer sentence" baseline scores ~82% on comparison_test.jsonl. This script keeps
pairs so that, for every absolute character-length difference k, there are equally many pairs
where the reference is longer by k as pairs where it is shorter by k (pairs with equal lengths
are all kept). Any rule that only looks at the two lengths then scores 50% on the subset:
picking the longer or the shorter sentence, at any threshold on the difference.

Large differences are rare on the "reference shorter" side, so they are matched within bins
instead of exactly (see BINS). Where one side has more pairs, a seeded random sample is kept.

usage: python build_length_controlled.py [--input comparison_test.jsonl] [--output ...] [--seed 42]
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

# |length difference| -> matching bin. Exact up to 9 characters, then coarser.
BINS = [(10, 14), (15, 19), (20, 29), (30, 10**9)]


def length_bin(k):
    for lo, hi in BINS:
        if lo <= k <= hi:
            return f"{lo}-{hi}"
    return str(k)


def ref_minus_mt(pair):
    """Character length of the acceptable sentence minus that of the unacceptable one."""
    a, b = len(pair["sentence1"]), len(pair["sentence2"])
    return a - b if pair["label"] == 1 else b - a


def length_baseline_accuracy(pairs):
    """Accuracy of picking the longer sentence; a tie counts as a coin flip (0.5)."""
    if not pairs:
        return 0.0
    score = sum(1.0 if d > 0 else 0.5 if d == 0 else 0.0 for d in map(ref_minus_mt, pairs))
    return score / len(pairs)


def build(pairs, seed=42):
    rng = random.Random(seed)
    groups = defaultdict(lambda: {"longer": [], "shorter": []})
    kept = []
    for p in pairs:
        d = ref_minus_mt(p)
        if d == 0:
            kept.append(p)  # length gives no signal
        else:
            groups[length_bin(abs(d))]["longer" if d > 0 else "shorter"].append(p)
    for g in groups.values():
        n = min(len(g["longer"]), len(g["shorter"]))
        kept += rng.sample(g["longer"], n) + rng.sample(g["shorter"], n)
    return sorted(kept, key=lambda p: p["id"])


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=here / "comparison_test.jsonl")
    ap.add_argument("--output", type=Path, default=here / "comparison_test_length_controlled.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with args.input.open(encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    subset = build(pairs, args.seed)
    with args.output.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in subset)

    labels = [p["label"] for p in subset]
    print(f"full set: {len(pairs)} pairs, pick-longer accuracy {length_baseline_accuracy(pairs):.3f}")
    print(f"subset:   {len(subset)} pairs, pick-longer accuracy {length_baseline_accuracy(subset):.3f}")
    print(f"subset labels: 1 = {labels.count(1)}, 2 = {labels.count(2)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
