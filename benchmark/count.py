"""Counts the model benchmark again from the files in data/ and prints the tables of README.md: python benchmark/count.py"""
import csv
import os
from collections import Counter

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MODELS = ["Opus", "Neon", "Fable", "Carbon", "Astra", "Sonnet"]


def read(name):
    with open(os.path.join(DATA, name), encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def alone():
    """Test 1: sum over the 25 public tests, as scored by Codeforces."""
    rows = read("alone.csv")
    return {m: sum(float(r[m]) for r in rows) for m in rows[0] if m != "public_test"}


def together(last_step=99):
    """Test 2: every step of the score is split over its parts. Half to the idea, half to the one who made it work.
    Result per model: (half and half, all to the idea, all to the one who made it work)."""
    rows = [r for r in read("points.csv") if int(r["step"]) <= last_step]
    weight = Counter()
    for r in rows: weight[r["step"]] += float(r["weight"])
    idea, work = Counter(), Counter()
    for r in rows:
        x = (float(r["score_after"]) - float(r["score_before"])) * float(r["weight"]) / weight[r["step"]]
        idea[r["idea_from"]] += x
        work[r["made_to_work_by"]] += x
    return {m: ((idea[m] + work[m]) / 2, idea[m], work[m]) for m in MODELS}


def promises():
    """Test 3: what happened when a promise was tested a second time. "unclear" (second test too noisy) is not counted."""
    c = Counter((r["model"], r["result"]) for r in read("promises.csv"))
    return {m: tuple(c[m, k] for k in ("held", "smaller", "wrong")) for m in MODELS}


def hours(column):
    return {r["model"]: float(r[column]) for r in read("hours.csv")}


if __name__ == "__main__":
    a = alone()
    print("Test 1, alone: score on 25 public tests, difference to our old solver")
    for m in sorted((m for m in a if m != "old_solver"), key=lambda m: -a[m]): print(f"  {m:7} {a[m]:7.2f} {a[m] - a['old_solver']:+7.2f}")
    t, h = together(), hours("hours_all")
    total = sum(v[0] for v in t.values())
    print(f"Test 2, together: {total:.1f} points (range = the other two ways to split shared work), hours")
    for m, v in t.items(): print(f"  {m:7} {v[0]:5.1f} ({min(v):.1f} to {max(v):.1f}) {100 * v[0] / total:3.0f}% {h[m]:6.0f} h")
    t, h = together(last_step=9), hours("hours_dec15_to_17")
    print("  Points per 10 hours, December 15 to 17: half and half, idea, made it work")
    for m, v in t.items(): print("  %-7s %4.1f %4.1f %4.1f" % (m, *(10 * x / h[m] for x in v)))
    print("Test 3, promises: held, smaller, wrong")
    p = promises()
    for m, v in p.items(): print("  %-7s %2d %2d %2d" % (m, *v))
    print("  all     %2d of %d held" % (sum(v[0] for v in p.values()), sum(map(sum, p.values()))))
