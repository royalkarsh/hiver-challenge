"""
Human-correlation harness: the gold-standard validation the perturbation test
cannot provide.

Perturbation testing (validate_metric.py) proves the metric penalizes KNOWN
failure modes; it cannot prove the metric agrees with human judgment on
ordinary outputs. This tool closes that gap:

  1. Samples N responses from results.json (stratified across the score range,
     so raters see good, middling, and weak outputs -- not a random blob).
  2. Presents each (email, generated reply) pair in the terminal WITHOUT
     showing the metric's score (blind rating), collects a 1-5 rating.
  3. Computes Pearson and Spearman correlation (implemented from scratch, no
     scipy) between human ratings and the composite metric.
  4. Appends each rater's session to human_eval.json so multiple raters
     accumulate; with 2+ raters it also reports inter-rater correlation,
     which upper-bounds how well ANY metric can correlate.

Run AFTER run_eval.py:  python src/human_eval.py --n 20
Honest status: this repo ships the harness and protocol; correlations require
actual human sessions, which do not fit in the challenge window. That is
stated plainly in the README rather than simulated.
"""

import argparse
import json
import os


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx = sum((a - mx) ** 2 for a in x) ** 0.5
    vy = sum((b - my) ** 2 for b in y) ** 0.5
    return cov / (vx * vy) if vx and vy else 0.0


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    return pearson(_ranks(x), _ranks(y))


def stratified_sample(results, n):
    ordered = sorted(results, key=lambda r: r["composite_score"])
    if n >= len(ordered):
        return ordered
    step = len(ordered) / n
    return [ordered[int(i * step)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--rater", type=str, default="rater_1")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results.json")) as f:
        results = json.load(f)["per_response"]

    sample = stratified_sample(results, args.n)
    ratings = []
    print(f"\nBlind rating session: {len(sample)} responses. Rate each suggested reply 1-5.")
    print("5 = agent could send as-is; 3 = usable after edits; 1 = misleading/off-topic.\n")
    for i, r in enumerate(sample, 1):
        print(f"--- {i}/{len(sample)} ---")
        print(f"EMAIL: {r['email_body']}\n")
        print(f"SUGGESTED REPLY: {r['generated_reply']}\n")
        while True:
            raw = input("Your rating (1-5): ").strip()
            try:
                val = float(raw)
                if 1 <= val <= 5:
                    break
            except ValueError:
                pass
            print("Enter a number 1-5.")
        ratings.append({"id": r["id"], "human": val, "metric": r["composite_score"],
                        "judge": r["llm_judge_score"]})
        print()

    h = [x["human"] for x in ratings]
    m = [x["metric"] for x in ratings]
    j = [x["judge"] for x in ratings]
    session = {
        "rater": args.rater, "n": len(ratings), "ratings": ratings,
        "pearson_metric_vs_human": round(pearson(m, h), 3),
        "spearman_metric_vs_human": round(spearman(m, h), 3),
        "pearson_judge_vs_human": round(pearson(j, h), 3),
    }
    print("=== Correlation with human judgment ===")
    print(json.dumps({k: v for k, v in session.items() if k != "ratings"}, indent=2))

    path = os.path.join(root, "human_eval.json")
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            existing = json.load(f)
    existing.append(session)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)
    if len(existing) >= 2:
        common = set.intersection(*[{r["id"] for r in s["ratings"]} for s in existing])
        if len(common) >= 5:
            vecs = []
            for s in existing:
                d = {r["id"]: r["human"] for r in s["ratings"]}
                vecs.append([d[i] for i in sorted(common)])
            print(f"Inter-rater Pearson (first two raters, {len(common)} shared items): "
                  f"{round(pearson(vecs[0], vecs[1]), 3)}")
    print(f"Session saved to {path}")


if __name__ == "__main__":
    main()
