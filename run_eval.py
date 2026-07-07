"""
End-to-end runner (v2).

Per email: leave-one-out hybrid retrieval -> grounded generation -> 5-dimension
evaluation (+ hallucination detection, confidence, review flag), with per-stage
latency. Reports per-response scores, overall aggregate, per-category and
per-provenance breakdowns, retrieval quality (Recall@k, MRR), and writes an
error-analysis report of the worst cases with named failure reasons.

Usage:
    python run_eval.py                          # fully offline, zero keys
    ANTHROPIC_API_KEY=... python run_eval.py    # live generation + judge
    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... python run_eval.py  # cross-provider judging
    python run_eval.py --limit 10               # smoke run
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from retrieval import EmailRetriever, evaluate_retrieval  # noqa: E402
from generator import generate_reply  # noqa: E402
from evaluator import evaluate_response  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "data", "dataset.json")) as f:
        dataset = json.load(f)

    retriever = EmailRetriever(dataset)
    print("Evaluating retrieval quality (category-labels as relevance)...")
    retrieval_metrics = evaluate_retrieval(retriever, dataset)
    print("  " + json.dumps(retrieval_metrics))

    items = dataset[: args.limit] if args.limit else dataset
    have_a = bool(os.environ.get("ANTHROPIC_API_KEY"))
    have_o = bool(os.environ.get("OPENAI_API_KEY"))
    print(f"\nRunning {len(items)} examples (anthropic={'yes' if have_a else 'no'}, "
          f"openai={'yes' if have_o else 'no'})\n")
    print(f"{'id':<22} {'comp':>5} {'conf':>5} {'sim':>5} {'ent':>5} {'tone':>5} "
          f"{'judge':>5} {'hall':>4} {'flag':>4}  src")
    print("-" * 88)

    results = []
    lat = {"retrieval": [], "generation": [], "evaluation": []}
    for item in items:
        t0 = time.perf_counter()
        exemplars = retriever.retrieve(item["subject"], item["body"], k=3, exclude_id=item["id"])
        t1 = time.perf_counter()
        gen = generate_reply(item["subject"], item["body"], exemplars,
                             entities=item["entities"], tone_hint=item["gold_tone"])
        t2 = time.perf_counter()
        scores = evaluate_response(item["body"], gen["reply"], item["gold_reply"],
                                   item["entities"], item["gold_tone"],
                                   generator_source=gen["source"],
                                   retrieval_top_sim=exemplars[0]["similarity"] if exemplars else 0.0)
        t3 = time.perf_counter()
        lat["retrieval"].append(t1 - t0)
        lat["generation"].append(t2 - t1)
        lat["evaluation"].append(t3 - t2)
        record = {"id": item["id"], "category": item["category"],
                  "provenance": item["provenance"],
                  "email_subject": item["subject"], "email_body": item["body"],
                  "retrieved_exemplars": gen["exemplar_ids"],
                  "retrieval_top_similarity": round(exemplars[0]["similarity"], 3) if exemplars else 0,
                  "generated_reply": gen["reply"], "generation_source": gen["source"],
                  "gold_reply": item["gold_reply"],
                  "latency_ms": {"retrieval": round((t1 - t0) * 1000, 1),
                                 "generation": round((t2 - t1) * 1000, 1),
                                 "evaluation": round((t3 - t2) * 1000, 1)},
                  **scores}
        results.append(record)
        conf_label = "Manual review required" if scores["needs_human_review"] else "Auto-sendable"
        print(f"{item['id']:<22} {scores['composite_score']:>5.3f} {scores['confidence']:>5.2f} "
              f"{scores['content_similarity']:>5.3f} {scores['entity_score']:>5.3f} "
              f"{scores['tone_match']:>5.3f} {scores['llm_judge_score']:>5.2f} "
              f"{len(scores['hallucinated_facts']):>4} "
              f"{'REV' if scores['needs_human_review'] else 'ok':>4}  {gen['source']}")
        record["confidence_label"] = f"Confidence = {scores['confidence']:.2f} -> {conf_label}"

    comps = [r["composite_score"] for r in results]
    aggregate = {
        "n_examples": len(results),
        "mean_composite": round(statistics.mean(comps), 3),
        "median_composite": round(statistics.median(comps), 3),
        "min_composite": round(min(comps), 3),
        "max_composite": round(max(comps), 3),
        "stdev_composite": round(statistics.pstdev(comps), 3),
        "mean_confidence": round(statistics.mean(r["confidence"] for r in results), 3),
        "pct_flagged_for_review": round(sum(r["needs_human_review"] for r in results) / len(results), 3),
        "total_hallucinated_facts": sum(len(r["hallucinated_facts"]) for r in results),
        "mean_entity_score": round(statistics.mean(r["entity_score"] for r in results), 3),
        "mean_llm_judge": round(statistics.mean(r["llm_judge_score"] for r in results), 3),
        "latency_ms_mean": {k: round(statistics.mean(v) * 1000, 1) for k, v in lat.items()},
    }
    breakdowns = {}
    for field in ("category", "provenance"):
        groups = {}
        for r in results:
            groups.setdefault(r[field], []).append(r["composite_score"])
        breakdowns[field] = {g: round(statistics.mean(v), 3) for g, v in sorted(groups.items())}

    print("\n=== Confidence-gated routing (what Hiver would actually ship) ===")
    for r in results[:5]:
        print(f"  {r['id']:<22} {r['confidence_label']}")
    if len(results) > 5:
        print(f"  ... ({len(results) - 5} more in results.json)")
    n_auto = sum(1 for r in results if not r["needs_human_review"])
    print(f"  Summary: {n_auto}/{len(results)} responses would auto-send; "
          f"{len(results) - n_auto} routed to a human ({aggregate.get('pct_flagged_for_review', 0):.1%} of traffic)")

    print("\n=== Overall system score ===")
    print(json.dumps(aggregate, indent=2))
    print("\n=== By category ===", json.dumps(breakdowns["category"], indent=2))
    print("=== By provenance (hand vs synthetic) ===", json.dumps(breakdowns["provenance"], indent=2))

    # ---- error analysis report ----
    def failure_reasons(r):
        reasons = []
        if r["entities_missing"]:
            reasons.append(f"missing entities: {r['entities_missing']}")
        if r["entities_near_miss"]:
            reasons.append(f"NEAR-MISS wrong numbers: {r['entities_near_miss']}")
        if r["hallucinated_facts"]:
            reasons.append(f"hallucinated: {[h['fact'] for h in r['hallucinated_facts']]}")
        if r["tone_match"] < 0.5:
            reasons.append("tone below expected register")
        if r["content_similarity"] < 0.25:
            reasons.append("low overlap with gold (possibly off-approach)")
        if r["llm_judge_score"] < 3.5:
            reasons.append(f"judge: {r['llm_judge_justification'][:120]}")
        return reasons or ["(no rule-level failure; below-average composite only)"]

    worst = sorted(results, key=lambda r: r["composite_score"])[:10]
    lines = ["# Error analysis: 10 weakest responses\n",
             "Auto-generated by run_eval.py. Each case lists rule-level failure reasons\n"
             "so a reviewer can see WHY a score is low, not just that it is.\n"]
    for r in worst:
        lines += [f"\n## {r['id']}  (composite {r['composite_score']}, confidence {r['confidence']}, "
                  f"{'FLAGGED FOR REVIEW' if r['needs_human_review'] else 'not flagged'})",
                  f"- category: {r['category']} | provenance: {r['provenance']} | generator: {r['generation_source']}",
                  f"- email: {r['email_body'][:160]}",
                  f"- generated: {r['generated_reply'][:200]}",
                  "- failure reasons: " + "; ".join(failure_reasons(r))]
    with open(os.path.join(root, "error_analysis.md"), "w") as f:
        f.write("\n".join(lines))
    print("\nError analysis for 10 weakest -> error_analysis.md")

    with open(os.path.join(root, "results.json"), "w") as f:
        json.dump({"retrieval_metrics": retrieval_metrics, "per_response": results,
                   "aggregate": aggregate, "breakdowns": breakdowns}, f, indent=2)
    print("Full results -> results.json")


if __name__ == "__main__":
    main()
