"""
Metric validation: does the composite score reflect REAL quality, or is it
just a number?

Method: perturbation testing (the same idea eval teams use to sanity-check
LLM judges and reward models). We take every gold reply -- which is by
definition a 5/5 answer -- and create deliberately corrupted variants, each
simulating a specific real-world failure mode:

  wrong_entities   every order ID / amount / email replaced with a wrong one
                   (the reply LOOKS perfect but would tell the customer the
                   wrong refund amount -- the worst failure in a real inbox)
  truncated        first sentence only (incomplete resolution)
  wrong_tone       apology stripped / replaced with curt corporate boilerplate
  off_topic        a fluent, polite reply to a DIFFERENT email entirely
  generic          pure boilerplate ("we value your feedback...") with no specifics

A trustworthy metric must score the gold reply ABOVE every corrupted variant
of the same email. We report:
  - pairwise ranking accuracy: % of (gold, corrupted) pairs ranked correctly
  - per-perturbation mean score drop: how much each failure mode is penalized

This runs fully offline (uses the deterministic metric components; the LLM
judge is excluded here so validation itself is reproducible with zero keys).

Run: python src/validate_metric.py
"""

import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from evaluator import content_similarity, entity_score, tone_match, composite_from_parts, _judge_offline, detect_hallucinations  # noqa: E402

GENERIC_REPLY = ("Thank you for contacting us. We value your feedback and take all "
                 "inquiries seriously. A member of our team will review your message "
                 "and respond in due course. We appreciate your patience.")

CURT_REPLY_PREFIX = "Per our policy, "


def perturb_wrong_entities(gold: str, entities: list) -> str:
    out = gold
    for e in entities:
        if e.startswith("#"):
            fake = "#99999"
        elif e.startswith("$"):
            fake = "$13.37"
        elif "@" in e:
            fake = "wrong.person@example.com"
        elif re.fullmatch(r"\d+%", e):
            fake = "5%"
        else:
            fake = "REDACTED"
        out = re.sub(re.escape(e), fake, out, flags=re.IGNORECASE)
    return out


def perturb_truncate(gold: str) -> str:
    return gold.split(".")[0] + "."


def perturb_wrong_tone(gold: str) -> str:
    stripped = re.sub(r"(?i)(i'm sorry|sorry|apolog\w+|thank you so much|wonderful|thrilled)[^,.]*[,.]?\s*", "", gold)
    return CURT_REPLY_PREFIX + stripped.strip().lstrip(",. ").capitalize()


def perturb_generic(_gold: str) -> str:
    return GENERIC_REPLY


PERTURBATIONS = {
    "wrong_entities": lambda item: perturb_wrong_entities(item["gold_reply"], item["entities"]),
    "truncated": lambda item: perturb_truncate(item["gold_reply"]),
    "wrong_tone": lambda item: perturb_wrong_tone(item["gold_reply"]),
    "generic": lambda item: perturb_generic(item["gold_reply"]),
    # off_topic is built in run(): the gold reply of a different email
}


def score_offline(item: dict, candidate: str) -> float:
    sim = content_similarity(candidate, item["gold_reply"])
    ent = entity_score(candidate, item["entities"])["score"]
    tone = tone_match(candidate, item["gold_tone"])
    judge = _judge_offline(candidate, item["gold_reply"], item["entities"])["score"]
    halluc = detect_hallucinations(candidate, item["body"], item["entities"])
    return composite_from_parts(sim, ent, tone, judge, len(halluc))


def run(dataset_path: str = None) -> dict:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = dataset_path or os.path.join(root, "data", "dataset.json")
    with open(dataset_path) as f:
        dataset = json.load(f)

    pair_results = []  # (perturbation, gold_score, corrupted_score, ranked_correctly)
    for idx, item in enumerate(dataset):
        gold_score = score_offline(item, item["gold_reply"])
        variants = {name: fn(item) for name, fn in PERTURBATIONS.items()}
        # off_topic: gold reply of the next email (different category preferred)
        other = dataset[(idx + 7) % len(dataset)]
        variants["off_topic"] = other["gold_reply"]

        for name, corrupted_text in variants.items():
            if corrupted_text.strip() == item["gold_reply"].strip():
                continue  # perturbation was a no-op for this item (e.g. no entities)
            c_score = score_offline(item, corrupted_text)
            pair_results.append({
                "id": item["id"], "perturbation": name,
                "gold_score": round(gold_score, 3),
                "corrupted_score": round(c_score, 3),
                "ranked_correctly": gold_score > c_score,
            })

    total = len(pair_results)
    correct = sum(1 for p in pair_results if p["ranked_correctly"])
    by_pert = {}
    for name in list(PERTURBATIONS.keys()) + ["off_topic"]:
        rows = [p for p in pair_results if p["perturbation"] == name]
        if not rows:
            continue
        by_pert[name] = {
            "n": len(rows),
            "ranking_accuracy": round(sum(r["ranked_correctly"] for r in rows) / len(rows), 3),
            "mean_score_drop": round(statistics.mean(r["gold_score"] - r["corrupted_score"] for r in rows), 3),
        }

    summary = {
        "total_pairs": total,
        "overall_ranking_accuracy": round(correct / total, 3),
        "by_perturbation": by_pert,
    }

    print("=== Metric validation (perturbation test) ===")
    print(f"Pairs tested: {total} | gold ranked above corrupted: {correct} "
          f"({summary['overall_ranking_accuracy']:.1%})\n")
    print(f"{'perturbation':<16} {'n':>3} {'ranking_acc':>12} {'mean_drop':>10}")
    for name, s in by_pert.items():
        print(f"{name:<16} {s['n']:>3} {s['ranking_accuracy']:>12.1%} {s['mean_score_drop']:>10.3f}")

    out_path = os.path.join(root, "metric_validation.json")
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "pairs": pair_results}, f, indent=2)
    print(f"\nDetail written to {out_path}")
    return summary


if __name__ == "__main__":
    run()
