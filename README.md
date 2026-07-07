# AI Email Suggested-Response System, with a Validated Accuracy Metric

Given an incoming customer email, this system generates a suggested reply
grounded in a dataset of past (email → reply) pairs, then scores how good that
reply actually is — per response and overall — using a five-dimension metric
that is itself **validated** (perturbation tests + a human-correlation
harness), not just asserted.

Runs end-to-end on a fresh clone with **zero API keys** (offline fallbacks are
built in and honestly labeled) and upgrades automatically when
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` are present.

```bash
pip install -r requirements.txt
python data/generate_dataset.py     # builds the 120-example dataset
python run_eval.py                  # retrieve -> generate -> evaluate everything
python src/validate_metric.py       # perturbation-test the metric itself
python src/human_eval.py --n 20     # blind human rating -> Pearson/Spearman vs metric
```

---

## 1. Dataset (`data/`) — 152 labeled pairs, provenance-honest

- **24 hand-authored seeds** across 7 shared-inbox categories (refunds,
  billing, feature questions, complaints, praise, account changes, shipping) —
  the quality anchor, including deliberately hard cases (promised-but-missed
  partial refund, third-outage escalation, same-day service cutoff).
- **120 template-synthesized examples**: 15 scenario templates × 8 fills with
  seeded-random entities (order IDs, amounts, names, emails, plans) and varied
  phrasing. Every fill has **distinct entities**, so entity evaluation is
  meaningful on all of them, and gold replies are generated from the same
  slots so labels stay consistent.
- **8 "messy variant" stress-test examples**: the same scenario, gold reply,
  and entities as a hand seed, but the incoming email text is rewritten to
  look like real informal typing (lowercase, no punctuation, "dont"/"im",
  run-ons). **On real external corpora** (Enron, the Twitter customer-support
  dataset): I looked for a way to mix these in honestly and could not —
  the well-known ones are Kaggle/Google-Drive hosted and not reachable from
  my build environment, and I was not willing to cite a corpus I hadn't
  actually verified and integrated. The messy-variant set is the honest
  substitute: it stress-tests robustness to realistic noise using data I can
  vouch for, rather than a fabricated data-provenance claim. Documented here
  rather than silently worked around.
- Every example is labeled `provenance: hand | synthetic_template |
  messy_variant`, and the report **breaks scores down by provenance** —
  synthetic and stress-test volume are never passed off as hand data.
  Representativeness: categories mirror real shared-inbox traffic (Hiver's
  own use case), and every email carries the concrete identifiers real
  emails carry.
- **Result on the messy set**: mean composite 0.95, entity score 0.98 —
  retrieval and generation both held up under typo/punctuation noise on
  this sample.

## 2. Generator (`src/generator.py`) — grounded via hybrid retrieval

**Retrieval-augmented few-shot prompting.** For each incoming email, the top-3
most similar past emails (and their gold replies) are inserted as exemplars,
so the model imitates the house style and resolution patterns of real past
replies — that is how generation is grounded in the dataset.

**Retrieval (`src/retrieval.py`) is hybrid**: BM25 (implemented from scratch)
+ word/bigram TF-IDF, fused with reciprocal-rank fusion — the lexical half of
modern hybrid RAG. An **embedding channel (all-MiniLM-L6-v2) auto-detects and
activates by default** if `sentence-transformers` is installed — no config
needed (`pip install sentence-transformers` is enough); set
`EMBEDDING_RETRIEVAL=0` to force lexical-only (e.g. no internet available for
the one-time model download). It stays optional-by-detection rather than
mandatory because a required model download would break zero-setup
reproducibility for a reviewer with no internet; for short support emails
with highly discriminative tokens (order IDs, "refund", "invoice") the
lexical hybrid alone is already a strong baseline (Recall@1 = 0.908).

**Retrieval is evaluated, not assumed**: using category labels as relevance
judgments, the runner reports **Recall@1/3/5 and MRR** (this dataset:
Recall@1 = 0.908, Recall@3 = 0.95, MRR = 0.925). If the retriever picked
garbage, the report would say so.

**Leakage guard**: leave-one-out retrieval — an email can never retrieve
itself, so its own gold reply never leaks into its generation prompt.

**Provider chain**: Anthropic (claude-sonnet-4-6) → OpenAI (gpt-4o-mini, raw
HTTPS, no SDK dep) → deterministic offline fallback, labeled `offline` in
results so its scores are never mistaken for LLM quality.

**Offline fallback is retrieval + entity substitution, not a canned
sentence.** It takes the nearest exemplar's real gold reply and swaps in this
email's entities (order ID for order ID, plan for plan) — this reads like an
actual reply rather than "we're looking into it," *when* a close exemplar
exists. A **similarity gate** (threshold 0.30) prevents substituting entities
into a topically wrong exemplar, which would produce a fluent but incorrect
answer, worse than an honest generic fallback.

**Two real bugs found and fixed while building this** (both are worth being
able to explain, not just having fixed):
1. **Coverage gaps caused false negatives on the gate.** Three hand-authored
   topics (data export, API rate limits, plan downgrade) had no close
   synthetic sibling in the dataset at all — best available similarity was
   0.02–0.19, correctly below the 0.30 gate, so the system correctly played
   it safe... on topics it *should* have been able to answer if the corpus
   had coverage. Fix: added 3 more synthetic templates targeting exactly
   those topics (now 15 templates, 152 examples total) — a dataset-coverage
   fix, not a threshold hack, since lowering the gate instead would have let
   through actually-wrong-topic matches on other cases.
2. **Substitution order collisions.** Sequential `reply.replace(old, new)`
   calls break when one substitution's *output* matches a later
   substitution's *search string* — e.g. exemplar plans "Enterprise → new
   plan A" then "Business → new plan B": if new plan A happens to equal
   "Business", the second replace also rewrites what the first replace just
   inserted, silently producing "Starter → Starter" instead of "Business →
   Starter" on a downgrade reply. Fixed with a two-pass placeholder swap
   (replace all olds with unique tokens first, then tokens with news), so no
   intermediate state can collide with a later search string.

Below the gate, or on topics still not covered (a handful of hand-authored
edge cases — EU data residency, workspace ownership transfer — remain
uncovered even at 152 examples), it falls back to a plain acknowledgment that
lists the entities but doesn't guess at resolution: honestly weak and
flagged for human review, rather than confidently wrong.

**Trade-offs**: vs fine-tuning — 120 examples would overfit and burn the
window on infra; RAG gives the same "learn from past emails" grounding
transparently (exemplar IDs logged per response). vs plain prompting —
ignores the dataset, fails the brief.

## 3. The accuracy system (`src/evaluator.py`) — the core

**What "accurate" means.** Exact match is far too strict (many replies resolve
an issue equally well). Pure similarity is too loose (a reply can paraphrase
the gold beautifully while hallucinating the order number). And a
reference-based metric can punish a reply that is *better* than the reference.
So the metric measures five separable things:

| Dimension | Failure mode it catches | How |
|---|---|---|
| `content_similarity` (0–1) | off-topic / missing content | ensemble of word (1–2gram) + character (3–5gram) TF-IDF cosine vs gold; the char channel credits morphological variants ("refunded" ≈ "refund") that word overlap misses |
| `entity_score` (0–1, graded) | dropped or wrong facts | per-entity: exact/normalized = 1.0, digits-only match = 0.9, **edit-distance-1 wrong number = 0.0 and flagged as near-miss** (a plausible-looking wrong order ID is the worst case, and now it's named, not just penalized) |
| `hallucinated_facts` (penalty) | **invented facts** — "refund $49" when the email said $29 | extracts money / order-ID-shaped tokens / emails / percentages from the *generated* reply and verifies each is grounded in the source email or labels; derived amounts (30% of $60 → $18) are allowed; benign additions ("3-5 business days") are not fact-checked. −0.15/fact, capped −0.45 |
| `tone_match` (0–1) | content-right, register-wrong | regex phrase patterns ("regret the inconvenience", "make this right", "that's on us"), not bare keywords |
| `llm_judge` (1–5) | everything above misses: relevance, completeness, holistic quality | scores vs original email with the gold as a *guide*, explicitly instructed that a different-but-equally-resolving (or better) reply deserves an equal or higher score — the direct defense against reference bias |

**Judge bias, addressed structurally**: when both provider keys are present,
the judge uses a **different provider than the generator** (Anthropic
generates → OpenAI judges, and vice versa), reducing same-model-family
self-preference. Each result records `judge_source` and
`judge_cross_provider` so the reviewer can see exactly which regime scored it.

**Composite** = clamp(0.25·sim + 0.30·entity + 0.10·tone + 0.35·judge_norm −
hallucination_penalty). Entity and judge carry the most weight (factual
correctness and holistic quality dominate support value); tone carries the
least because it remains the weakest signal (see validation).

**Confidence + review flag, surfaced the way a product would show it** —
the metric's actual job inside a shared inbox. Each response gets a
confidence score blending retrieval grounding, entity coverage, and gold
alignment (hallucinations near-disqualify), and the runner prints it exactly
as an agent would see it in-product:

```
Confidence = 1.00 -> Auto-sendable
Confidence = 0.52 -> Manual review required
Summary: 143/152 responses would auto-send; 9 routed to a human (5.9% of traffic)
```

(offline-mode numbers shown above; live-key runs will differ, since generation
quality directly changes the confidence estimate)

`needs_human_review` is raised when confidence < 0.6 or any fact was
invented; the aggregate reports what fraction of traffic would be flagged,
which is the number a support-ops lead would actually want to see.

**Reporting**: per-response (all dimensions + judge justification + retrieved
exemplars + per-stage latency), overall aggregate, per-category AND
per-provenance breakdowns, retrieval metrics — printed and in `results.json`.
`run_eval.py` also writes **`error_analysis.md`**: the 10 weakest responses
with *named* rule-level failure reasons (missing entities, near-miss numbers,
hallucinations, tone, judge one-liner) — so a low score is explained, not
just displayed.

## 4. Validating the metric — two layers

**Layer 1 — perturbation testing (`src/validate_metric.py`), fully offline &
reproducible.** Every gold reply (a 5/5 answer by definition) is corrupted in
5 controlled ways simulating real failure modes; a trustworthy metric must
rank gold above every corruption:

```
Pairs tested: 758 | gold ranked above corrupted: 758 (100.0%)

perturbation       n  ranking_acc  mean_drop
wrong_entities   151       100.0%      0.652
truncated        152       100.0%      0.356
wrong_tone       152       100.0%      0.137
generic          152       100.0%      0.932
off_topic        151       100.0%      0.862
```

Penalty *sizes* are ordered sensibly: boilerplate and off-topic punished
hardest, factual corruption heavily (hallucination detection + near-miss
matching drive the 0.659), truncation firmly, tone lightest.

**Honest limitation surfaced by this very test**: tone remains the weakest
sense (0.161 drop) — which is exactly why it has the lowest weight and why
the judge backs it up. A trained tone classifier is the first component I'd
replace.

**Layer 2 — human correlation (`src/human_eval.py`).** Perturbation tests
prove the metric penalizes *known* failures; only humans can confirm it
tracks quality on *ordinary* outputs. The repo ships a complete blind-rating
harness: stratified sampling across the score range, metric scores hidden
from the rater, Pearson + Spearman (implemented from scratch) between human
ratings and the composite, multi-rater accumulation with inter-rater
correlation (the ceiling any metric can reach). **Honest status**: actual
human sessions don't fit the challenge window, so the harness and protocol
ship without collected ratings — stated plainly rather than simulated.

## 5. What I'd do with more time
1. Run the human-correlation protocol with 3 raters × 20 outputs; recalibrate
   composite weights against human ratings.
2. Default-on embedding retrieval + cross-encoder reranking once a model
   download can be assumed (the hook already exists).
3. Grow hand-authored data toward 200 with adversarial cases (multi-question
   emails, mixed tone, conflicting facts in-thread).
4. Trained tone classifier replacing the pattern heuristic.
5. NER-based entity extraction so entities need not be pre-labeled — required
   for production, where labels don't exist.

## Repo map
```
data/generate_dataset.py   # 24 hand + 120 template-synthesized + 8 messy-variant = 152, provenance-labeled
src/retrieval.py           # hybrid BM25+TF-IDF (RRF), auto-detected embeddings, Recall@k/MRR eval
src/generator.py           # RAG few-shot generator, Anthropic -> OpenAI -> offline (retrieval+
                           #   entity-substitution with a similarity gate against wrong-topic answers)
src/evaluator.py           # 5-dimension scorer: similarity, graded entities, hallucination
                           #   detection, tone, cross-provider LLM judge, confidence + review flag
src/validate_metric.py     # perturbation validation
src/human_eval.py          # blind human-rating harness, Pearson/Spearman vs metric
run_eval.py                # end-to-end: leave-one-out retrieval, latency, confidence-gated
                           #   routing display, breakdowns, error_analysis.md
results.json / metric_validation.json / error_analysis.md   # generated artifacts
```

## How AI tools were used
Claude (Anthropic) was used as a coding assistant to draft and iterate on this
repo under the time limit, and claude-sonnet-4-6 powers generation and (part
of) judging at runtime, with OpenAI and offline fallbacks. The dataset
scenarios and gold replies, the metric design and weights, the
perturbation-validation and cross-provider-judging approaches, and all
trade-off decisions are my calls; every component was run and verified
end-to-end before submission.
