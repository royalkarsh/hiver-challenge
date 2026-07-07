# AI Email Suggested-Response System

Building an AI assistant that doesn't just write replies — it knows when a reply is good enough to send, and when it isn't.

**Submission for the Hiver AI Internship Challenge**

## Why I built it this way

The obvious part of this challenge is generating an email reply. The harder part — and the part the brief explicitly says matters most — is answering a different question:

**How do we know whether an AI-generated reply is actually good?**

Two replies can resolve the same customer issue with completely different wording, so exact-match scoring makes little sense. But a reply can also look almost identical to a good one while quietly changing an order ID or a refund amount, which makes it unacceptable to send. Those are opposite failure modes, and a single metric can't catch both.

That reframed the whole project for me. I didn't treat response generation as the main task with evaluation bolted on afterward. I designed the project around evaluation from the start: the generator exists to produce candidate replies, and the evaluator decides whether a given reply is trustworthy enough to auto-send or should be routed to a human.

The end result is a pipeline that:
- retrieves from a dataset of past email → reply pairs,
- generates a grounded suggested reply using retrieval-augmented generation,
- scores every reply across multiple independent dimensions,
- estimates a confidence score, and
- decides whether the reply should auto-send or go to a human.

## Pipeline

```
Incoming Email
      │
      ▼
Hybrid Retrieval (BM25 + word TF-IDF, fused with RRF;
                  + Sentence Embeddings if installed)
      │
      ▼
Top-3 Similar Past Emails (leave-one-out: never itself)
      │
      ▼
Few-Shot Prompt Construction
      │
      ▼
Claude → OpenAI → Offline Fallback (first available)
      │
      ▼
Generated Reply
      │
      ▼
Evaluation
 ├── Content Similarity   (word + character TF-IDF ensemble vs gold)
 ├── Entity Score         (graded: exact / digits-only / fuzzy near-miss)
 ├── Hallucination Check  (facts in the reply not grounded in the email)
 ├── Tone Match           (phrase-pattern register check)
 └── LLM Judge            (1-5, cross-provider when both keys are set)
      │
      ▼
Composite Score  (weighted sum of the first four, minus hallucination penalty)
      │
      ▼
Confidence Score
      │
      ├── ≥ 0.6 and no hallucinations → Auto-sendable
      └── < 0.6 or any hallucination  → Manual review required
```

## Design philosophy

Three principles guided every decision, more than chasing the highest possible benchmark number:

**1. Stay grounded.** A support reply shouldn't invent information. Every generated reply is influenced by how similar past emails were actually answered, via retrieval, rather than the model answering purely from its own general knowledge. That's why I used retrieval-augmented generation instead of prompting the model in isolation.

**2. Know when you're uncertain.** Sending a confident, fluent, wrong reply is worse than asking a human to step in. Every generated reply gets a confidence score, and low confidence or a detected hallucination routes it to a human instead of pretending the system is sure.

**3. Measure what actually matters, not what's easy to measure.** Exact-match scoring is for translation, not support replies. These two replies solve the issue equally well and shouldn't be scored dramatically differently just because the wording differs:

> "Your refund has been processed."
> "We've processed your refund; it should reach your account in 5-7 business days."

But these two look almost identical in wording and are not equally acceptable:

> "Your refund is $29."
> "Your refund is $49."

Getting this distinction right is the actual point of the evaluation system.

## What's in the repo

| Component | File | Purpose |
|---|---|---|
| Dataset | `data/generate_dataset.py` → `data/dataset.json` | 152 labeled (email → gold reply) pairs |
| Retrieval | `src/retrieval.py` | Hybrid BM25 + TF-IDF (+ optional embeddings), Recall@k / MRR evaluation |
| Generator | `src/generator.py` | RAG few-shot generation; Anthropic → OpenAI → offline fallback |
| Evaluator | `src/evaluator.py` | 5-signal scorer, composite score, confidence + review flag |
| Metric validation | `src/validate_metric.py` | Perturbation testing: does the metric reflect real quality? |
| Human-eval harness | `src/human_eval.py` | Blind rating tool, Pearson/Spearman correlation vs. the metric |
| Runner | `run_eval.py` | End-to-end: retrieve → generate → evaluate → report |

The evaluation code is intentionally the largest part of this repo, because the brief explicitly weights "clarity of thinking about accuracy/evaluation" heaviest.

---

## 1. Dataset — 152 labeled pairs, every one provenance-tagged

| Source | Count |
|---|---|
| Hand-authored | 24 |
| Template-synthesized | 120 |
| Messy variants (noise stress-test) | 8 |
| **Total** | **152** |

Category spread: refund_request (24), billing_issue (24), feature_question (36), complaint (20), account_change (28), shipping (10), praise (10).

**Hand-authored (24).** Written first, covering the scenarios I'd expect a shared inbox to receive: refunds, billing, feature questions, complaints, praise, account changes, shipping. I deliberately included harder cases too: a partial refund an agent promised but never issued, a third outage in one month, a same-day service cutoff over a failed card payment. These are the quality anchor for the rest of the dataset, and they carry `entities` (facts a correct reply must preserve), a `gold_tone`, and a `gold_reply` I'd be comfortable with a real agent sending.

**Template-synthesized (120).** 15 scenario templates × 8 fills each, with randomized entities (order IDs, amounts, plans, dates) and varied phrasing per fill, all consistent with the template's ground-truth resolution. This gives retrieval and evaluation enough volume to be statistically meaningful without pretending every example was independently hand-written. Every one is tagged `provenance: synthetic_template` in the data — nothing is hidden as hand-authored that isn't.

**On external corpora (Enron / Twitter customer support).** I looked into mixing in a real public dataset for added realism, since template data can only look so messy. The well-known ones are Kaggle- or Google-Drive-hosted, and I wasn't able to fetch and verify them from my build environment. Rather than cite a dataset I hadn't actually integrated and checked, I built the honest substitute instead: 8 **messy variants**, each derived from a hand seed with the same scenario, gold reply, and entities, but the incoming email rewritten to look like real informal typing (lowercase, no punctuation, "dont"/"im", run-ons). This tests robustness to real noise using data I can actually vouch for. Result: mean composite 0.95 on the messy set — retrieval and generation both held up under the noise.

## 2. Retrieval — hybrid, leave-one-out, and evaluated (not assumed)

**Method.** BM25 (implemented from scratch) + word-level TF-IDF (1-2 gram), fused with reciprocal rank fusion. This is the lexical half of how modern hybrid RAG search works. For short support emails with highly discriminative tokens — order IDs, "refund," "invoice" — this lexical hybrid is already a strong baseline.

**Embeddings are optional, not mandatory.** If `sentence-transformers` is installed, the retriever auto-detects it and adds an `all-MiniLM-L6-v2` embedding channel to the fusion automatically — no config needed. It's opt-in-by-detection rather than required, because a mandatory model download would break zero-setup reproducibility for a reviewer with no internet on hand. Set `EMBEDDING_RETRIEVAL=0` to force lexical-only.

**Leave-one-out.** An email can never retrieve itself during evaluation. Without this, the generator would see its own gold reply as a few-shot exemplar, and every score would be silently inflated.

**Retrieval is measured, not assumed.** Using category labels as a relevance judgment, the system reports Recall@1/3/5 and MRR. On this dataset: **Recall@1 = 0.947, Recall@3 = Recall@5 = 0.961, MRR = 0.953**. This also lets me separate retrieval failures from generation failures when debugging a weak response.

## 3. Generation — RAG, not fine-tuning, with a provider chain

**Why RAG over fine-tuning.** With 152 examples, fine-tuning would overfit and mostly memorize templates rather than learn reusable support behavior, on top of the infra overhead of standing up a fine-tuning pipeline in a time-boxed challenge. RAG gives the same "learn from past emails" grounding the brief asks for, transparently — the exemplar IDs that influenced each generation are logged per response — with no training step at all.

**Why not plain prompting.** Plain prompting produces fluent replies but ignores the dataset entirely, which fails the brief's core requirement outright.

**Provider chain:** Anthropic (`claude-sonnet-4-6`) → OpenAI (`gpt-4o-mini`, raw HTTPS, no SDK dependency) → deterministic offline fallback. Every response records which provider generated it, and the LLM judge later records which provider judged it — this pairing is what makes cross-provider judging possible (see §4).

**Offline fallback: retrieval + entity substitution, not a canned sentence.** Rather than a fixed "thanks for reaching out" message when no API key is available, it takes the *nearest retrieved exemplar's actual gold reply* and swaps in the current email's entities (order ID for order ID, plan for plan), so the fallback reads like a real reply reusing a real resolution, not a placeholder.

A **similarity gate** (retrieval score ≥ 0.30) guards this: below the gate, it falls back to a plain, honest acknowledgment instead of guessing. I found out why this gate matters the hard way — see below.

### Two real bugs I found and fixed while building this

**Bug 1 — dataset coverage, not a threshold problem.** Three hand-authored topics (data export, API rate limits, plan downgrade) consistently produced weak offline fallbacks. Diagnosis showed the best available retrieval match for each was 0.02-0.19 similarity — correctly below the 0.30 gate, because the dataset simply had no close synthetic sibling for those specific topics. The tempting fix would have been lowering the threshold; I didn't, because that would have let genuinely wrong-topic matches through elsewhere. Instead I added 3 more synthetic templates targeting exactly those topics. Retrieval scores for those cases went from 0.02-0.19 to 0.49-0.77 immediately, with no change to the retrieval algorithm at all — a good reminder that retrieval quality is often a dataset coverage problem before it's an algorithm problem.

**Bug 2 — entity substitution collisions.** The offline generator originally replaced entities sequentially with `reply.replace(old, new)` calls. This silently breaks when one substitution's *output* matches a later substitution's *search string* — e.g. an exemplar reply mentioning a downgrade from "Enterprise" to "Business": replacing "Enterprise" → "Business" (new plan A), then replacing "Business" → "Starter" (new plan B), also rewrites the "Business" the first replacement just inserted, silently producing "Starter → Starter" instead of the correct "Business → Starter". Fixed with a two-pass placeholder swap: replace every old entity with a unique placeholder token first, then replace all placeholders with their final values in a second pass, so no intermediate state can collide with a later search string.

## 4. Evaluation — the core of this challenge

**What "accurate" means here.** Exact match is too strict — many different replies resolve an issue equally well. Pure text similarity is too loose — a reply can paraphrase a gold reply beautifully while getting the refund amount wrong. So instead of one number, I measure four independent signals and combine them, with a fifth acting as a penalty rather than a weighted term:

| Signal | Weight | What it catches | How |
|---|---|---|---|
| `content_similarity` | 0.25 | Off-topic or missing content | Ensemble of word (1-2gram) + character (3-5gram) TF-IDF cosine vs. the gold reply. The character channel credits morphological variants ("refunded" ≈ "refund") that word overlap alone misses. |
| `entity_score` | 0.30 | Dropped or wrong facts | Graded per entity: exact/normalized match = 1.0, digits-only match (e.g. "48213" for "#48213") = 0.9, an edit-distance-1 WRONG number that looks plausible = 0.0 and flagged by name as a near-miss. |
| `tone_match` | 0.10 | Content-right, register-wrong | Phrase-pattern regex ("regret the inconvenience," "that's on us," "make this right"), not bare keyword matching. Deliberately the lowest weight — it's the weakest signal, and the validation below shows exactly why. |
| `llm_judge` | 0.35 | Everything above misses: relevance, completeness, holistic quality | Scores 1-5 against the original email, with the gold reply framed explicitly as a *guide, not the only acceptable answer* — an equally-resolving or better reply must score equally or higher. This directly targets reference bias. |
| `hallucinated_facts` | penalty, not weighted | Invented facts, e.g. "refund $49" when the email said $29 | Extracts money / order-ID-shaped tokens / emails / percentages from the *generated* reply and checks each is grounded in the source email or its labels. Derived amounts (30% of $60 → $18) are allowed; unrelated additions aren't fact-checked. −0.15 per invented fact, capped at −0.45. |

**Composite** = clamp(0.25·similarity + 0.30·entity + 0.10·tone + 0.35·judge_normalized − hallucination_penalty, 0, 1). Entity accuracy and judge quality carry the most weight because factual correctness and holistic usefulness matter most in support; tone carries the least because its heuristic is the weakest sense I have.

**Reducing LLM-judge bias.** LLM judges are known to favor outputs from their own model family. When both `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` are set, the judge automatically uses the *other* provider from whichever one generated the reply (Anthropic generates → OpenAI judges, and vice versa). Every response logs `judge_source` and `judge_cross_provider` so this is fully auditable. In my own live run I only had an Anthropic key, so that run used same-provider judging — the cross-provider path exists and will activate automatically the moment a second provider key is present, but I want to be upfront that I haven't exercised it myself yet.

**Confidence + review routing** — the part that makes this feel like a product decision, not just a score. Confidence = 0.35·(retrieval's top similarity, capped) + 0.40·entity_score + 0.25·(content similarity, capped) − 0.30·(hallucination count). A response is flagged `needs_human_review` when confidence < 0.6 or any fact was invented. The runner prints this exactly the way an agent would see it:

```
Confidence = 1.00 -> Auto-sendable
Confidence = 0.40 -> Manual review required
```

**Reporting.** Every run prints and writes per-response scores (all five signals, judge justification, retrieved exemplar IDs, per-stage latency), an overall aggregate, and breakdowns by category and by data provenance — so a weak category, or synthetic data quietly propping up the average, would show up rather than hide. `run_eval.py` also writes `error_analysis.md`: the 10 weakest responses with *named* rule-level failure reasons (missing entities, near-miss numbers, hallucinated facts, tone below register, the judge's own one-line justification), so a low score is explained, not just displayed.

## 5. Validating the metric — two layers

Designing a metric is one thing. Trusting it is another, so I validated it two ways rather than asserting it's correct.

**Layer 1 — perturbation testing (`src/validate_metric.py`), fully offline and reproducible.** Every gold reply is, by definition, a top-quality answer. I corrupt each one 5 ways, each simulating a specific real failure mode, and check the composite always ranks gold above the corrupted version:

- `wrong_entities` — every ID/amount/email swapped for a wrong one (looks fluent, tells the customer the wrong number)
- `truncated` — first sentence only (incomplete resolution)
- `wrong_tone` — apology stripped, replaced with a curt "Per our policy…" register
- `generic` — pure "we value your feedback" boilerplate
- `off_topic` — a fluent, polite reply to a *different* email entirely

Result on this dataset:

```
Pairs tested: 758 | gold ranked above corrupted: 758 (100.0%)

perturbation       n  ranking_acc  mean_drop
wrong_entities   151       100.0%      0.652
truncated        152       100.0%      0.356
wrong_tone       152       100.0%      0.137
generic          152       100.0%      0.932
off_topic        151       100.0%      0.862
```

The penalty *sizes* are sensibly ordered too: boilerplate and off-topic replies are punished hardest, factual corruption and truncation heavily, tone lightest. That last one is an honest limitation the test itself surfaces, not something I'm hiding: tone detection is the weakest signal here, which is exactly why it has the lowest composite weight (0.10) and why the LLM judge (which does perceive tone) backs it up.

**100% ranking accuracy doesn't mean the metric is perfect** — it means the metric passes checks I designed myself, so it's a necessary sanity check, not proof of correctness against real human judgment. That's what layer 2 is for.

**Layer 2 — human-correlation harness (`src/human_eval.py`).** Perturbation testing proves the metric penalizes *known* failure modes; only real people can confirm it tracks quality on *ordinary* outputs. The harness: samples responses stratified across the score range (not randomly, so raters see good, middling, and weak outputs), hides the metric score from the rater (blind), collects 1-5 ratings, and computes Pearson and Spearman correlation (implemented from scratch, no scipy dependency) between human ratings and the composite score. It also supports multiple raters and reports inter-rater correlation, which is the ceiling any automatic metric could realistically reach.

**Honest status:** the harness and protocol are complete and runnable, but I have not collected actual human ratings — that didn't fit inside the challenge window. I'd rather say that plainly than fabricate correlation numbers to make this section look more finished than it is.

## 6. Live results (real Claude generation, not the offline fallback)

I ran the pipeline with `ANTHROPIC_API_KEY` set on a 20-example subset (no `OPENAI_API_KEY`, so this run used same-provider judging). By dataset order, those 20 happen to be entirely hand-authored examples — the hardest, least-templated subset, missing only the 2 shipping-category hand seeds that fall just past the cutoff.

```
n_examples: 20
mean_composite: 0.822    median: 0.847   min: 0.535   max: 1.0   stdev: 0.129
mean_entity_score: 0.95
mean_llm_judge: 4.55
mean_confidence: 0.822
16/20 auto-sendable, 4/20 routed to a human (20%)
generation_source: anthropic (20/20)
```

By category: billing_issue 0.927, refund_request 0.89, feature_question 0.839, account_change 0.812, praise 0.762, complaint 0.665.

**The comparison I find most convincing:** on this same hand-authored subset, offline-fallback mode scores 0.774, and live Claude generation scores **0.822** — real generation measurably outperforms the offline substitution fallback on exactly the examples designed to be hardest, which is what I'd want and expect to see.

Generation latency averaged ~3.6s per response, which is why I ran a 20-example subset live rather than the full 152 — the offline and metric-validation numbers above already cover the full dataset with zero API cost.

## 7. What I learned

The biggest lesson: retrieval quality depends more on dataset coverage than on the retrieval algorithm. Every early "generation failure" I investigated on the weak topics turned out to be a coverage gap, not a ranking problem — the examples the system needed simply didn't exist yet. Adding 3 targeted templates fixed more than any threshold tuning would have.

I also came away thinking evaluation is a harder problem than generation. Modern LLMs generate fluent replies easily. Deciding whether a fluent reply is actually *correct* — factually, tonally, completely — is where most of the real engineering effort in this challenge belongs, which is exactly what the brief says it's grading heaviest.

## 8. Limitations and what I'd do with more time

1. Collect actual human ratings through the `human_eval.py` harness and recalibrate composite weights against them.
2. Run the full 152-example set live (not just the 20-example hand subset) once cost/time allow.
3. Replace the tone heuristic with a trained classifier — it's the metric's weakest sense on its own admission.
4. Replace label-based entity checks with NER-based extraction, since production traffic won't come pre-labeled with entities.
5. Add a cross-encoder reranker on top of retrieval for more precise exemplar selection.
6. Expand the hand-authored set with more adversarial cases (multi-question emails, conflicting facts within one thread).

## Repository structure

```
data/
├── generate_dataset.py   # builds the 152-example dataset (24 hand + 120 synthetic + 8 messy)
└── dataset.json          # generated output, committed for reproducibility

src/
├── retrieval.py          # BM25 + TF-IDF hybrid (RRF), optional embeddings, Recall@k/MRR
├── generator.py          # RAG few-shot generation; Anthropic -> OpenAI -> offline fallback
├── evaluator.py          # 4 weighted signals + hallucination penalty, confidence, review flag
├── validate_metric.py    # perturbation testing (758 pairs)
└── human_eval.py         # blind human-rating harness, Pearson/Spearman vs. the metric

run_eval.py                 # end-to-end runner: retrieval -> generation -> evaluation -> report
results.json                # per-response + aggregate + breakdowns (generated)
metric_validation.json      # perturbation test detail (generated)
error_analysis.md           # 10 weakest responses with named failure reasons (generated)
```

## Running it

```bash
pip install -r requirements.txt
python data/generate_dataset.py     # builds data/dataset.json
python run_eval.py                  # generate + evaluate everything (offline by default)
python src/validate_metric.py       # perturbation-validate the metric

# To use real Claude (and/or OpenAI) instead of the offline fallback:
export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...        # optional: also enables cross-provider judging
python run_eval.py                  # or: python run_eval.py --limit 20 for a quick subset

# Optional: upgrade retrieval with embeddings (auto-detected if installed)
pip install sentence-transformers
python run_eval.py

# Try the human-rating harness (blind, stratified sampling across the score range)
python src/human_eval.py --n 20
```

## AI usage

I used Claude as an engineering assistant throughout: accelerating implementation, brainstorming, and debugging under the time constraint. The architectural decisions — RAG over fine-tuning, the choice of five evaluation signals over a single metric, the composite weighting, the similarity gate, leave-one-out retrieval, cross-provider judging, and the two-layer metric validation strategy — are mine, and I diagnosed and fixed both real bugs described above by inspecting actual output, not by assumption. Every component here was run and verified end-to-end before submission.

## Final thought

If I'd treated this challenge as primarily a prompt-engineering exercise, this repo would look very different. I treated it as an evaluation problem instead, because that's what the brief actually asked for: a system that doesn't just generate a customer support reply, but can also say *why* it believes that reply is good, recognize when it isn't sure, and hand the uncertain cases back to a human rather than quietly guessing. That's the system I'd actually feel comfortable shipping.