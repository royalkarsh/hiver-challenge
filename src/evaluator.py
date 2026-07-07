"""
The accuracy/evaluation system (v2).

"Accurate" for a suggested reply is not one number: a reply can be fluent but
factually wrong, factually right but tonally cold, or right and warm but
incomplete -- and a reply can be BETTER than the reference while scoring lower
on naive text overlap. This evaluator measures five separable dimensions:

  1. content_similarity (0-1)  ensemble of word-level (1-2gram) and
       character-level (3-5gram) TF-IDF cosine vs the gold reply. The char
       channel gives partial credit for morphological variants ("refunded" ~
       "refund") that pure word overlap misses; still lexical -- known
       limitation, mitigated by the LLM judge which reads meaning, and the
       optional embedding path. Weighted accordingly.
  2. entity_score (0-1)  normalized + fuzzy matching per required entity with
       partial credit: exact/normalized match = 1.0, digits-only match
       (e.g. "48213" for "#48213") = 0.9, near-miss numeric (edit distance 1
       on digits, i.e. a WRONG number that looks right) = 0.0 and flagged.
  3. hallucination detection  extracts money amounts, order-ID-shaped tokens,
       emails, and percentages from the GENERATED reply and checks each is
       grounded in the source email or its labeled entities. Ungrounded facts
       of these types are exactly the "refund $49 when the email said $29"
       failure. hallucination_penalty = 0.15 per flagged fact (capped 0.45).
       Benign additions (e.g. "3-5 business days") are not penalized: only
       identity-like fact types are checked.
  4. tone_match (0-1)  pattern-based register check (regex phrases, not bare
       keywords: "regret the inconvenience", "make this right", etc). Still
       the weakest signal -- weighted lowest, backed up by the judge.
  5. llm_judge (1-5)  scores relevance/correctness/completeness/tone vs the
       original email with the gold as a GUIDE, explicitly instructed that a
       different-but-equally-resolving reply deserves an equal score (this is
       the main defense against reference-bias punishing better answers).
       CROSS-PROVIDER when possible: if the generator used Anthropic and an
       OpenAI key exists, the judge uses OpenAI (and vice versa) to reduce
       same-model-family self-preference bias. Offline approximation if no keys.

composite = clamp( 0.25*sim + 0.30*entity + 0.10*tone + 0.35*judge_norm
                   - hallucination_penalty , 0, 1)

The metric is validated two ways: perturbation testing (src/validate_metric.py)
and a human-correlation harness (src/human_eval.py).
"""

import json
import os
import re
import urllib.request

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WEIGHTS = {"content_similarity": 0.25, "entity_score": 0.30, "tone_match": 0.10, "llm_judge": 0.35}
HALLUCINATION_PENALTY_PER_FACT = 0.15
HALLUCINATION_PENALTY_CAP = 0.45

TONE_PATTERNS = {
    "apologetic": [r"\bsorry\b", r"apolog", r"\bregret", r"inconvenien", r"frustrat",
                   r"shouldn't (have )?happen", r"make (this|it) right", r"not acceptable",
                   r"that's on us", r"our (mistake|error|fault)", r"below what you should expect"],
    "informative": [r"^yes\b", r"\byes,", r"you can\b", r"\bsupports?\b", r"\bavailable\b",
                    r"here's how", r"happy to", r"good question", r"good news", r"\bincluded\b"],
    "enthusiastic": [r"thank you so much", r"thrilled", r"made our day", r"wonderful",
                     r"\blove\b", r"glad to hear", r"delighted", r"!"],
    "neutral": [r"thanks for reaching out", r"all set", r"\bdone\b", r"let me know", r"of course"],
}


def content_similarity(generated: str, gold: str) -> float:
    if not generated.strip() or not gold.strip():
        return 0.0
    scores = []
    for params in (dict(analyzer="word", ngram_range=(1, 2)),
                   dict(analyzer="char_wb", ngram_range=(3, 5))):
        v = TfidfVectorizer(**params).fit([generated, gold])
        m = v.transform([generated, gold])
        scores.append(float(cosine_similarity(m[0], m[1])[0][0]))
    return 0.5 * scores[0] + 0.5 * scores[1]


def _norm(s: str) -> str:
    return re.sub(r"[\s#$,]", "", s.lower())


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def entity_score(generated: str, entities: list) -> dict:
    """Per-entity graded matching. Returns score plus missing/near-miss lists."""
    if not entities:
        return {"score": 1.0, "missing": [], "near_miss": []}
    gen_lower, gen_norm = generated.lower(), _norm(generated)
    gen_numbers = set(re.findall(r"\d[\d,]*(?:\.\d+)?", generated))
    gen_numbers_norm = {_digits(n) for n in gen_numbers}
    per, missing, near = [], [], []
    for e in entities:
        if e.lower() in gen_lower or _norm(e) in gen_norm:
            per.append(1.0)
            continue
        d = _digits(e)
        if d and d in gen_numbers_norm:
            per.append(0.9)  # right number, formatting differs
            continue
        if d and any(_edit1(d, g) for g in gen_numbers_norm if g):
            per.append(0.0)  # plausible-looking WRONG number: worst case
            near.append(e)
            continue
        per.append(0.0)
        missing.append(e)
    return {"score": sum(per) / len(per), "missing": missing, "near_miss": near}


def _edit1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1 or len(a) < 3:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    for i in range(len(b)):
        if a == b[:i] + b[i + 1:]:
            return True
    return False


MONEY_RE = re.compile(r"\$\d[\d,]*(?:\.\d{2})?")
ORDER_RE = re.compile(r"#\d{3,}|\b[A-Z]{2,4}-\d{3,}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PCT_RE = re.compile(r"\b\d{1,3}%")


def detect_hallucinations(generated: str, source_email: str, entities: list) -> list:
    """
    Identity-like facts (money, order IDs, emails, percentages) in the reply
    must be grounded in the source email or labeled entities. Derived amounts
    are allowed when they follow from a stated percentage of a stated amount
    (e.g. 30% of $60 -> $18).
    """
    grounded = (source_email + " " + " ".join(entities)).lower()
    grounded_digits = set(re.findall(r"\d[\d,]*(?:\.\d+)?", grounded))
    grounded_digits = {_digits(g) for g in grounded_digits}
    # allow simple derived amounts: pct * money
    pcts = [int(p[:-1]) for p in PCT_RE.findall(source_email)]
    monies = [float(_digits(m)) / (100 if "." in m else 1) for m in MONEY_RE.findall(source_email)]
    derived = set()
    for p in pcts:
        for m in monies:
            derived.add(_digits(f"{m * p / 100:.2f}"))
            derived.add(_digits(str(int(m * p / 100))))
    flagged = []
    for regex, kind in ((MONEY_RE, "money"), (ORDER_RE, "order_id"), (EMAIL_RE, "email"), (PCT_RE, "percent")):
        for tok in regex.findall(generated):
            if tok.lower() in grounded:
                continue
            if _digits(tok) and (_digits(tok) in grounded_digits or _digits(tok) in derived):
                continue
            flagged.append({"fact": tok, "type": kind})
    return flagged


def tone_match(generated: str, expected_tone: str) -> float:
    pats = TONE_PATTERNS.get(expected_tone, [])
    if not pats:
        return 0.5
    hits = sum(1 for p in pats if re.search(p, generated.lower()))
    return min(1.0, hits / 2)


JUDGE_PROMPT = """Score the CANDIDATE reply to the ORIGINAL customer email on a 1-5 scale.
The REFERENCE reply shows one complete, correct answer. IMPORTANT: a candidate
that resolves the customer's issue equally well with different wording, or even
adds genuinely helpful correct information beyond the reference, deserves an
EQUAL OR HIGHER score. Do not penalize surface differences from the reference.
DO penalize: wrong numbers/IDs/names, unanswered questions, inappropriate tone,
and invented facts.
5 = agent could send as-is; 3 = usable after edits; 1 = misleading or off-topic.

ORIGINAL EMAIL:
{email}

REFERENCE REPLY:
{gold}

CANDIDATE REPLY:
{candidate}

Respond ONLY with JSON: {{"score": <number 1-5>, "justification": "<one sentence>"}}"""


def _judge_anthropic(prompt: str) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    resp = client.messages.create(model="claude-sonnet-4-6", max_tokens=150,
                                  messages=[{"role": "user", "content": prompt}])
    return _parse_judge_json("".join(b.text for b in resp.content if b.type == "text"))


def _judge_openai(prompt: str) -> dict:
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps({"model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                         "max_tokens": 150,
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    return _parse_judge_json(data["choices"][0]["message"]["content"])


def _parse_judge_json(text: str) -> dict:
    text = re.sub(r"```json|```", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    parsed = json.loads(m.group(0) if m else text)
    return {"score": max(1.0, min(5.0, float(parsed["score"]))),
            "justification": str(parsed.get("justification", ""))}


def _judge_offline(generated: str, gold: str, entities: list) -> dict:
    ent = entity_score(generated, entities)["score"]
    sim = content_similarity(generated, gold)
    return {"score": round(1 + 4 * (0.55 * ent + 0.45 * sim), 2),
            "justification": "Offline rule-based approximation (no API key): blend of entity match and gold-reply similarity."}


def llm_judge(email_body: str, generated: str, gold: str, entities: list,
              generator_source: str = "") -> dict:
    """Cross-provider preference: judge with a DIFFERENT provider than the
    generator when both keys exist, to reduce LLM-as-judge self-bias."""
    prompt = JUDGE_PROMPT.format(email=email_body, gold=gold, candidate=generated)
    have_a = bool(os.environ.get("ANTHROPIC_API_KEY"))
    have_o = bool(os.environ.get("OPENAI_API_KEY"))
    order = []
    if generator_source == "anthropic" and have_o:
        order = [("openai", _judge_openai), ("anthropic", _judge_anthropic)]
    elif generator_source == "openai" and have_a:
        order = [("anthropic", _judge_anthropic), ("openai", _judge_openai)]
    else:
        if have_a:
            order.append(("anthropic", _judge_anthropic))
        if have_o:
            order.append(("openai", _judge_openai))
    for name, fn in order:
        try:
            return {**fn(prompt), "judge_source": name,
                    "cross_provider": name != generator_source}
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] {name} judge failed ({e}), trying next")
    return {**_judge_offline(generated, gold, entities), "judge_source": "offline",
            "cross_provider": False}


def composite_from_parts(sim, ent, tone, judge_score, hallucination_count=0):
    judge_norm = (judge_score - 1) / 4
    raw = (WEIGHTS["content_similarity"] * sim + WEIGHTS["entity_score"] * ent
           + WEIGHTS["tone_match"] * tone + WEIGHTS["llm_judge"] * judge_norm)
    penalty = min(HALLUCINATION_PENALTY_CAP, hallucination_count * HALLUCINATION_PENALTY_PER_FACT)
    return max(0.0, min(1.0, raw - penalty))


def confidence_score(retrieval_top_sim: float, ent: float, sim: float, hallucination_count: int) -> float:
    """How much should an agent trust this suggestion? Blends retrieval
    grounding, entity coverage, and gold alignment; hallucinations are
    near-disqualifying for auto-trust."""
    base = 0.35 * min(1.0, retrieval_top_sim * 2.5) + 0.40 * ent + 0.25 * min(1.0, sim * 2)
    return max(0.0, round(base - 0.30 * hallucination_count, 3))


def evaluate_response(email_body: str, generated: str, gold: str, entities: list,
                      expected_tone: str, generator_source: str = "",
                      retrieval_top_sim: float = 0.0, use_llm_judge: bool = True) -> dict:
    sim = content_similarity(generated, gold)
    ent = entity_score(generated, entities)
    tone = tone_match(generated, expected_tone)
    halluc = detect_hallucinations(generated, email_body, entities)
    judge = (llm_judge(email_body, generated, gold, entities, generator_source)
             if use_llm_judge else {**_judge_offline(generated, gold, entities),
                                    "judge_source": "offline", "cross_provider": False})
    comp = composite_from_parts(sim, ent["score"], tone, judge["score"], len(halluc))
    conf = confidence_score(retrieval_top_sim, ent["score"], sim, len(halluc))
    return {
        "content_similarity": round(sim, 3),
        "entity_score": round(ent["score"], 3),
        "entities_missing": ent["missing"],
        "entities_near_miss": ent["near_miss"],
        "hallucinated_facts": halluc,
        "tone_match": round(tone, 3),
        "llm_judge_score": judge["score"],
        "llm_judge_justification": judge["justification"],
        "judge_source": judge["judge_source"],
        "judge_cross_provider": judge["cross_provider"],
        "composite_score": round(comp, 3),
        "confidence": conf,
        "needs_human_review": bool(conf < 0.6 or halluc),
    }
