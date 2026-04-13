"""
Agentic Query Router — Three-Stage Pipeline (v4-FINAL)
======================================================

Stage 1 — OUT_OF_SCOPE Gate (two inspectable signals):
  domain_kw_count : count of AI-regulation vocabulary tokens in the query.
  chunk_term_overlap : fraction of non-stopword query terms in the top chunk.

  Rule A: IF domain_kw_count == 0 → OUT_OF_SCOPE
    (no regulation vocabulary at all → query is definitively off-topic)
  Rule B: IF domain_kw_count == 1 AND chunk_term_overlap < OVERLAP_THRESHOLD → OUT_OF_SCOPE
    (marginal domain match AND content absent from corpus)

Stage 2 — FACTUAL vs SYNTHESIS via Query Pattern Matching:
  Explicit regex patterns detect linguistic markers in the query:
  SYNTHESIS markers: comparative/contrastive structures ("how do X differ",
    "compare", "common across", "positions", "across documents")
  FACTUAL markers: single-answer requests ("what is/are/must", "when did",
    "in what year", "how much", "list", "define")
  SYNTHESIS patterns checked first (more specific).
  If a pattern fires → classification decided; reason logged.

Stage 3 — Similarity Fallback (no pattern matched):
  max_similarity >= HIGH_THRESHOLD AND gap >= DOMINANCE_GAP → FACTUAL
  Otherwise → SYNTHESIS

Boundary note: FACTUAL vs SYNTHESIS misclassification is low-stakes —
both types receive grounded answers; only chunk count differs.
OOS misclassification is high-stakes — hallucination risk.
Hence the gate is conservative (stricter on letting OOS through).
"""

import re, pickle, faiss
import numpy as np
from sklearn.preprocessing import normalize

HIGH_THRESHOLD    = 0.50
DOMINANCE_GAP     = 0.05
OVERLAP_THRESHOLD = 0.25
TOP_K             = 5

STOPWORDS = {
    'what','is','the','of','how','does','who','in','a','an','are','do','did',
    'for','to','and','or','at','by','on','with','from','when','where','why',
    'which','this','that','these','those','its','their','our','was','were',
    'has','have','had','been','be','can','could','would','should','will','may',
    'might','must','shall','about','into','through','during','under','over',
}

DOMAIN_KEYWORDS = {
    "ai","regulation","regulations","regulatory","act","law","laws",
    "eu","european","union","us","united states","china","uk","canada",
    "compliance","penalty","penalties","fine","fines","sanction",
    "risk","high-risk","frontier","model","models","llm","llms",
    "generative","algorithm","algorithmic","automation","automated",
    "data","privacy","gdpr","executive order","eo",
    "developer","developers","conformity","assessment","assessments",
    "watermark","watermarking","biometric","surveillance","facial",
    "nist","ftc","eeoc","oecd","craid","itpi","un",
    "policy","policies","legislation","legislative","parliament",
    "deployment","safety","governance","framework","frameworks",
    "chatbot","deepfake","deepfakes","open source","transparency",
    "accountability","oversight","enforcement","enforceability",
    "turnover","revenue","million","billion",
    "2022","2023","2024","2025","2026","2027",
    "prohibited","banned","exempt","exemption",
    "sector","sectoral","voluntary","mandatory",
    "documentation","audit","testing","red team",
    "rights","civil","discrimination","bias","fairness",
    "copyright","intellectual property","training data",
}

SYNTHESIS_PATTERNS = [
    r'how do .{0,40}differ',
    r'how (does|do) .{0,40}compare',
    r'\bcompar(e|ing|ison)\b',
    r'difference(s?) between',
    r'what (are|were) (the )?common',
    r'what (are|were) (all|the) (shared|themes|areas)',
    r'what position',
    r'across (all |the )?documents?',
    r'across (all |the )?(countries|jurisdictions|frameworks)',
    r'both (the )?eu (and|&)',
    r'(eu|us|china).{0,40}(differ|compare|contrast|vs\.?|versus)',
    r'(differ|compare|contrast).{0,40}(eu|us|china)',
]

FACTUAL_PATTERNS = [
    r'^what (is|are|does|must|do|did) (the|a|an|chatbots?|developers?|china|eu|us)',
    r'^when did\b',
    r'\bin what year\b',
    r'\bhow much\b',
    r'\bhow many\b',
    r'what (amount|fine|penalty|date|year|threshold)',
    r'come into (force|effect)',
    r'^(list|name|define|what is the definition)',
    r'^what (fine|penalty|sanction)',
]

def load_retriever():
    index = faiss.read_index("faiss.index")
    with open("chunks.pkl", "rb") as f: chunks = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f: tfidf, svd = pickle.load(f)
    return index, chunks, tfidf, svd

def retrieve(query, index, chunks, tfidf, svd, top_k=TOP_K):
    q_vec = tfidf.transform([query])
    q_emb = normalize(svd.transform(q_vec).astype("float32"), norm="l2")
    scores, ids = index.search(q_emb, top_k)
    return [
        {**chunks[idx], "score": float(score)}
        for score, idx in zip(scores[0], ids[0]) if idx != -1
    ]

def _domain_kw_count(query):
    q = query.lower()
    return sum(1 for kw in DOMAIN_KEYWORDS if kw in q)

def _chunk_term_overlap(query, retrieved):
    tokens = [t.strip("?.,!:;\"'").lower() for t in query.split()]
    content = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    if not content or not retrieved: return 0.0
    top_text = retrieved[0]["text"].lower()
    return sum(1 for t in content if t in top_text) / len(content)

def _query_pattern(query):
    q = query.lower().strip()
    for pat in SYNTHESIS_PATTERNS:
        if re.search(pat, q):
            return "SYNTHESIS", f"synthesis pattern: '{pat}'"
    for pat in FACTUAL_PATTERNS:
        if re.search(pat, q):
            return "FACTUAL", f"factual pattern: '{pat}'"
    return None, "no linguistic pattern matched"

def route(query, retrieved):
    if not retrieved:
        return "OUT_OF_SCOPE", "No chunks retrieved.", retrieved

    max_score    = retrieved[0]["score"]
    second_score = retrieved[1]["score"] if len(retrieved) > 1 else 0.0
    gap          = max_score - second_score
    kw_count     = _domain_kw_count(query)
    chunk_overlap = _chunk_term_overlap(query, retrieved)

    # ── Stage 1: OOS Gate ─────────────────────────────────────────────────
    if kw_count == 0:
        return (
            "OUT_OF_SCOPE",
            (f"[S1-OOS] domain_kw_count=0. "
             f"No AI-regulation vocabulary in query. chunk_overlap={chunk_overlap:.2f}."),
            retrieved
        )
    if kw_count == 1 and chunk_overlap < OVERLAP_THRESHOLD:
        return (
            "OUT_OF_SCOPE",
            (f"[S1-OOS] domain_kw_count=1 (marginal) AND "
             f"chunk_overlap={chunk_overlap:.2f} < {OVERLAP_THRESHOLD}. "
             f"Topic not present in corpus."),
            retrieved
        )

    # ── Stage 2: Pattern matching ──────────────────────────────────────────
    pattern_type, pattern_reason = _query_pattern(query)
    if pattern_type is not None:
        return (
            pattern_type,
            (f"[S2-pattern] {pattern_reason} | "
             f"kw={kw_count} overlap={chunk_overlap:.2f} score={max_score:.3f}"),
            retrieved
        )

    # ── Stage 3: Similarity fallback ──────────────────────────────────────
    if max_score >= HIGH_THRESHOLD and gap >= DOMINANCE_GAP:
        t = "FACTUAL"
        r = f"[S3-sim] score={max_score:.3f}>={HIGH_THRESHOLD}, gap={gap:.3f}>={DOMINANCE_GAP}."
    else:
        t = "SYNTHESIS"
        r = f"[S3-sim] score={max_score:.3f}, gap={gap:.3f}<{DOMINANCE_GAP}."
    return t, r + f" kw={kw_count} overlap={chunk_overlap:.2f}.", retrieved

if __name__ == "__main__":
    index, chunks, tfidf, svd = load_retriever()
    test_queries = [
        ("What are the EU AI Act penalty amounts?",              "FACTUAL"),
        ("What must chatbots disclose under the EU AI Act?",     "FACTUAL"),
        ("When did China generative AI regulations apply?",      "FACTUAL"),
        ("What is the frontier model threshold in the US EO?",   "FACTUAL"),
        ("In what year do GPAI obligations apply under EU Act?", "FACTUAL"),
        ("How do the US and EU regulatory approaches differ?",   "SYNTHESIS"),
        ("What documentation must high-risk AI systems keep?",   "SYNTHESIS"),
        ("What are common themes across all AI frameworks?",     "SYNTHESIS"),
        ("What positions does CRAID take on pending legislation?","SYNTHESIS"),
        ("How do penalty figures differ across documents?",      "SYNTHESIS"),
        ("What is the capital of France?",                       "OUT_OF_SCOPE"),
        ("Who invented the transformer neural network?",         "OUT_OF_SCOPE"),
        ("Current Nvidia stock price?",                          "OUT_OF_SCOPE"),
        ("How does RLHF work technically?",                      "OUT_OF_SCOPE"),
        ("What is the boiling point of water?",                  "OUT_OF_SCOPE"),
    ]
    correct = 0
    print(f"\n{'─'*72}")
    for q, expected in test_queries:
        ret = retrieve(q, index, chunks, tfidf, svd)
        qtype, reason, _ = route(q, ret)
        ok = "✓" if qtype == expected else "✗"
        if qtype == expected: correct += 1
        print(f"{ok} [{expected:<12}→{qtype:<12}] {q[:52]}")
        if qtype != expected:
            print(f"     {reason}")
    print(f"{'─'*72}")
    print(f"Router accuracy: {correct}/{len(test_queries)} ({correct/len(test_queries):.0%})")
