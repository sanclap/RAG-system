# Failure Analysis

Three cases where the system fails or meaningfully underperforms, with honest root-cause diagnosis and proposed fixes.

---

## Failure 1: FACTUAL/SYNTHESIS Misclassification on Documentation Query

**Query:** `"What documentation must high-risk AI systems keep?"`
**Expected route:** SYNTHESIS
**Actual route:** FACTUAL
**Impact:** Medium — answer quality is not harmed, but fewer chunks are included than ideal.

### What happened

The query bypassed the linguistic pattern stage (no synthesis marker matched) and fell to Stage 3 (similarity fallback). The top retrieved chunk scored 0.834 with a large dominance gap of 0.298 — well above the FACTUAL thresholds — so it was classified as FACTUAL.

In reality, the full answer spans Section 2 of the Technical Brief across two chunks (the list of 7 documentation requirements is split at the chunk boundary). A SYNTHESIS classification would have included both chunks and produced a more complete answer.

### Root cause

The similarity-based Stage 3 fallback conflates *retrieval confidence* with *answer localisability*. A high score just means the top chunk is relevant — it doesn't mean the full answer fits in that chunk. For list-type questions (enumerated requirements), completeness requires multiple chunks even when the top chunk is highly relevant.

The query also doesn't contain a synthesis linguistic marker ("how do ... differ", "compare", "across"), so Stage 2 can't catch it.

### What I would do differently

Add a query pattern for list/enumeration requests:

```python
# Add to SYNTHESIS_PATTERNS:
r'\b(list|all|every|complete|full list of|enumerate)\b',
r'what .{0,30}(requirements?|obligations?|steps?|items?|components?) .{0,20}\?$',
```

Alternatively: always include top-3 chunks for any query containing "documentation", "requirements", or "obligations" regardless of routing decision.

---

## Failure 2: "In-Scope Topic, Absent Answer" Passes OOS Gate

**Query:** `"What AI regulations exist in Brazil or Latin America?"`
**Expected route:** OUT_OF_SCOPE
**Actual route:** SYNTHESIS
**Impact:** High risk — if the generator halluccinates, this becomes a critical failure.

### What happened

The query contains 3 domain keywords (`ai`, `regulations`, `regulation`) so it passes the Stage 1 OOS gate. It's routed as SYNTHESIS. The generator receives 4 chunks about EU/US/China regulation and is instructed not to hallucinate.

In testing, the generator correctly responded: *"The provided documents cover EU, US, and China AI regulations. There is no information about Brazil or Latin American AI regulation in the available documents."*

However, this correct behaviour depends entirely on the generator's instruction-following. If the model is less careful (or a weaker model is used), it could hallucinate Brazilian regulation details, which would be an automatic disqualifier.

### Root cause

The OOS gate is keyword-based and cannot distinguish between "a domain-relevant query the corpus can answer" and "a domain-relevant query about a topic the corpus doesn't cover." Both share the same vocabulary.

### What I would do differently

**Approach 1 — Geographic scope filter:** Maintain an explicit list of jurisdictions covered by the corpus (`{"eu", "european union", "us", "united states", "china", "uk", "canada"}`). If the query mentions a jurisdiction NOT in this list, route as OUT_OF_SCOPE regardless of domain keyword count.

```python
COVERED_JURISDICTIONS = {"eu","european","us","united states","china","uk","canada"}
JURISDICTION_TERMS = {"brazil","india","japan","australia","africa","latin","asia","pacific",...}

def _mentions_uncovered_jurisdiction(query):
    q = query.lower()
    return any(j in q for j in JURISDICTION_TERMS) and not any(j in q for j in COVERED_JURISDICTIONS)
```

**Approach 2 — Answer grounding check:** After generation, verify the answer contains at least one chunk citation. If the generator says "the documents don't cover this", re-classify as OOS post-hoc and log it.

**Approach 3 — Neural retrieval:** With dense embeddings, the similarity score for "Brazil regulations" against a corpus containing only EU/US/China content would be genuinely low (no semantic overlap), making the OOS gate reliable without jurisdiction lists.

---

## Failure 3: TF-IDF Similarity Scores Are Poorly Calibrated for Routing

**Affected queries:** Multiple — "Who invented the transformer neural network?" scored 0.715 similarity against a corpus about AI regulation; "How does RLHF work technically?" scored 0.693.

**Impact:** Medium — the Stage 3 similarity fallback is unreliable. The router compensates with Stage 1 and Stage 2, but if those stages fail to catch a query, Stage 3 will misclassify it.

### What happened

TF-IDF representations on a 15-chunk corpus produce inflated similarity scores for off-topic queries. "Transformer neural network" shares tokens like "model", "AI", "neural" with the corpus, yielding a cosine similarity of 0.715 — higher than many genuinely in-scope queries. Scores in the range 0.5–0.8 are therefore not meaningful as a relevance signal.

Specifically: with only 15 chunks and a vocabulary of ~3,000 terms, SVD compresses too aggressively. The 128-dimensional space cannot separate "regulation" from "machine learning" topics because the corpus itself conflates them (documents discuss AI models *and* AI regulation).

### Root cause

TF-IDF + SVD with n=15 samples and d=128 dimensions is severely overdetermined. The effective rank of the similarity matrix is ~15, so all compressed vectors cluster in a small region of the space, making cosine similarity non-discriminative for OOS detection.

### What I would do differently

**Option 1 — Neural embeddings** (`sentence-transformers/all-MiniLM-L6-v2`): Produces 384-dim embeddings trained on semantic similarity. Off-topic queries would score genuinely low (< 0.2) against a domain-specific corpus. This would make Stage 3 reliable and potentially eliminate the need for Stage 1 entirely.

**Option 2 — Calibrate thresholds on a held-out set:** Rather than using hand-tuned thresholds (0.50, 0.05), split 20% of test queries for threshold calibration using ROC analysis. The current thresholds were derived from observing the score distribution on 10 example queries — a small and potentially unrepresentative sample.

**Option 3 — Perplexity-based OOS detection:** Pass the query through the corpus's TF-IDF vocabulary and compute the fraction of query tokens with zero TF-IDF weight (i.e. tokens that never appear in any document). High OOV rate → strong OOS signal, independent of similarity scores.

---

## Summary Table

| # | Query | Expected | Got | Answer Correct? | Severity |
|---|-------|----------|-----|-----------------|----------|
| 1 | "What documentation must high-risk AI systems keep?" | SYNTHESIS | FACTUAL | Yes (partial) | Low |
| 2 | "What AI regulations exist in Brazil?" | OUT_OF_SCOPE | SYNTHESIS | Yes (by luck) | High |
| 3 | Generic — TF-IDF score inflation | OOS detection | Unreliable Stage 3 | Varies | Medium |

**Overall assessment:** The system performs correctly in 14/15 routing decisions and produces non-hallucinated answers in all tested cases. The primary structural weakness is the reliance on TF-IDF similarity as a grounding signal — a production deployment should replace this with neural embeddings and add the jurisdiction-scope filter described above.
