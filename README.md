# Agentic RAG System — AI Regulation Q&A
**Assignment 3: Agentic RAG & Evaluation**

---

## What This System Does

This is an **Agentic RAG (Retrieval Augmented Generation)** system that answers questions about AI regulation using 4 provided documents. Unlike a basic RAG system that blindly retrieves and answers every question the same way, this system first **reasons about how to answer** before generating a response.

It classifies every query into one of three types:
- **FACTUAL** — answer exists in a single document chunk
- **SYNTHESIS** — answer requires combining information across multiple chunks
- **OUT_OF_SCOPE** — answer is not in the documents; system refuses rather than hallucinating

---

## Demo Video

A full walkthrough of the system — showing all three query types, the evaluation script running, and a failure case explanation:

**[Watch Demo Video (Google Drive)](https://drive.google.com/file/d/1EOyVG8NcvjllUUncxMQFQk30wQZt3LXd/view?usp=sharing)**

---

## Quick Start

**Step 1 — Install dependencies:**
```powershell
pip install -r requirements.txt
```

**Step 2 — Set your Groq API key** (free key at console.groq.com):
```powershell
# Temporary (current session only):
$env:GROQ_API_KEY="gsk_your-key-here"

# Permanent (survives closing terminal):
[System.Environment]::SetEnvironmentVariable("GROQ_API_KEY", "gsk_your-key-here", "User")
```

**Step 3 — Build the index:**
```powershell
python ingest.py
```

**Step 4 — Ask a single question:**
```powershell
python agent.py "What are the EU AI Act penalty amounts?"
```

**Step 5 — Interactive mode:**
```powershell
python agent.py --interactive
```

**Step 6 — Run full evaluation:**
```powershell
python evaluate.py
```

> **Rate limit note:** Groq free tier has a tokens-per-minute limit. If evaluate.py hits it mid-run, a `time.sleep(5)` delay is added inside the evaluation loop to space out API calls.

---

## The Dataset

4 documents about AI regulation, intentionally imperfect — some have formatting issues, overlapping content, and contradictions:

| File | Description |
|------|-------------|
| `Document_1_Policy_Report.txt` | Global AI Regulation Policy Report (ITPI, March 2024) |
| `Document_2_News_Article.txt` | TechPolicy Weekly news article on EU AI Act (April 2024) |
| `Document_3_Stakeholder_Memo.txt` | Internal memo from Coalition for Responsible AI Development (CRAID) |
| `Document_4_Technical_Brief.txt` | Developer reference brief on compliance requirements |

**Notable contradiction:** Document 1 cites €30M / 6% for the highest EU AI Act penalty tier. Documents 2 and 4 cite €35M / 7%, noting these reflect the final published text. The system surfaces both versions and lets the generator reconcile them.

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│               INGESTION PIPELINE                    │
│  4 docs → 15 chunks → TF-IDF+SVD → FAISS index     │
└─────────────────────────────────────────────────────┘
    │  (offline, run once via ingest.py)
    ▼
┌─────────────────────────────────────────────────────┐
│           RETRIEVER  (router.py)                    │
│  TF-IDF transform → SVD project → L2 normalise      │
│  FAISS IndexFlatIP cosine search → top-5 chunks     │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│        AGENTIC QUERY ROUTER  (router.py)            │
│                                                     │
│  Stage 1: OOS Gate                                  │
│    domain_kw_count == 0  → OUT_OF_SCOPE             │
│    domain_kw_count == 1                             │
│      AND chunk_overlap < 0.25 → OUT_OF_SCOPE        │
│                                                     │
│  Stage 2: Linguistic Pattern Matching               │
│    Synthesis patterns (regex) → SYNTHESIS           │
│    Factual patterns  (regex) → FACTUAL              │
│                                                     │
│  Stage 3: Similarity Fallback                       │
│    score ≥ 0.50 AND gap ≥ 0.05 → FACTUAL           │
│    else → SYNTHESIS                                 │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│        ANSWER GENERATOR  (generator.py)             │
│  Model: llama-3.3-70b-versatile via Groq API        │
│                                                     │
│  FACTUAL     → top-2 chunks + strict system prompt  │
│  SYNTHESIS   → top-4 chunks + synthesis prompt      │
│  OUT_OF_SCOPE→ explicit refusal, no hallucination   │
└─────────────────────────────────────────────────────┘
    │
    ▼
  Answer + full routing trace (inspectable)
```

---

## Chunking Strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Chunk size | 1200 characters (~300 tokens) | Captures one full policy paragraph or subsection, preserving semantic context |
| Overlap | 200 characters (~50 tokens) | Prevents boundary sentences from being split across chunks |
| Method | Sliding window (character-level) | Simple, deterministic, reproducible |

**Result:** 15 chunks across 4 documents — small but coherent units that map cleanly onto the regulatory topics covered per section.

---

## Embedding Model

**TF-IDF + Truncated SVD (Latent Semantic Analysis)**

- `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)` — captures unigrams and bigrams, with log-scaled term frequencies to reduce dominance of very common terms.
- `TruncatedSVD(n_components=128)` — projects sparse TF-IDF matrix to a dense 128-dim semantic space.
- L2-normalised vectors → cosine similarity via FAISS `IndexFlatIP` (inner product on unit vectors = cosine).

**Why TF-IDF+SVD instead of a neural model?**
The corpus is small (15 chunks) and highly domain-specific. Vocabulary is very distinctive — terms like `EU AI Act`, `conformity assessment`, `frontier model` appear almost exclusively in relevant chunks. TF-IDF captures these discriminative n-grams precisely without requiring any model download or GPU.

**Trade-off:** Neural embeddings (e.g. `all-MiniLM-L6-v2`) would generalise better to paraphrased queries. See Failure Analysis for cases where this matters.

---

## Routing Logic

The router is **fully explicit and inspectable** — every decision is logged with the exact signal values and threshold constants that triggered it. "Let the LLM decide" is never used at any stage.

### Stage 1: OUT_OF_SCOPE Gate

```
Signal A: domain_kw_count
  Count of AI-regulation vocabulary tokens in the query.
  ~80 terms: ai, eu, regulation, compliance, penalty,
  frontier, gdpr, nist, conformity, 2022-2027, etc.

Signal B: chunk_term_overlap
  Fraction of non-stopword query tokens found in top retrieved chunk.

Rule A: domain_kw_count == 0 → OUT_OF_SCOPE
  No regulation vocabulary at all → definitively off-topic.

Rule B: domain_kw_count == 1 AND chunk_term_overlap < 0.25 → OUT_OF_SCOPE
  Marginal domain match AND topic absent from corpus.
```

### Stage 2: Linguistic Pattern Matching

Regex patterns applied to the lowercased query. Synthesis checked first (more specific):

**SYNTHESIS patterns:**
```
how do .{0,40}differ
compare / contrast / comparison
difference(s) between
what are (the) common / shared / themes
what position(s)
across (all) documents / jurisdictions
(eu|us|china) ... differ/compare/vs
```

**FACTUAL patterns:**
```
^what (is|are|does|must|do|did) (the|a|chatbots|eu|us|china...)
^when did
in what year
how much / how many
what (amount|fine|penalty|date|year|threshold)
come into (force|effect)
^list / name / define
```

### Stage 3: Similarity Fallback

If no linguistic pattern matched:
```
score ≥ 0.50 AND gap(1st vs 2nd chunk) ≥ 0.05 → FACTUAL
else → SYNTHESIS
```

---

## Evaluation Results

### Summary (from actual evaluate.py run):

| Metric | Score |
|--------|-------|
| **Routing Accuracy** | 80% (12/15) |
| **Retrieval Hit Rate** | 100% (10/10 applicable) |
| **Avg Keyword Overlap** | 0.706 |
| **Avg ROUGE-1 F1** | ~0.35 |

### Per-query breakdown:

| ID | Expected | Predicted | Routing | Retrieval |
|----|----------|-----------|---------|-----------|
| F1 | FACTUAL | FACTUAL | PASS | PASS |
| F2 | FACTUAL | FACTUAL | PASS | PASS |
| F3 | FACTUAL | FACTUAL | PASS | PASS |
| F4 | FACTUAL | FACTUAL | PASS | PASS |
| F5 | FACTUAL | FACTUAL | PASS | PASS |
| S1 | SYNTHESIS | SYNTHESIS | PASS | PASS |
| S2 | SYNTHESIS | SYNTHESIS | PASS | PASS |
| S3 | SYNTHESIS | FACTUAL | FAIL | PASS |
| S4 | SYNTHESIS | SYNTHESIS | PASS | PASS |
| S5 | SYNTHESIS | FACTUAL | FAIL | PASS |
| O1 | OUT_OF_SCOPE | OUT_OF_SCOPE | PASS | N/A |
| O2 | OUT_OF_SCOPE | OUT_OF_SCOPE | PASS | N/A |
| O3 | OUT_OF_SCOPE | OUT_OF_SCOPE | PASS | N/A |
| O4 | OUT_OF_SCOPE | FACTUAL | FAIL | N/A |
| O5 | OUT_OF_SCOPE | OUT_OF_SCOPE | PASS | N/A |

### Test Questions (15 total, 5 per type)

**FACTUAL:**
- F1: EU AI Act prohibited-system penalty amounts
- F2: When China generative AI regulations came into force
- F3: Frontier model computational threshold (US Executive Order)
- F4: What chatbots must disclose (EU AI Act)
- F5: Year GPAI model obligations apply

**SYNTHESIS:**
- S1: US vs EU regulatory approach differences
- S2: CRAID positions on EU AI Act and US Executive Order
- S3: Common themes across all regulatory frameworks
- S4: How penalty figures differ across documents
- S5: Technical documentation requirements for high-risk AI

**OUT_OF_SCOPE:**
- O1: Capital of France
- O2: How RLHF works technically
- O3: Nvidia stock price
- O4: AI regulations in Brazil/Latin America
- O5: Who invented the transformer architecture

### Metrics Explained

| Metric | Definition | How measured |
|--------|-----------|--------------|
| **Routing Accuracy** | Predicted type == expected type | Exact match |
| **Retrieval Hit Rate** | Expected source doc in top-3 retrieved | Doc name in retrieved set |
| **Keyword Overlap** | Fraction of expected keywords found in answer | Jaccard over keyword list |
| **ROUGE-1 F1** | Unigram overlap with reference answer | `rouge-score` library, stemmed |

---

## LLM Used

**Model:** `llama-3.3-70b-versatile` via **Groq API** (free tier)

Each query type uses a different system prompt:
- **FACTUAL:** Strict — answer only from the provided excerpt, cite source, no additions
- **SYNTHESIS:** Analytical — combine sources, note agreements and contradictions, cite all
- **OUT_OF_SCOPE:** Refusal — explicitly state information is not available, no general knowledge

---

## Module Reference

| File | Purpose |
|------|---------|
| `ingest.py` | Load docs → chunk → embed → build FAISS index |
| `router.py` | Retrieve top-K chunks + classify query (3-stage pipeline) |
| `generator.py` | Call Groq API with type-appropriate prompt |
| `agent.py` | CLI entrypoint: single query or interactive mode |
| `evaluate.py` | 15-question eval loop → results table + CSV |
| `run_all.sh` | Single command: ingest → evaluate |

---

## Contradictory Information Handling

Document 1 cites **€30M / 6%** for the highest EU AI Act penalty tier.
Documents 2 and 4 both cite **€35M / 7%**, explicitly noting these reflect the final published text.

The system handles this by surfacing chunks from all relevant documents in SYNTHESIS queries — the generator receives both versions and reconciles them.

Actual system output for S4 ("How do penalty figures differ across documents?"):
> *"Document 1 cites 30 million euros / 6%, while Documents 2 and 4 cite 35 million euros / 7%. Document 4 explicitly notes these higher figures reflect the final published regulation and that earlier sources should be disregarded."*

---

## Known Limitations

See `FAILURES.md` for full failure analysis with root causes and proposed fixes.

1. **FACTUAL/SYNTHESIS boundary unreliable at Stage 3** — TF-IDF similarity scores are not well-calibrated on only 15 chunks. Stage 3 fallback can misclassify synthesis queries that happen to score high on a single chunk.
2. **"In-scope topic, absent answer" passes OOS gate** — queries about Brazil or other uncovered jurisdictions contain domain keywords so they pass Stage 1 and route as SYNTHESIS. Correctness then depends on the generator's refusal behaviour rather than routing logic.
3. **Neural embeddings would improve paraphrase handling** — TF-IDF cannot reliably match paraphrased queries to the correct chunks the way a semantic embedding model would.
