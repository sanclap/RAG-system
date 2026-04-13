import os, requests

API_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_FACTUAL = (
    "You are a precise AI regulation expert. "
    "Answer the question using ONLY the provided document excerpt. "
    "Be concise (2-4 sentences) and cite the source document name. "
    "Do NOT add any information not present in the excerpt."
)
SYSTEM_SYNTHESIS = (
    "You are an AI regulation analyst. "
    "Synthesise a complete answer using ONLY the provided document excerpts. "
    "Explicitly note where documents agree, disagree, or provide complementary information. "
    "Cite source documents by name. Do NOT hallucinate or add outside knowledge."
)
SYSTEM_OUT_OF_SCOPE = (
    "You are an honest AI assistant. "
    "The provided documents do not contain sufficient information to answer this query. "
    "State clearly and concisely that the information is not available in the knowledge base. "
    "Do NOT attempt to answer from general knowledge under any circumstances."
)

def build_context(retrieved, max_chunks):
    parts = []
    for r in retrieved[:max_chunks]:
        parts.append(
            f"[Source: {r['doc']} | chunk {r['chunk_id']} | score={r['score']:.3f}]\n{r['text']}"
        )
    return "\n\n---\n\n".join(parts)

def call_openai(system_prompt, user_message):
    api_key = os.environ.get("GROQ_API_KEY", "")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    body = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "max_tokens": 1000,
    }
    resp = requests.post(API_URL, headers=headers, json=body)
    data = resp.json()
    if "choices" not in data:
        raise RuntimeError(f"API error: {data}")
    return data["choices"][0]["message"]["content"]

def generate_answer(query, query_type, retrieved):
    if query_type == "OUT_OF_SCOPE":
        ctx = build_context(retrieved, 2)
        return call_openai(SYSTEM_OUT_OF_SCOPE,
                           f"Query: {query}\n\nBest matching excerpts (low relevance):\n{ctx}")
    elif query_type == "FACTUAL":
        ctx = build_context(retrieved, 2)
        return call_openai(SYSTEM_FACTUAL,
                           f"Query: {query}\n\nDocument excerpts:\n{ctx}")
    else:
        ctx = build_context(retrieved, 4)
        return call_openai(SYSTEM_SYNTHESIS,
                           f"Query: {query}\n\nDocument excerpts:\n{ctx}")