"""
Agentic RAG Agent — Main Interface
Usage: python agent.py "Your question here"
       python agent.py --interactive
"""
import sys
from router import load_retriever, retrieve, route
import os
from generator import generate_answer

def run_query(query, index, chunks, tfidf, svd, verbose=True):
    retrieved = retrieve(query, index, chunks, tfidf, svd)
    query_type, routing_reason, retrieved = route(query, retrieved)
    if verbose:
        print(f"\n{'='*60}")
        print(f"Query : {query}")
        print(f"Route : {query_type}")
        print(f"Reason: {routing_reason}")
        for r in retrieved[:3]:
            print(f"  [{r['doc']} chunk {r['chunk_id']} score={r['score']:.3f}]")
        print()
    answer = generate_answer(query, query_type, retrieved)
    if verbose:
        print(f"Answer:\n{answer}\n{'='*60}")
    return {"query": query, "query_type": query_type,
            "routing_reason": routing_reason, "answer": answer}

def main():
    print("Loading retriever...")
    index, chunks, tfidf, svd = load_retriever()
    if "--interactive" in sys.argv:
        print("Interactive mode. Type 'quit' to exit.\n")
        while True:
            q = input("Query> ").strip()
            if q.lower() in ("quit","exit","q"): break
            if q: run_query(q, index, chunks, tfidf, svd)
    elif len(sys.argv) > 1:
        run_query(" ".join(sys.argv[1:]), index, chunks, tfidf, svd)
    else:
        print('Usage: python agent.py "question" OR python agent.py --interactive')

if __name__ == "__main__":
    main()
