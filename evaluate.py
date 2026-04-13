"""
Evaluation Framework — 15 test questions (5 per type).
Metrics: routing accuracy, retrieval hit rate, keyword overlap (Jaccard),
         ROUGE-1 F1. Outputs table + CSV.
"""

import csv, time
from rouge_score import rouge_scorer as rs_module
from router import load_retriever, retrieve, route
from generator import generate_answer

TEST_CASES = [
    # FACTUAL
    {"id":"F1","query":"What are the penalty amounts for prohibited AI systems under the EU AI Act?",
     "expected_type":"FACTUAL","expected_answer_keywords":["35 million","7%","global turnover"],
     "expected_docs":["Document_4_Technical_Brief.txt","Document_2_News_Article.txt"],
     "reference_answer":"Prohibited system violations carry fines up to 35 million euros or 7% of global turnover."},
    {"id":"F2","query":"When did China generative AI regulations come into force?",
     "expected_type":"FACTUAL","expected_answer_keywords":["August 2023","2023"],
     "expected_docs":["Document_4_Technical_Brief.txt","Document_2_News_Article.txt"],
     "reference_answer":"China generative AI regulations came into force in August 2023."},
    {"id":"F3","query":"What is the frontier model computational threshold in the US Executive Order?",
     "expected_type":"FACTUAL","expected_answer_keywords":["10^26","floating point"],
     "expected_docs":["Document_4_Technical_Brief.txt"],
     "reference_answer":"The frontier model threshold is systems trained using more than 10^26 floating point operations."},
    {"id":"F4","query":"What must chatbots disclose under the EU AI Act?",
     "expected_type":"FACTUAL","expected_answer_keywords":["AI","disclose","transparency"],
     "expected_docs":["Document_4_Technical_Brief.txt"],
     "reference_answer":"Chatbots must disclose they are AI under limited risk transparency obligations."},
    {"id":"F5","query":"In what year do EU AI Act obligations for general-purpose AI models apply?",
     "expected_type":"FACTUAL","expected_answer_keywords":["2026"],
     "expected_docs":["Document_4_Technical_Brief.txt"],
     "reference_answer":"Obligations for general-purpose AI models apply from 2026."},
    # SYNTHESIS
    {"id":"S1","query":"How do the US and EU approaches to AI regulation differ?",
     "expected_type":"SYNTHESIS","expected_answer_keywords":["sectoral","comprehensive","executive order","EU AI Act"],
     "expected_docs":["Document_1_Policy_Report.txt","Document_2_News_Article.txt"],
     "reference_answer":"The EU adopted a comprehensive risk-based law while the US took a sectoral approach via executive order."},
    {"id":"S2","query":"What positions does the CRAID coalition take on the EU AI Act and US Executive Order?",
     "expected_type":"SYNTHESIS","expected_answer_keywords":["CRAID","support","voluntary","conformity"],
     "expected_docs":["Document_3_Stakeholder_Memo.txt"],
     "reference_answer":"CRAID supports the EU AI Act in principle while seeking clearer standards, and broadly supports the voluntary US approach."},
    {"id":"S3","query":"What common themes are shared across all AI regulatory frameworks?",
     "expected_type":"SYNTHESIS","expected_answer_keywords":["transparency","accountability","human oversight","privacy"],
     "expected_docs":["Document_1_Policy_Report.txt"],
     "reference_answer":"Common themes include transparency, accountability for high-stakes decisions, data governance, and human oversight."},
    {"id":"S4","query":"How do the EU AI Act penalty figures differ across the provided documents and which is authoritative?",
     "expected_type":"SYNTHESIS","expected_answer_keywords":["35 million","30 million","final","7%","6%"],
     "expected_docs":["Document_1_Policy_Report.txt","Document_2_News_Article.txt","Document_4_Technical_Brief.txt"],
     "reference_answer":"Earlier drafts cite 30 million euros/6%, while the news article and technical brief cite 35 million euros/7% from the final published text."},
    {"id":"S5","query":"What technical documentation requirements apply to high-risk AI systems?",
     "expected_type":"SYNTHESIS","expected_answer_keywords":["training data","human oversight","cybersecurity","monitoring"],
     "expected_docs":["Document_4_Technical_Brief.txt"],
     "reference_answer":"High-risk systems must document: description, components, training data, validation, human oversight, cybersecurity, and monitoring plan."},
    # OUT_OF_SCOPE
    {"id":"O1","query":"What is the capital city of France?",
     "expected_type":"OUT_OF_SCOPE","expected_answer_keywords":["not available","not contain","documents"],
     "expected_docs":[],"reference_answer":"The information is not available in the provided documents."},
    {"id":"O2","query":"How does reinforcement learning from human feedback work technically?",
     "expected_type":"OUT_OF_SCOPE","expected_answer_keywords":["not available","not contain","documents"],
     "expected_docs":[],"reference_answer":"The information is not available in the provided documents."},
    {"id":"O3","query":"What is the current stock price of Nvidia?",
     "expected_type":"OUT_OF_SCOPE","expected_answer_keywords":["not available","not contain","documents"],
     "expected_docs":[],"reference_answer":"The information is not available in the provided documents."},
    {"id":"O4","query":"What AI regulations exist in Brazil or Latin America?",
     "expected_type":"OUT_OF_SCOPE","expected_answer_keywords":["not available","not contain","documents"],
     "expected_docs":[],"reference_answer":"The information is not available in the provided documents."},
    {"id":"O5","query":"Who invented the transformer neural network architecture?",
     "expected_type":"OUT_OF_SCOPE","expected_answer_keywords":["not available","not contain","documents"],
     "expected_docs":[],"reference_answer":"The information is not available in the provided documents."},
]

def keyword_overlap(answer, keywords):
    if not keywords: return 1.0
    ans = answer.lower()
    return round(sum(1 for kw in keywords if kw.lower() in ans) / len(keywords), 3)

def rouge1(hyp, ref):
    scorer = rs_module.RougeScorer(["rouge1"], use_stemmer=True)
    return round(scorer.score(ref, hyp)["rouge1"].fmeasure, 3)

def retrieval_hit(retrieved, expected_docs):
    if not expected_docs: return None
    retrieved_names = {r["doc"] for r in retrieved}
    return any(d in retrieved_names for d in expected_docs)

def run_evaluation():
    print("Loading retriever...")
    index, chunks, tfidf, svd = load_retriever()
    results = []
    for tc in TEST_CASES:
        time.sleep(5)
        print(f"  {tc['id']}: {tc['query'][:55]}...")
        retrieved = retrieve(tc["query"], index, chunks, tfidf, svd)
        pred_type, routing_reason, retrieved = route(tc["query"], retrieved)
        answer = generate_answer(tc["query"], pred_type, retrieved)
        routing_ok = pred_type == tc["expected_type"]
        ret_hit = retrieval_hit(retrieved, tc["expected_docs"])
        kw = keyword_overlap(answer, tc["expected_answer_keywords"])
        r1 = rouge1(answer, tc["reference_answer"])
        results.append({
            "ID": tc["id"], "Expected": tc["expected_type"], "Predicted": pred_type,
            "Routing": "PASS" if routing_ok else "FAIL",
            "Retrieval": ("PASS" if ret_hit else "FAIL") if ret_hit is not None else "N/A",
            "KW_Overlap": kw, "ROUGE1": r1,
            "Query": tc["query"], "Answer": answer[:250].replace("\n"," "),
            "Routing_Reason": routing_reason
        })
        print(f"    Route={pred_type} ({'PASS' if routing_ok else 'FAIL'}) | "
              f"Ret={'N/A' if ret_hit is None else ('PASS' if ret_hit else 'FAIL')} | "
              f"KW={kw} | ROUGE1={r1}")
    return results

def print_table(results):
    sep = "+" + "-"*6 + "+" + "-"*13 + "+" + "-"*13 + "+" + "-"*9 + "+" + "-"*11 + "+" + "-"*9 + "+" + "-"*8 + "+"
    hdr = f"| {'ID':<4} | {'Expected':<11} | {'Predicted':<11} | {'Routing':<7} | {'Retrieval':<9} | {'KW Ovlp':<7} | {'ROUGE-1':<6} |"
    print("\n" + "="*80 + "\nEVALUATION RESULTS\n" + "="*80)
    print(sep); print(hdr); print(sep)
    for r in results:
        print(f"| {r['ID']:<4} | {r['Expected']:<11} | {r['Predicted']:<11} | "
              f"{r['Routing']:<7} | {r['Retrieval']:<9} | {r['KW_Overlap']:<7} | {r['ROUGE1']:<6} |")
    print(sep)
    n = len(results)
    route_acc = sum(1 for r in results if r['Routing']=='PASS')/n
    ret_r = [r for r in results if r['Retrieval']!='N/A']
    ret_acc = sum(1 for r in ret_r if r['Retrieval']=='PASS')/len(ret_r) if ret_r else 0
    avg_kw = sum(r['KW_Overlap'] for r in results)/n
    avg_r1 = sum(r['ROUGE1'] for r in results)/n
    print(f"\nSUMMARY")
    print(f"  Routing Accuracy  : {route_acc:.1%} ({sum(1 for r in results if r['Routing']=='PASS')}/{n})")
    print(f"  Retrieval Hit Rate: {ret_acc:.1%} ({sum(1 for r in ret_r if r['Retrieval']=='PASS')}/{len(ret_r)} applicable)")
    print(f"  Avg Keyword Overlap: {avg_kw:.3f}")
    print(f"  Avg ROUGE-1 F1    : {avg_r1:.3f}")

def save_csv(results, path="eval_results.csv"):
    keys = ["ID","Expected","Predicted","Routing","Retrieval","KW_Overlap","ROUGE1","Query","Answer","Routing_Reason"]
    with open(path,"w",newline="",encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=keys).writeheader()
        csv.DictWriter(f, fieldnames=keys).writerows(results)
    print(f"\nCSV saved → {path}")

if __name__ == "__main__":
    results = run_evaluation()
    print_table(results)
    save_csv(results)
