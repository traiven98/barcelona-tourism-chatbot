"""
5_evaluate.py — retrieval-quality evaluation on the labeled eval-set.

Runs every query in eval/queries.json through three retrieval methods
(BM25 / Dense / Hybrid) and computes quality metrics:
    Precision@5 — of the 5 shown, how many are relevant
    Recall@5    — of all relevant items, how many landed in the top-5
    MRR         — how high the first relevant result appears

Evaluated separately:
    1) Attractions retrieval — on queries with gold_attractions
    2) Restaurants retrieval — on queries with gold_restaurants

Run from the Barcelona folder:
    python3 5_evaluate.py

Results are printed to the console and saved to eval/results.md (for the report).
"""

import warnings; warnings.filterwarnings("ignore")
import csv
import json
import re
import unicodedata
from pathlib import Path
from rank_bm25 import BM25Okapi
import chromadb
from sentence_transformers import SentenceTransformer

K = 5
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
ROOT = Path(__file__).parent
DATA = ROOT / "barcelona-guide/data"

# -- Preprocessing (same as in 4_compare_retrievers.py) ----
EN_STOPWORDS = set("""
a an the and or but if then else with at on in into to from of for by is are was
were be been being have has had do does did this that these those it its as not
no than so very can could should would will just only also more most some any all
i you he she we they me him her us them my your his their our its over under up
down out off about between through during before after above below near
""".split())

def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                    if not unicodedata.combining(c))

def tokenize(text):
    text = strip_accents(text.lower())
    return [t for t in re.findall(r"[a-z]+", text)
            if t not in EN_STOPWORDS and len(t) > 2]

def norm_name(s):
    """Normalize a name for comparing retrieved vs gold."""
    s = strip_accents(s.lower())
    s = s.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", s).strip()


# -- Load data ---------------------------------------------
print("Loading model + data ...")
model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
attr_coll = client.get_collection("attractions")
rest_coll = client.get_collection("restaurants")

restaurants = []
with open(DATA / "barcelona_restaurants_final.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        restaurants.append({"name": r["Name"], "text": r["text"]})

attractions = []
with open(DATA / "barcelona_pois.json", encoding="utf-8") as f:
    for p in json.load(f):
        text = f"{p['name']} in {p['district']}. {p.get('content','')} {p.get('address','')}"
        attractions.append({"name": p["name"], "text": text, "type": p["type"]})

bm25_attr = BM25Okapi([tokenize(d["text"]) for d in attractions])
bm25_rest = BM25Okapi([tokenize(d["text"]) for d in restaurants])

with open(ROOT / "eval/queries.json", encoding="utf-8") as f:
    queries = json.load(f)


# -- Retrieval methods: return a ranked list of names ------
# exclude_types — POI types to drop from results (e.g. {"sleep"} = hotels).
def search_bm25(query, docs, bm25, k, exclude_types=None):
    q = tokenize(query)
    if not q:
        return []
    scores = bm25.get_scores(q)
    top = sorted(range(len(scores)), key=lambda i: -scores[i])
    out = []
    for i in top:
        if scores[i] <= 0:
            break
        if exclude_types and docs[i].get("type") in exclude_types:
            continue
        out.append(docs[i]["name"])
        if len(out) >= k:
            break
    return out

def search_dense(query, coll, k, exclude_types=None):
    emb = model.encode([query]).tolist()
    where = None
    if exclude_types:
        # Chroma: keep only records whose type is NOT in exclude_types
        where = {"type": {"$nin": list(exclude_types)}}
    try:
        res = coll.query(query_embeddings=emb, n_results=k, where=where)
    except Exception:
        # the restaurants collection has no 'type' field — skip the filter
        res = coll.query(query_embeddings=emb, n_results=k)
    return [m.get("name", "?") for m in res["metadatas"][0]]

def search_hybrid(query, docs, bm25, coll, k, rrf_k=60, exclude_types=None):
    bm25_list = search_bm25(query, docs, bm25, k * 2, exclude_types)
    dense_list = search_dense(query, coll, k * 2, exclude_types)
    scores = {}
    for rank, name in enumerate(bm25_list):
        scores[name] = scores.get(name, 0) + 1 / (rrf_k + rank)
    for rank, name in enumerate(dense_list):
        scores[name] = scores.get(name, 0) + 1 / (rrf_k + rank)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [name for name, _ in ranked][:k]


# -- Metrics -----------------------------------------------
def precision_at_k(retrieved, gold, k):
    if not retrieved:
        return 0.0
    gold_n = {norm_name(g) for g in gold}
    hits = sum(1 for r in retrieved[:k] if norm_name(r) in gold_n)
    return hits / k

def recall_at_k(retrieved, gold, k):
    if not gold:
        return None
    gold_n = {norm_name(g) for g in gold}
    hits = sum(1 for r in retrieved[:k] if norm_name(r) in gold_n)
    return hits / len(gold_n)

def reciprocal_rank(retrieved, gold):
    gold_n = {norm_name(g) for g in gold}
    for i, r in enumerate(retrieved):
        if norm_name(r) in gold_n:
            return 1 / (i + 1)
    return 0.0


# -- Run one task (attractions or restaurants) -------------
def evaluate_task(task_name, gold_field, docs, bm25, coll, exclude_types=None):
    relevant_queries = [q for q in queries if q.get(gold_field)]
    methods = {"BM25": [], "Dense": [], "Hybrid": []}

    for q in relevant_queries:
        gold = q[gold_field]
        results = {
            "BM25":   search_bm25(q["query"], docs, bm25, K, exclude_types),
            "Dense":  search_dense(q["query"], coll, K, exclude_types),
            "Hybrid": search_hybrid(q["query"], docs, bm25, coll, K, exclude_types=exclude_types),
        }
        for m, retrieved in results.items():
            methods[m].append({
                "p": precision_at_k(retrieved, gold, K),
                "r": recall_at_k(retrieved, gold, K),
                "rr": reciprocal_rank(retrieved, gold),
            })

    # Average
    rows = []
    for m, scores in methods.items():
        n = len(scores)
        p = sum(s["p"] for s in scores) / n
        r = sum(s["r"] for s in scores) / n
        mrr = sum(s["rr"] for s in scores) / n
        rows.append((m, p, r, mrr))
    return relevant_queries, rows


def format_table(title, n_queries, rows):
    out = [f"\n### {title}  (n={n_queries} queries)\n",
           f"| Method | P@{K} | R@{K} | MRR |",
           "|--------|------|------|-----|"]
    for m, p, r, mrr in rows:
        bold = "**" if m == "Hybrid" else ""
        out.append(f"| {bold}{m}{bold} | {p:.3f} | {r:.3f} | {mrr:.3f} |")
    return "\n".join(out)


# -- MAIN --------------------------------------------------
def main():
    print(f"\nEvaluating {len(queries)} queries, metrics @ top-{K}\n")

    # Baseline run (all POI types, including hotels)
    attr_qs, attr_rows = evaluate_task(
        "attractions", "gold_attractions", attractions, bm25_attr, attr_coll)
    # Ablation: exclude hotels (type=sleep) from attraction results
    _, attr_rows_filt = evaluate_task(
        "attractions", "gold_attractions", attractions, bm25_attr, attr_coll,
        exclude_types={"sleep"})
    rest_qs, rest_rows = evaluate_task(
        "restaurants", "gold_restaurants", restaurants, bm25_rest, rest_coll)

    t1 = format_table("Attraction retrieval — baseline (all POI types)", len(attr_qs), attr_rows)
    t1f = format_table("Attraction retrieval — hotels excluded (ablation)", len(attr_qs), attr_rows_filt)
    t2 = format_table("Restaurant retrieval", len(rest_qs), rest_rows)

    print(t1)
    print(t1f)
    print(t2)

    # Save for the report
    report = (f"# Retrieval evaluation results\n\n"
              f"Eval-set: {len(queries)} labeled queries "
              f"({sum(1 for q in queries if q['language']=='en')} EN, "
              f"{sum(1 for q in queries if q['language']=='ru')} RU). "
              f"Metrics computed at top-{K}.\n"
              f"{t1}\n\n{t1f}\n\n{t2}\n")
    (ROOT / "eval/results.md").write_text(report, encoding="utf-8")
    print(f"\n\nSaved to eval/results.md")


if __name__ == "__main__":
    main()
