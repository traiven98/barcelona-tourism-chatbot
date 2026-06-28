"""
4_compare_retrievers.py

Compares three retrieval methods on the same queries:
    1) Dense    — semantic search (embeddings, Chroma)
    2) BM25     — classic keyword search (sparse, rank_bm25)
    3) Hybrid   — fusion via Reciprocal Rank Fusion

Covers course lectures:
    Lecture 3 (Preprocessing): tokenization, lowercase, stopwords
    Lecture 7 (Information Retrieval): TF-IDF/BM25, dense, hybrid

Run from the Barcelona folder:
    python3 4_compare_retrievers.py
"""

import warnings; warnings.filterwarnings("ignore")
import csv
import json
import re
import unicodedata
from rank_bm25 import BM25Okapi
import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_PATH = "./chroma_db"

# -- PREPROCESSING (Lecture 3) -----------------------------
# Stopwords — the most frequent function words that carry no meaning
# on their own and distort BM25 ranking.
# A minimal English set (~70 words).
EN_STOPWORDS = set("""
a an the and or but if then else with at on in into to from of for by is are was
were be been being have has had do does did this that these those it its as not
no than so very can could should would will just only also more most some any all
i you he she we they me him her us them my your his their our its over under up
down out off about between through during before after above below near
""".split())


def strip_accents(text: str) -> str:
    """'Família' -> 'Familia', 'Güell' -> 'Guell', 'Tàpies' -> 'Tapies'.
    Solves the classic problem where BM25 treats 'familia' and 'família' as
    different tokens, which breaks search for proper names with Catalan diacritics."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def tokenize(text: str) -> list:
    """lowercase -> normalize diacritics -> tokenize -> drop stopwords + 1-2 letters."""
    text = strip_accents(text.lower())
    tokens = re.findall(r"[a-z]+", text)  # after strip_accents: pure ASCII
    return [t for t in tokens if t not in EN_STOPWORDS and len(t) > 2]


# -- DOCUMENT LOADING --------------------------------------
def load_documents():
    """Return two lists: restaurants and attractions.
    Each item is a dict with id/name/text for BM25 + a link back to Chroma."""

    restaurants = []
    with open("barcelona-guide/data/barcelona_restaurants_final.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            restaurants.append({
                "id": f"rest_{i}",
                "name": r["Name"],
                "text": r["text"],
                "meta": r,
            })

    attractions = []
    with open("barcelona-guide/data/barcelona_pois.json", encoding="utf-8") as f:
        for i, p in enumerate(json.load(f)):
            text_for_bm25 = " ".join([
                p["name"],
                p.get("district", ""),
                p.get("content", ""),
                p.get("address", ""),
            ])
            attractions.append({
                "id": f"poi_{i}",
                "name": p["name"],
                "text": text_for_bm25,
                "meta": p,
            })

    return restaurants, attractions


# -- BM25 --------------------------------------------------
def build_bm25(docs):
    """Build a BM25 index. docs[i]['text'] is tokenized."""
    tokenized = [tokenize(d["text"]) for d in docs]
    return BM25Okapi(tokenized)


def search_bm25(bm25, docs, query, n=5):
    q_tokens = tokenize(query)
    if not q_tokens:
        return []
    scores = bm25.get_scores(q_tokens)
    top_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
    return [{
        "rank": rank + 1,
        "name": docs[i]["name"],
        "score": float(scores[i]),
    } for rank, i in enumerate(top_idx) if scores[i] > 0]


# -- DENSE (via Chroma) ------------------------------------
def search_dense(model, coll, query, n=5):
    emb = model.encode([query]).tolist()
    res = coll.query(query_embeddings=emb, n_results=n)
    out = []
    for rank, (doc, meta, dist) in enumerate(zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    )):
        out.append({
            "rank": rank + 1,
            "name": meta.get("name", "?"),
            "score": 1 - dist,  # Chroma returns a "distance"; convert to similarity
        })
    return out


# -- HYBRID (Reciprocal Rank Fusion) -----------------------
def rrf_merge(bm25_results, dense_results, k=60, n=5):
    """
    Reciprocal Rank Fusion.
    For each document: score = sum over rankers of 1 / (k + rank).
    k=60 is the standard value from the original paper (Cormack et al. 2009).
    A document ranked highly by both methods gets the highest combined score.
    """
    scores = {}
    for r in bm25_results:
        scores[r["name"]] = scores.get(r["name"], 0) + 1 / (k + r["rank"])
    for r in dense_results:
        scores[r["name"]] = scores.get(r["name"], 0) + 1 / (k + r["rank"])
    top = sorted(scores.items(), key=lambda x: -x[1])[:n]
    return [{"rank": i + 1, "name": name, "score": s} for i, (name, s) in enumerate(top)]


# -- OUTPUT ------------------------------------------------
def print_comparison(query, bm25_r, dense_r, hybrid_r):
    print("=" * 78)
    print(f"QUERY: «{query}»")
    print("=" * 78)
    rows = max(len(bm25_r), len(dense_r), len(hybrid_r), 5)
    print(f"{'#':<3} {'BM25 (keyword)':<25} {'Dense (semantic)':<25} {'Hybrid (RRF)':<25}")
    print("-" * 78)
    for i in range(rows):
        a = bm25_r[i]["name"][:24]   if i < len(bm25_r)   else ""
        b = dense_r[i]["name"][:24]  if i < len(dense_r)  else ""
        c = hybrid_r[i]["name"][:24] if i < len(hybrid_r) else ""
        print(f"{i+1:<3} {a:<25} {b:<25} {c:<25}")


# -- MAIN --------------------------------------------------
def main():
    print("Loading model and data ...")
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    restaurants, attractions = load_documents()
    print(f"Loaded {len(restaurants)} restaurants, {len(attractions)} attractions.")

    print("Building BM25 indices ...")
    bm25_rest = build_bm25(restaurants)
    bm25_attr = build_bm25(attractions)
    rest_coll = client.get_collection("restaurants")
    attr_coll = client.get_collection("attractions")

    # Show what preprocessing looks like on one example
    print(f"\n-- Preprocessing example --")
    sample_text = restaurants[0]["text"]
    print(f"Original text: {sample_text}")
    print(f"After tokenize: {tokenize(sample_text)}")

    # Test queries (English — all three methods work; Russian — dense only)
    TEST_QUERIES = [
        ("EN attractions", "Gaudi architecture buildings",   attractions, bm25_attr, attr_coll),
        ("EN attractions", "beach for family with kids",     attractions, bm25_attr, attr_coll),
        ("EN attractions", "Sagrada Familia",                attractions, bm25_attr, attr_coll),
        ("EN restaurants", "italian pizza place",            restaurants, bm25_rest, rest_coll),
        ("RU attractions", "архитектура Гауди",              attractions, bm25_attr, attr_coll),
    ]

    for label, query, docs, bm25, coll in TEST_QUERIES:
        bm25_r   = search_bm25(bm25, docs, query, n=5)
        dense_r  = search_dense(model, coll, query, n=5)
        hybrid_r = rrf_merge(bm25_r, dense_r, n=5)
        print(f"\n[{label}]")
        print_comparison(query, bm25_r, dense_r, hybrid_r)


if __name__ == "__main__":
    main()
