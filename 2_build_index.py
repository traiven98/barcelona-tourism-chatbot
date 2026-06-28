"""
2_build_index.py

Builds the search index (ChromaDB) over the cleaned data.

Three collections:
    restaurants   — 5784 restaurants from TripAdvisor
    attractions   — 491 POI from Wikivoyage (see/do/eat/drink/buy/sleep/listing)
    descriptions  — 120 Wikivoyage chunks with general district descriptions

Embedding model: paraphrase-multilingual-MiniLM-L12-v2
    — multilingual, understands RU/EN/ES (needed for the bilingual chat).

Run from the Barcelona folder:
    python3 2_build_index.py

First run:
    - downloads the model (~120 MB) from HuggingFace, once
    - encodes ~6400 texts into embeddings (1-2 minutes)
    - writes the index to ./chroma_db

Re-running is safe: old collections are deleted before writing.
"""

import csv
import json
import chromadb
from sentence_transformers import SentenceTransformer

# -- Config -----------------------------------------------
CHROMA_PATH = "./chroma_db"
RESTAURANTS = "barcelona-guide/data/barcelona_restaurants_final.csv"
POIS        = "barcelona-guide/data/barcelona_pois.json"
PROSE       = "barcelona-guide/data/barcelona_wikivoyage_final.json"
MODEL_NAME  = "paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE  = 500

# Human-readable names for POI types (embedded into the search text)
POI_TYPE_NAMES = {
    "see":     "attraction",
    "do":      "activity",
    "eat":     "restaurant",
    "drink":   "bar",
    "buy":     "shop",
    "sleep":   "hotel",
    "listing": "tourist information",
}


def make_poi_text(p: dict) -> str:
    """Build a readable POI text for the embedder."""
    parts = [f"{p['name']} in {p['district']}."]
    parts.append(f"Type: {POI_TYPE_NAMES.get(p['type'], p['type'])}.")
    if p.get("content"):
        parts.append(p["content"])
    if p.get("address"):
        parts.append(f"Address: {p['address']}.")
    return " ".join(parts)


def safe_meta(value):
    """Chroma dislikes None in metadata — replace it with 'unknown'."""
    if value is None or value == "":
        return "unknown"
    return value


def add_in_batches(coll, docs, ids, embeds, metas):
    """Insert data into Chroma in batches of 500."""
    total = (len(docs) - 1) // BATCH_SIZE + 1
    for i in range(0, len(docs), BATCH_SIZE):
        coll.add(
            documents=docs[i:i+BATCH_SIZE],
            ids=ids[i:i+BATCH_SIZE],
            embeddings=embeds[i:i+BATCH_SIZE],
            metadatas=metas[i:i+BATCH_SIZE],
        )
        print(f"  added batch {i // BATCH_SIZE + 1}/{total}")


def index_restaurants(client, model):
    print("\n" + "=" * 60)
    print("RESTAURANTS")
    print("=" * 60)
    try:
        client.delete_collection("restaurants")
    except Exception:
        pass
    coll = client.get_or_create_collection("restaurants")

    with open(RESTAURANTS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Records to index: {len(rows)}")

    docs = [r["text"] for r in rows]
    ids  = [f"rest_{i}" for i in range(len(rows))]
    metas = [{
        "source":    "tripadvisor",
        "name":      r["Name"],
        "cuisine":   safe_meta(r["Cuisine Style"]),
        "rating":    safe_meta(r["Rating"]),
        "price":     safe_meta(r["Price Range"]),
        "n_reviews": safe_meta(r["Number of Reviews"]),
    } for r in rows]

    print("Encoding texts ...")
    embeds = model.encode(docs, show_progress_bar=True, batch_size=64).tolist()
    add_in_batches(coll, docs, ids, embeds, metas)
    print(f"Indexed {coll.count()} restaurants")


def index_attractions(client, model):
    print("\n" + "=" * 60)
    print("ATTRACTIONS (Wikivoyage POI)")
    print("=" * 60)
    try:
        client.delete_collection("attractions")
    except Exception:
        pass
    coll = client.get_or_create_collection("attractions")

    with open(POIS, encoding="utf-8") as f:
        pois = json.load(f)
    print(f"Records to index: {len(pois)}")

    docs = [make_poi_text(p) for p in pois]
    ids  = [f"poi_{i}" for i in range(len(pois))]
    metas = [{
        "source":     "wikivoyage",
        "name":       p["name"],
        "type":       p["type"],
        "district":   p["district"],
        "has_coords": bool(p.get("lat")),
        "address":    safe_meta(p.get("address")),
    } for p in pois]

    print("Encoding texts ...")
    embeds = model.encode(docs, show_progress_bar=True, batch_size=64).tolist()
    add_in_batches(coll, docs, ids, embeds, metas)
    print(f"Indexed {coll.count()} attractions")


def index_descriptions(client, model):
    print("\n" + "=" * 60)
    print("DESCRIPTIONS (Wikivoyage prose)")
    print("=" * 60)
    try:
        client.delete_collection("descriptions")
    except Exception:
        pass
    coll = client.get_or_create_collection("descriptions")

    with open(PROSE, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Records to index: {len(chunks)}")

    docs  = [c["text"] for c in chunks]
    ids   = [c["id"]   for c in chunks]
    metas = [{
        "source":  "wikivoyage_prose",
        "title":   c["metadata"]["title"],
        "section": c["metadata"]["section"],
    } for c in chunks]

    print("Encoding texts ...")
    embeds = model.encode(docs, show_progress_bar=True, batch_size=64).tolist()
    add_in_batches(coll, docs, ids, embeds, metas)
    print(f"Indexed {coll.count()} prose chunks")


def main():
    print(f"Loading model: {MODEL_NAME}")
    print("(first run downloads ~120 MB)")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded.")

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    index_restaurants(client, model)
    index_attractions(client, model)
    index_descriptions(client, model)

    # Summary
    print("\n" + "=" * 60)
    print("DONE — final collection sizes:")
    for name in ("restaurants", "attractions", "descriptions"):
        coll = client.get_collection(name)
        print(f"  {name:<14}: {coll.count():>5}")
    print("=" * 60)


if __name__ == "__main__":
    main()
