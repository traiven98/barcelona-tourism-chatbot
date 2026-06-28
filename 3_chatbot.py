"""
3_chatbot.py — Barcelona Travel Guide chatbot (browser UI).

Architecture:
  1) Retrieval:  hybrid (BM25 + dense via Reciprocal Rank Fusion)
                 — same logic as in 4_compare_retrievers.py
  2) Generation: local LLM via Ollama (HTTP API on localhost:11434)
                 Model: qwen3.5:9b (change OLLAMA_MODEL below if needed)

No external API keys and no per-query cost.
If Ollama is not running, the app shows only the retrieval results
(retrieval preview) and reports the generation error.

Run from the Barcelona folder:
    python3 3_chatbot.py

Open in browser: http://127.0.0.1:7860
Stop: Ctrl+C in the terminal.
"""

import warnings; warnings.filterwarnings("ignore")
import os
import sys
import csv
import json
import re
import unicodedata
import urllib.request
import urllib.error

import gradio as gr
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# -- Paths and constants -----------------------------------
CHROMA_PATH      = "./chroma_db"
RESTAURANTS_PATH = "barcelona-guide/data/barcelona_restaurants_final.csv"
POIS_PATH        = "barcelona-guide/data/barcelona_pois.json"
MODEL_NAME       = "paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_URL       = "http://localhost:11434/api/chat"
OLLAMA_MODEL     = "qwen3.5:9b"  # change here if your tag is different
OLLAMA_TIMEOUT   = 180            # seconds to wait for a response

if not os.path.exists(CHROMA_PATH):
    print(f"ERROR: '{CHROMA_PATH}' not found.")
    print("Run this first:  python3 2_build_index.py")
    sys.exit(1)

# -- Preprocessing (same as in 4_compare_retrievers.py) ----
EN_STOPWORDS = set("""
a an the and or but if then else with at on in into to from of for by is are was
were be been being have has had do does did this that these those it its as not
no than so very can could should would will just only also more most some any all
i you he she we they me him her us them my your his their our its over under up
down out off about between through during before after above below near
""".split())

def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                    if not unicodedata.combining(c))

def tokenize(text: str) -> list:
    text = strip_accents(text.lower())
    return [t for t in re.findall(r"[a-z]+", text)
            if t not in EN_STOPWORDS and len(t) > 2]


# -- One-time load at startup ------------------------------
print("Loading model + data ...")
model = SentenceTransformer(MODEL_NAME)
client_db = chromadb.PersistentClient(path=CHROMA_PATH)
rest_coll = client_db.get_collection("restaurants")
attr_coll = client_db.get_collection("attractions")

restaurants = []
with open(RESTAURANTS_PATH, encoding="utf-8") as f:
    for i, r in enumerate(csv.DictReader(f)):
        restaurants.append({
            "name": r["Name"],
            "text": r["text"],
            "cuisine": r["Cuisine Style"],
            "rating": r["Rating"],
            "price": r["Price Range"],
        })

attractions = []
with open(POIS_PATH, encoding="utf-8") as f:
    for p in json.load(f):
        attractions.append({
            "name": p["name"],
            "type": p["type"],
            "district": p["district"],
            "content": p.get("content", ""),
            "address": p.get("address", ""),
            "text": f"{p['name']} in {p['district']}. {p.get('content','')} {p.get('address','')}",
        })

print("Building BM25 indices ...")
bm25_rest = BM25Okapi([tokenize(d["text"]) for d in restaurants])
bm25_attr = BM25Okapi([tokenize(d["text"]) for d in attractions])
print(f"Ready: {len(restaurants)} restaurants + {len(attractions)} attractions indexed.\n")


# -- Hybrid retrieval --------------------------------------
def hybrid_search(query: str, docs: list, bm25, coll, n: int = 5, k: int = 60):
    """Return the top-N documents after Reciprocal Rank Fusion."""
    # BM25
    bm25_ranks = {}
    q_tok = tokenize(query)
    if q_tok:
        scores = bm25.get_scores(q_tok)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:n * 2]
        for rank, i in enumerate(top):
            if scores[i] > 0:
                bm25_ranks[docs[i]["name"]] = (rank, docs[i])
    # Dense
    emb = model.encode([query]).tolist()
    res = coll.query(query_embeddings=emb, n_results=n * 2)
    dense_ranks = {}
    for rank, (doc_text, meta) in enumerate(zip(res["documents"][0], res["metadatas"][0])):
        name = meta.get("name", "?")
        # Reuse the same object from docs if present
        match = next((d for d in docs if d["name"] == name), None) or {"name": name, "text": doc_text}
        dense_ranks[name] = (rank, match)

    # RRF
    rrf_scores = {}
    by_name = {}
    for name, (rank, d) in bm25_ranks.items():
        rrf_scores[name] = rrf_scores.get(name, 0) + 1 / (k + rank)
        by_name[name] = d
    for name, (rank, d) in dense_ranks.items():
        rrf_scores[name] = rrf_scores.get(name, 0) + 1 / (k + rank)
        by_name.setdefault(name, d)
    top = sorted(rrf_scores.items(), key=lambda x: -x[1])[:n]
    return [by_name[name] for name, _ in top]


# -- Output formatting -------------------------------------
def format_preview(attractions_found, restaurants_found):
    lines = ["## 📍 Attractions found"]
    for p in attractions_found:
        lines.append(f"- **{p['name']}** *(type: {p.get('type','?')} · district: {p.get('district','?')})*")
        if p.get("content"):
            lines.append(f"  > {p['content'][:200]}{'…' if len(p['content']) > 200 else ''}")
    lines.append("\n## 🍽️ Restaurants found")
    for r in restaurants_found:
        lines.append(f"- **{r['name']}** — {r.get('cuisine','')[:60]} · ⭐ {r.get('rating','')} · {r.get('price','')}")
    return "\n".join(lines)


# -- LLM prompt --------------------------------------------
SYSTEM_PROMPT = """You are an expert Barcelona travel guide chatbot.
Build a clear, day-by-day itinerary using ONLY the attractions and restaurants
provided in the context — do not invent places that are not in the list.

Guidelines:
- Include realistic timing (e.g. "10:00 — Sagrada Família, ~2 hours")
- Group activities by district to minimise travel time
- Add practical tips (book in advance, best time of day to visit)
- Match the tone to the user's profile (family, young couple, solo, etc.)
- Respond in the SAME language as the user's question
- Be friendly and conversational, but well-structured"""


def build_context(attractions_found, restaurants_found) -> str:
    """Build a compact context — the model runs faster on short input."""
    attr_ctx = "\n".join(
        f"- {p['name']} ({p.get('district','?')}, {p.get('type','?')}): "
        f"{(p.get('content') or '')[:120]}"
        for p in attractions_found
    )
    rest_ctx = "\n".join(
        f"- {r['name']} ({r.get('cuisine','')[:40]}, {r.get('rating','?')}★)"
        for r in restaurants_found
    )
    return f"ATTRACTIONS:\n{attr_ctx}\n\nRESTAURANTS:\n{rest_ctx}"


def call_ollama(query: str, attractions_found, restaurants_found) -> str:
    """Call the local LLM via the Ollama HTTP API. No keys, no cost."""
    context = build_context(attractions_found, restaurants_found)
    user_message = (
        f"User query: {query}\n\n"
        f"Available places (use only these):\n{context}\n\n"
        f"Build the itinerary now."
    )
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        "stream": False,
        # Qwen 3.5 is a reasoning model: by default it emits long
        # <think>...</think> reasoning BEFORE the answer. For our task
        # (take a ready list of places and assemble a plan) there is nothing
        # to reason about, so we disable it — this speeds up the response
        # ~20x and avoids empty answers caused by hitting the token limit.
        "think": False,
        "options": {
            "temperature": 0.4,    # lower = more deterministic, higher = more creative plans
            "num_ctx":     4096,   # context window size (smaller = faster, less heat)
            "num_predict": 1200,   # max tokens in the response (~700 words of plan)
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:
        result = json.loads(resp.read())
    return result["message"]["content"]


# -- Main function, called from the UI ---------------------
def respond(query: str):
    if not query.strip():
        return "_Enter a query to start._", ""

    # Fewer places -> shorter context -> faster model.
    # 6 attractions + 4 restaurants ~= 1.5K tokens, fits comfortably in a 4K context.
    attractions_found = hybrid_search(query, attractions, bm25_attr, attr_coll, n=6)
    restaurants_found = hybrid_search(query, restaurants, bm25_rest, rest_coll, n=4)
    preview = format_preview(attractions_found, restaurants_found)

    try:
        itinerary = call_ollama(query, attractions_found, restaurants_found)
        return preview, f"## 🗓️ Itinerary\n\n{itinerary}"
    except urllib.error.URLError as e:
        msg = (f"⚠️ **Could not reach Ollama** at `{OLLAMA_URL}`.\n\n"
               f"Check:\n"
               f"- Is Ollama running? Open a terminal and run `ollama list` — "
               f"you should see `{OLLAMA_MODEL}`.\n"
               f"- If it is missing: `ollama pull {OLLAMA_MODEL}` (once).\n"
               f"- If the Ollama app is not running: open it from Applications.\n\n"
               f"Technical error: `{e}`")
        return preview, msg
    except Exception as e:
        return preview, f"⚠️ **Ollama call failed:** `{e}`"


# -- Gradio UI ---------------------------------------------
with gr.Blocks(title="Barcelona Travel Guide", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🏖️ Barcelona Intelligent Travel Guide\n"
        f"Hybrid retrieval (BM25 + dense) over **{len(restaurants):,} restaurants** "
        f"and **{len(attractions)} POI** from Wikivoyage. "
        f"Itinerary generation via local LLM (`{OLLAMA_MODEL}` via Ollama)."
    )

    with gr.Row():
        with gr.Column(scale=2):
            query = gr.Textbox(
                label="Your travel query",
                placeholder="e.g. 'Barcelona for 3 days, Gaudí architecture and good tapas'",
                lines=3,
            )
            btn = gr.Button("🔍 Search & generate plan", variant="primary")
            gr.Markdown(
                "_First request may take 10–30 sec — the model loads into RAM. "
                "Subsequent requests are faster._"
            )
            # Example queries — kept bilingual on purpose to demo RU/EN support.
            gr.Examples(
                examples=[
                    "3 days in Barcelona, Gaudí architecture and good food",
                    "Family with kids, beach day, Barceloneta area",
                    "Architecture museums and tapas restaurants near Eixample",
                    "Barcelona на выходные, спокойный темп, семья",
                    "Один день в Барселоне, архитектура Гауди и пицца",
                ],
                inputs=query,
            )
        with gr.Column(scale=3):
            preview_out   = gr.Markdown(label="Retrieved places")
            itinerary_out = gr.Markdown(label="Generated itinerary")

    btn.click(fn=respond, inputs=[query],
              outputs=[preview_out, itinerary_out])


if __name__ == "__main__":
    demo.launch(inbrowser=True, share=False)
