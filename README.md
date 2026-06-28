# Barcelona Intelligent Travel Guide

A bilingual (RU / EN) Retrieval-Augmented Generation chatbot that builds
personalised day-by-day itineraries for Barcelona from a curated corpus of
attractions and restaurants.

**Course project — Text Mining, Mendelu (Brno).**

The system implements the full RAG pipeline:

1. **Retrieval (hybrid):** BM25 (sparse) + multilingual sentence embeddings
   (dense), fused via Reciprocal Rank Fusion. Indexed in ChromaDB.
2. **Generation:** local LLM (`qwen3.5:9b`) served by Ollama. No API keys, no
   per-query cost.
3. **Browser UI:** Gradio app on `http://127.0.0.1:7860`.

---

## 1. Prerequisites

| Tool      | Version       | Why                                  |
| --------- | ------------- | ------------------------------------ |
| Python    | 3.9 or newer  | Runs the pipeline scripts            |
| Ollama    | 0.x (recent)  | Hosts the local LLM (Qwen 3.5)       |
| RAM       | 12 GB+        | The 9B model occupies ~10 GB in RAM  |
| Disk      | ~8 GB free    | Model weights + indexed embeddings   |

The project was developed and tested on macOS (Apple Silicon).

---

## 2. Setup

### 2.1 Install Python dependencies

From this folder:

```bash
pip install -r requirements.txt
```

This installs the retrieval stack (ChromaDB, sentence-transformers, rank_bm25),
the UI (Gradio), the Wikivoyage parser (mwparserfromhell), and the legacy
analytics packages (pandas, streamlit, plotly) used by the original prototype
scripts.

### 2.2 Install Ollama and pull the LLM

Ollama is a separate binary, not a Python package.

1. Download from <https://ollama.com> and install (or `brew install ollama`).
2. Start the Ollama service (the desktop app or `ollama serve`).
3. Pull the model once (~6.6 GB):
   ```bash
   ollama pull qwen3.5:9b
   ```
4. Verify:
   ```bash
   ollama list
   # Should show:  qwen3.5:9b   6.6 GB
   ```

To use a different model (e.g. a smaller one if memory is tight), change the
`OLLAMA_MODEL` constant near the top of `3_chatbot.py`.

---

## 3. Running the pipeline

The scripts are numbered in the order they should be run for a clean rebuild.

### 3.1 Data cleaning

The repository already contains the cleaned data files
(`barcelona-guide/data/barcelona_restaurants_final.csv`,
`barcelona-guide/data/barcelona_pois.json`,
`barcelona-guide/data/barcelona_wikivoyage_final.json`).
To regenerate them from the raw Wikivoyage XML dump and TripAdvisor CSV you
would run, in order:

```bash
python3 parse_pois.py          # Wikivoyage XML  -> structured POI
python3 clean_wikivoyage.py    # Wikivoyage prose -> cleaned chunks
python3 clean_restaurants.py   # TripAdvisor CSV  -> cleaned restaurants
```

Raw inputs are not included in the repository to keep its size manageable.

### 3.2 Build the retrieval index

```bash
python3 2_build_index.py
```

This loads the cleaned data into ChromaDB and computes sentence embeddings
(downloads the embedding model ~120 MB on first run). Takes 1–2 minutes.
The resulting index is stored in `chroma_db/`.

### 3.3 Compare retrieval methods (sanity check)

```bash
python3 4_compare_retrievers.py
```

Runs five demonstration queries (English + Russian) through BM25, dense, and
hybrid retrieval and prints side-by-side rankings. Useful for verifying the
index is healthy.

### 3.4 Launch the chatbot

```bash
python3 3_chatbot.py
```

After ~15 s of model loading, open <http://127.0.0.1:7860> in a browser. Type a
query (RU or EN) and click **Search & generate plan**. The first LLM call is
slow (~30 s) while the model loads into RAM; subsequent calls are 5–15 s.
Stop the server with `Ctrl+C` in the terminal.

### 3.5 Run the evaluation

```bash
python3 5_evaluate.py
```

Runs all 21 labelled queries from `eval/queries.json` through BM25 / dense /
hybrid and prints precision\@5, recall\@5, and MRR. Includes an ablation in
which hotels are excluded from attraction results. Results are also written to
`eval/results.md` for inclusion in the report.

---

## 4. Repository structure

```
Barcelona/
├── README.md
├── requirements.txt
│
├── parse_pois.py             # Wikivoyage XML -> POI (mwparserfromhell)
├── clean_restaurants.py      # TripAdvisor CSV -> cleaned restaurants
├── clean_wikivoyage.py       # Wikivoyage prose -> cleaned chunks
│
├── 2_build_index.py          # Build ChromaDB index over cleaned data
├── 3_chatbot.py              # Gradio chatbot (hybrid retrieval + Ollama LLM)
├── 4_compare_retrievers.py   # Qualitative comparison of BM25 / dense / hybrid
├── 5_evaluate.py             # Quantitative evaluation (P@5, R@5, MRR)
│
├── 1_prepare_data.py         # [LEGACY] original data prep (superseded)
├── parse_wikivoyage.py       # [LEGACY] regex-based parser (kept for reference)
├── dashboard.py              # [LEGACY] Streamlit dashboard (needs updating)
│
├── barcelona-guide/
│   └── data/
│       ├── barcelona_restaurants_final.csv   # 5,784 restaurants
│       ├── barcelona_pois.csv / .json        # 491 POI with metadata
│       └── barcelona_wikivoyage_final.json   # 120 prose chunks
│
├── chroma_db/                # Persistent vector store (created by 2_build_index.py)
│
├── eval/
│   ├── queries.json          # 21 labelled evaluation queries
│   ├── available_places.md   # Reference list of all 491 POI
│   ├── find_places.py        # Helper to look up exact DB names
│   ├── validate_queries.py   # Validates queries.json against the DB
│   ├── results.md            # Latest evaluation results (markdown table)
│   └── README.md             # Annotation guidelines for the eval-set
│
└── report/
    ├── section_3_data.tex            # Section 3 — Data
    └── section_5_evaluation.tex      # Section 5 — Evaluation
```

---

## 5. Data sources

| Source | Used for | License / attribution |
|---|---|---|
| TripAdvisor Restaurants 31 Euro-Cities (Kaggle) | Restaurant catalogue | Kaggle dataset terms |
| English Wikivoyage XML dump (Wikimedia Foundation) | POI + district prose | CC BY-SA 3.0 |

The TripAdvisor Reviews v2.0.0 dataset (Zenodo) was considered but discarded
during EDA — see Section 3 of the report for the full justification.

---

## 6. Troubleshooting

**`ModuleNotFoundError`** — make sure you ran `pip install -r requirements.txt`
in the same Python environment from which you launch the scripts.

**`ERROR: './chroma_db' not found`** when launching the chatbot — run
`python3 2_build_index.py` first.

**`Could not reach Ollama at http://localhost:11434/api/chat`** — start the
Ollama app (or `ollama serve`) and confirm `ollama list` shows `qwen3.5:9b`.

**Empty itinerary output** — make sure the chatbot is using the version of
`3_chatbot.py` with `"think": false` in the Ollama request payload (Qwen 3.5
is a reasoning model whose `<think>...</think>` traces otherwise consume the
generation budget before the answer is written).

**First request is very slow** — the LLM loads into RAM on the first call
(~30 s). Subsequent requests are 5–15 s.

