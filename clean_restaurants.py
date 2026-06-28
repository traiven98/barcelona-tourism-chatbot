"""
clean_restaurants.py

Cleans barcelona_restaurants_clean.csv and writes the result to _final.csv.

Steps:
1. Remove duplicate restaurants (by name) — keep the first occurrence.
2. Remove 3 rows with Rating = -1 (sentinel/garbage value).
3. Replace empty "Cuisine Style" values with "Unknown".
4. Turn "['Italian', 'Spanish']" into "Italian, Spanish" (human-readable).
5. Map '$$$$' -> 'expensive', '$' -> 'budget', etc.
6. Rebuild the 'text' field (the one we search over) in natural language.

Run from the Barcelona folder:
    python3 clean_restaurants.py

The source file is left untouched.
"""

import csv
import ast

INPUT  = "barcelona-guide/data/barcelona_restaurants_clean.csv"
OUTPUT = "barcelona-guide/data/barcelona_restaurants_final.csv"

# Price symbols -> natural-language labels
PRICE_WORDS = {
    "$":         "budget",
    "$$ - $$$":  "mid-range",
    "$$$$":      "expensive",
    "":          "unknown price",
}


def parse_cuisines(raw: str) -> str:
    """'['Italian', 'Spanish']' -> 'Italian, Spanish'"""
    if not raw.strip():
        return "Unknown"
    try:
        items = ast.literal_eval(raw)
        return ", ".join(items) if items else "Unknown"
    except (ValueError, SyntaxError):
        return "Unknown"


def make_text(name: str, cuisines: str, rating: str, price: str, n_reviews: str) -> str:
    """Build a human-readable restaurant description used for retrieval."""
    parts = [f"Restaurant {name} in Barcelona."]
    if cuisines != "Unknown":
        parts.append(f"Cuisines: {cuisines}.")
    parts.append(f"Rating {rating}/5.")
    parts.append(f"Price: {PRICE_WORDS.get(price, price)}.")
    if n_reviews and n_reviews not in ("", "nan"):
        try:
            parts.append(f"Based on {int(float(n_reviews))} reviews.")
        except ValueError:
            pass
    return " ".join(parts)


# -- Read --------------------------------------------------
with open(INPUT, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Keep the first two "text" values BEFORE any modification (for the final print)
before_text_examples = [rows[0]["text"], rows[1]["text"]]

print(f"Before cleaning: {len(rows)} rows")

# 1. Deduplicate by name
seen, unique = set(), []
for r in rows:
    if r["Name"] not in seen:
        seen.add(r["Name"])
        unique.append(r)
print(f"After dedup:            {len(unique):>5}  (removed {len(rows) - len(unique)})")

# 2. Remove garbage rating (-1)
clean = [r for r in unique if r["Rating"] not in ("-1.0", "-1")]
print(f"After Rating>0 filter:  {len(clean):>5}")

# 3+4+5. Rebuild fields
for r in clean:
    r["Cuisine Style"] = parse_cuisines(r["Cuisine Style"])
    r["text"] = make_text(
        r["Name"], r["Cuisine Style"], r["Rating"],
        r["Price Range"], r["Number of Reviews"]
    )
    # Drop the Ranking column — it duplicates Rating and is not needed
    r.pop("Ranking", None)

# 6. Drop restaurants with unknown cuisine (useless for the chatbot)
before = len(clean)
clean = [r for r in clean if r["Cuisine Style"] != "Unknown"]
print(f"After cuisine filter:   {len(clean):>5}  (removed {before - len(clean)} with Cuisine=Unknown)")

# -- Write -------------------------------------------------
with open(OUTPUT, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=clean[0].keys())
    w.writeheader()
    w.writerows(clean)

print(f"\nDone -> {OUTPUT}")
print(f"\n--- EXAMPLE 'text' BEFORE and AFTER ---")
print(f"BEFORE: {before_text_examples[0]}")
print(f"AFTER:  {clean[0]['text']}")
print(f"\nBEFORE: {before_text_examples[1]}")
print(f"AFTER:  {clean[1]['text']}")
