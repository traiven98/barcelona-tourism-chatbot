"""
validate_queries.py

Validates eval/queries.json:
  - Every gold name actually exists in our DB
    (restaurants or POI, depending on the field)
  - No duplicate ids
  - Required fields are filled
  - Reports statistics: number of queries, by language, by category

The lookup is fuzzy: lowercase + diacritic removal + apostrophe normalization.
This means "Sagrada Familia" in queries.json will match "Sagrada Família"
in the DB — but for the final version it is cleaner to write names as in the DB.

Run from the Barcelona folder:
    python3 eval/validate_queries.py
"""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path


HERE = Path(__file__).parent
ROOT = HERE.parent
QUERIES = HERE / "queries.json"
POIS    = ROOT / "barcelona-guide/data/barcelona_pois.json"
RESTS   = ROOT / "barcelona-guide/data/barcelona_restaurants_final.csv"


def normalize(name: str) -> str:
    """Normalize for lookup: lowercase, no diacritics, unified quotes/apostrophes."""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    # Curly apostrophes/quotes -> straight ones
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_database():
    poi_names = set()
    poi_lookup = {}
    with open(POIS, encoding="utf-8") as f:
        for p in json.load(f):
            poi_names.add(p["name"])
            poi_lookup[normalize(p["name"])] = p["name"]

    rest_names = set()
    rest_lookup = {}
    with open(RESTS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rest_names.add(r["Name"])
            rest_lookup[normalize(r["Name"])] = r["Name"]

    return poi_lookup, rest_lookup


def main():
    if not QUERIES.exists():
        print(f"ERROR: {QUERIES} not found")
        sys.exit(1)

    with open(QUERIES, encoding="utf-8") as f:
        queries = json.load(f)

    poi_lookup, rest_lookup = load_database()
    print(f"Database: {len(poi_lookup)} POI + {len(rest_lookup)} restaurants")
    print(f"Eval-set: {len(queries)} queries\n")

    seen_ids = set()
    errors_total = 0

    for q in queries:
        qid    = q.get("id", "?")
        query  = q.get("query", "")
        gold_a = q.get("gold_attractions", [])
        gold_r = q.get("gold_restaurants", [])
        lang   = q.get("language", "")

        problems = []
        if qid in seen_ids:
            problems.append(f"duplicate id '{qid}'")
        seen_ids.add(qid)

        if not query.strip():
            problems.append("empty 'query'")
        if not lang:
            problems.append("missing 'language'")
        if not gold_a and not gold_r:
            problems.append("no gold places at all")
        if len(gold_a) + len(gold_r) < 3:
            problems.append(f"too few gold places ({len(gold_a) + len(gold_r)} < 3)")
        if len(gold_a) + len(gold_r) > 7:
            problems.append(f"too many gold places ({len(gold_a) + len(gold_r)} > 7)")

        # Name checks
        for name in gold_a:
            norm = normalize(name)
            if norm not in poi_lookup:
                # Maybe it is in the restaurants?
                if norm in rest_lookup:
                    problems.append(f"'{name}' is a RESTAURANT, move it to gold_restaurants")
                else:
                    problems.append(f"POI '{name}' NOT FOUND in DB")
            elif poi_lookup[norm] != name:
                problems.append(f"'{name}' -> DB spells it '{poi_lookup[norm]}' (fix for accuracy)")

        for name in gold_r:
            norm = normalize(name)
            if norm not in rest_lookup:
                if norm in poi_lookup:
                    problems.append(f"'{name}' is a POI, move it to gold_attractions")
                else:
                    problems.append(f"RESTAURANT '{name}' NOT FOUND in DB")
            elif rest_lookup[norm] != name:
                problems.append(f"'{name}' -> DB spells it '{rest_lookup[norm]}' (fix)")

        # Print result
        status = "OK " if not problems else "ERR"
        n_gold = len(gold_a) + len(gold_r)
        print(f"  [{status}] [{qid}] {query[:55]:<55}  ({lang}, {n_gold} gold)")
        for prob in problems:
            print(f"        !  {prob}")
        errors_total += len(problems)

    # Statistics
    print("\n-- Statistics --")
    langs = Counter(q.get("language", "?") for q in queries)
    print(f"By language: {dict(langs)}")

    cats = Counter()
    for q in queries:
        for c in (q.get("category", "") or "").split(","):
            c = c.strip()
            if c:
                cats[c] += 1
    print(f"By category: {dict(cats)}")

    n_gold = [len(q.get("gold_attractions", [])) + len(q.get("gold_restaurants", []))
              for q in queries]
    if n_gold:
        print(f"Gold places per query: min={min(n_gold)}, mean={sum(n_gold)/len(n_gold):.1f}, max={max(n_gold)}")

    print()
    if errors_total == 0:
        print(f"All {len(queries)} queries are valid.")
        if len(queries) >= 20:
            print("Target size (>=20) reached — ready to run evaluation.")
        else:
            print(f"Add {20 - len(queries)} more queries to reach the target of 20.")
    else:
        print(f"Problems found: {errors_total}. Fix them and run again.")


if __name__ == "__main__":
    main()
