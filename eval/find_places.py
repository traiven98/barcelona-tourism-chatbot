"""
find_places.py — find the exact names of places in the DB for eval-set labeling.

Searches a keyword in both POI (491) and restaurants (5784) and shows the
EXACT name to copy into queries.json.

Usage (from the Barcelona folder):
    python3 eval/find_places.py museum
    python3 eval/find_places.py vintage
    python3 eval/find_places.py pizza
    python3 eval/find_places.py "tapas bar"

The search is fuzzy: case-insensitive and diacritic-insensitive.
"""

import csv
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent.parent
POIS  = ROOT / "barcelona-guide/data/barcelona_pois.json"
RESTS = ROOT / "barcelona-guide/data/barcelona_restaurants_final.csv"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower()


def main():
    if len(sys.argv) < 2:
        print('Usage:   python3 eval/find_places.py KEYWORD')
        print('Example: python3 eval/find_places.py museum')
        sys.exit(1)

    kw = norm(" ".join(sys.argv[1:]))

    # -- POI -----------------------------------------------
    pois = json.load(open(POIS, encoding="utf-8"))
    poi_hits = []
    for p in pois:
        blob = norm(p["name"] + " " + p.get("content", ""))
        if kw in blob:
            # mark where it matched — in the name or in the description
            where = "name" if kw in norm(p["name"]) else "desc"
            poi_hits.append((p, where))

    print(f"\n=== POI: {len(poi_hits)} found (match '{' '.join(sys.argv[1:])}') ===")
    for p, where in poi_hits[:40]:
        d = p["district"].replace("Barcelona/", "")
        tag = "" if where == "name" else "  <- matched in description, not in name"
        print(f'  "{p["name"]}"   [{p["type"]}/{d}]{tag}')
    if len(poi_hits) > 40:
        print(f"  ... {len(poi_hits) - 40} more")

    # -- Restaurants ---------------------------------------
    rest_hits = []
    with open(RESTS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if kw in norm(r["Name"]) or kw in norm(r["Cuisine Style"]):
                rest_hits.append(r)
    # sort by rating
    rest_hits.sort(key=lambda r: -float(r["Rating"]))

    print(f"\n=== RESTAURANTS: {len(rest_hits)} found (showing top-25 by rating) ===")
    for r in rest_hits[:25]:
        print(f'  "{r["Name"]}"   ⭐{r["Rating"]} · {r["Cuisine Style"][:45]} · {r["Price Range"]}')
    if len(rest_hits) > 25:
        print(f"  ... {len(rest_hits) - 25} more")
    print()


if __name__ == "__main__":
    main()
