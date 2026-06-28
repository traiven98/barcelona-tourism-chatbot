"""
parse_pois.py

Extracts points of interest (POI) from the Wikivoyage XML dump.
Unlike parse_wikivoyage.py, this uses mwparserfromhell — a proper
MediaWiki parser that handles multi-line templates correctly.

Extracted templates:
    {{see}}      — attraction
    {{do}}       — activity (tours, walks, concerts)
    {{eat}}      — restaurant / cafe
    {{drink}}    — bar / pub
    {{buy}}      — shop
    {{sleep}}    — hotel
    {{listing}}  — generic template, real type inside the `type` field

For each one we extract: name, type, district, address, content, phone,
hours, price, url, lat, long.

Run from the Barcelona folder:
    python3 parse_pois.py

Outputs:
    barcelona_pois.csv  — flat table
    barcelona_pois.json — same data as JSON
"""

import xml.etree.ElementTree as ET
import mwparserfromhell as mw
import csv
import json
import re
from collections import Counter

XML_PATH = "barcelona-guide/data/enwikivoyage-latest-pages-articles.xml"
OUT_CSV  = "barcelona-guide/data/barcelona_pois.csv"
OUT_JSON = "barcelona-guide/data/barcelona_pois.json"

POI_TEMPLATES = {"see", "do", "eat", "drink", "buy", "sleep", "listing"}
FIELDS = ["name", "address", "phone", "hours", "price", "url",
          "lat", "long", "content"]


def clean(text: str) -> str:
    """Final cosmetics: strip [[links]], ''italic'', etc."""
    if not text:
        return ""
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def field(tpl, name: str) -> str:
    """Safely read the value of a named template field."""
    if tpl.has(name):
        return clean(str(tpl.get(name).value))
    return ""


def parse_article(title: str, wikitext: str) -> list:
    """Extract all POI templates from a single article."""
    if not wikitext:
        return []
    code = mw.parse(wikitext)
    out = []
    for tpl in code.filter_templates():
        tpl_name = str(tpl.name).strip().lower()
        if tpl_name not in POI_TEMPLATES:
            continue

        # {{listing|type=see|...}} -> the real type is inside the field
        if tpl_name == "listing":
            t = field(tpl, "type").lower()
            if t in POI_TEMPLATES:
                tpl_name = t

        name = field(tpl, "name")
        if not name:
            continue  # no name -> not a POI

        poi = {"type": tpl_name, "district": title, "name": name}
        for f in FIELDS:
            if f == "name":
                continue
            poi[f] = field(tpl, f)
        out.append(poi)
    return out


def main():
    print(f"Parsing {XML_PATH} ...\n")
    total, bcn = 0, 0
    all_pois = []

    for _, elem in ET.iterparse(XML_PATH, events=["end"]):
        tag = elem.tag.split("}")[-1]
        if tag != "page":
            continue
        total += 1
        title_el = elem.find(".//{*}title")
        text_el  = elem.find(".//{*}text")
        title    = title_el.text if title_el is not None else ""
        wikitext = text_el.text  if text_el is not None and text_el.text else ""

        if "barcelona" not in title.lower():
            elem.clear()
            continue

        bcn += 1
        pois = parse_article(title, wikitext)
        all_pois.extend(pois)
        print(f"  {title}: {len(pois)} POI")
        elem.clear()

    print(f"\nArticles scanned in total: {total}")
    print(f"Barcelona articles:        {bcn}")
    print(f"POI extracted:             {len(all_pois)}")

    # -- CSV
    fieldnames = ["type", "district", "name"] + [f for f in FIELDS if f != "name"]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_pois)
    print(f"\nSaved -> {OUT_CSV}")

    # -- JSON
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_pois, f, ensure_ascii=False, indent=2)
    print(f"Saved -> {OUT_JSON}")

    # Statistics
    print("\n-- STATISTICS --")
    print("By type:")
    for t, n in Counter(p["type"] for p in all_pois).most_common():
        print(f"  {n:>3}  {t}")
    print("\nBy article/district:")
    for d, n in Counter(p["district"] for p in all_pois).most_common():
        print(f"  {n:>3}  {d}")

    # How many POI have each field (a data-quality indicator)
    print("\nField coverage:")
    for f in FIELDS:
        filled = sum(1 for p in all_pois if p.get(f))
        pct = 100 * filled / len(all_pois) if all_pois else 0
        print(f"  {f:>8}: {filled:>4} / {len(all_pois)}  ({pct:.1f}%)")


if __name__ == "__main__":
    main()
