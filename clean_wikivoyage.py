"""
clean_wikivoyage.py

Cleans barcelona_wikivoyage.json and writes the result to _final.json.

Steps:
1. Drop chunks whose "section" is URL garbage
   (old-parser bug: the substring 'see' inside 'csee' in a URL was matched
   as the 'See' section). Keep only proper sections: See, Do, Eat, Drink,
   Sleep, Buy, etc.

2. Remove leftover MediaWiki markup:
      ''italic''   -> italic
      '''bold'''   -> bold
      {{templates}} -> removed (recursively, to handle nested ones)
      |thumb|      -> removed

3. Drop chunks shorter than 50 characters after cleaning
   (nothing useful left to index).

Run from the Barcelona folder:
    python3 clean_wikivoyage.py

The source file is left untouched.
"""

import json
import re
from collections import Counter

INPUT  = "barcelona-guide/data/barcelona_wikivoyage.json"
OUTPUT = "barcelona-guide/data/barcelona_wikivoyage_final.json"

# Exact whitelist of allowed sections
# (the old code used substring matching, which caught 'see' inside 'csee')
ALLOWED_SECTIONS = {
    "See", "Do", "Eat", "Drink", "Sleep", "Buy",
    "Understand", "Get around", "Go next",
    "Areas to eat", "Eat and drink",
}


def clean_markup(text: str) -> str:
    """Clean up what the previous parser left behind."""
    # '''bold''' and ''italic''  -> text without apostrophes
    text = re.sub(r"'{2,}", "", text)

    # Nested {{templates}} — loop until nothing more is removed
    while "{{" in text:
        new = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if new == text:
            break
        text = new

    # MediaWiki image descriptors:
    # 'thumbnail|right|It rarely snows...' -> 'It rarely snows...'
    # First strip a leading run of these keywords and '|' separators.
    image_keys = r"(?:thumbnail|thumb|right|left|center|none|frame|frameless|\d+px|upright)"
    text = re.sub(rf"^\s*(?:{image_keys}\s*\|?\s*)+", "", text)
    text = re.sub(rf"\|\s*{image_keys}\s*\|?", "", text)
    # A lone 'thumbnail' glued to the next word ('thumbnailIt rarely...').
    # No trailing \b — this is technical garbage that never appears in real text.
    text = re.sub(r"thumbnail", "", text, flags=re.IGNORECASE)

    # Empty parentheses and extra whitespace
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


# -- Read --------------------------------------------------
with open(INPUT, encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Before cleaning: {len(chunks)} chunks")

before_sections = Counter(c["metadata"]["section"] for c in chunks)
junk_sections = [s for s in before_sections if s not in ALLOWED_SECTIONS]
print(f"Junk sections (dropped entirely): {len(junk_sections)}")
for s in junk_sections[:3]:
    print(f"  x {s[:80]}...")

# -- Filter + clean ----------------------------------------
result = []
for c in chunks:
    section = c["metadata"]["section"].strip()
    if section not in ALLOWED_SECTIONS:
        continue
    c["text"] = clean_markup(c["text"])
    if len(c["text"]) < 50:
        continue
    result.append(c)

print(f"\nAfter cleaning: {len(result)} chunks")

# -- Statistics --------------------------------------------
after_sections = Counter(c["metadata"]["section"] for c in result)
print(f"\nBy section (after cleaning):")
for s, n in after_sections.most_common():
    print(f"  {n:>3}  {s}")

# Check that no markup remains
issues = Counter()
for c in result:
    if "''" in c["text"]: issues["''italic''"] += 1
    if "{{" in c["text"]: issues["{{templates}}"] += 1
    if "|thumb" in c["text"]: issues["|thumb"] += 1
print(f"\nRemaining markup issues: {dict(issues) if issues else 'none'}")

# -- Write -------------------------------------------------
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"\nDone -> {OUTPUT}")

# Example
print(f"\n--- EXAMPLE OF A CLEANED CHUNK ---")
print(json.dumps(result[0], ensure_ascii=False, indent=2)[:600])
