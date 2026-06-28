import xml.etree.ElementTree as ET
import json
import re

def parse_wikivoyage_barcelona(xml_file: str):
    """
    Parse the Wikivoyage XML dump and extract Barcelona-related articles.
    """

    barcelona_articles = []
    current_title = ""

    print("Parsing XML... (may take 1-2 minutes)")

    for event, elem in ET.iterparse(xml_file, events=["start", "end"]):

        # Strip the namespace from the tag
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

        if event == "end" and tag == "page":
            title_elem = elem.find(".//{*}title")
            text_elem = elem.find(".//{*}text")

            if title_elem is None or text_elem is None:
                elem.clear()
                continue

            title = title_elem.text or ""
            text = text_elem.text or ""

            # Take articles about Barcelona
            if "Barcelona" in title or "barcelona" in title.lower():
                article = {
                    "title": title,
                    "text": text,
                    "sections": extract_sections(text)
                }
                barcelona_articles.append(article)
                print(f"  Found: {title}")

            elem.clear()  # free memory

    return barcelona_articles


def extract_sections(wikitext: str) -> dict:
    """
    Extract sections from the wiki markup:
    See, Do, Eat, Drink, Sleep, Get around
    """
    sections = {}

    # Pattern for ==Section== headers
    section_pattern = re.compile(r'==+\s*(.+?)\s*==+')

    parts = section_pattern.split(wikitext)

    # parts = [text before first header, header1, text1, header2, text2, ...]
    for i in range(1, len(parts) - 1, 2):
        section_name = parts[i].strip()
        section_text = parts[i + 1].strip() if i + 1 < len(parts) else ""

        # Strip wiki markup
        section_text = clean_wikitext(section_text)

        if section_text:
            sections[section_name] = section_text

    return sections


def clean_wikitext(text: str) -> str:
    """Remove wiki markup, keep plain text"""

    # Remove [[links|text]] -> text
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)

    # Remove {{templates}}
    text = re.sub(r'\{\{[^}]*\}\}', '', text)

    # Remove [external links]
    text = re.sub(r'\[https?://\S+(?:\s+[^\]]+)?\]', '', text)

    # Remove <ref>...</ref> tags
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text)

    # Remove extra spaces and line breaks
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    return text.strip()


def create_chunks_for_chromadb(articles: list) -> list:
    """
    Split articles into chunks for loading into ChromaDB
    """
    chunks = []

    USEFUL_SECTIONS = ["See", "Do", "Eat", "Drink", "Sleep",
                       "Get around", "Buy", "Understand", "Go next"]

    for article in articles:
        title = article["title"]
        sections = article["sections"]

        for section_name, section_text in sections.items():
            # Keep only useful sections
            if any(s.lower() in section_name.lower() for s in USEFUL_SECTIONS):

                # Split long sections into ~500-char chunks
                if len(section_text) > 500:
                    sub_chunks = split_into_chunks(section_text, chunk_size=500)
                    for i, chunk in enumerate(sub_chunks):
                        chunks.append({
                            "id": f"wiki_{title}_{section_name}_{i}".replace(" ", "_"),
                            "text": f"{title} - {section_name}: {chunk}",
                            "metadata": {
                                "source": "wikivoyage",
                                "title": title,
                                "section": section_name,
                                "city": "Barcelona"
                            }
                        })
                else:
                    chunks.append({
                        "id": f"wiki_{title}_{section_name}".replace(" ", "_"),
                        "text": f"{title} - {section_name}: {section_text}",
                        "metadata": {
                            "source": "wikivoyage",
                            "title": title,
                            "section": section_name,
                            "city": "Barcelona"
                        }
                    })

    return chunks


def split_into_chunks(text: str, chunk_size: int = 500) -> list:
    """Split text into chunks without breaking sentences"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) <= chunk_size:
            current += " " + sentence
        else:
            if current:
                chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    return chunks


# -- RUN --------------------------------------------------
if __name__ == "__main__":

    # 1. Parse the XML
    articles = parse_wikivoyage_barcelona("barcelona-guide/data/enwikivoyage-latest-pages-articles.xml")

    print(f"\nArticles found: {len(articles)}")
    for a in articles:
        print(f"  - {a['title']} | sections: {len(a['sections'])}")

    # 2. Create chunks
    chunks = create_chunks_for_chromadb(articles)
    print(f"\nChunks created for ChromaDB: {len(chunks)}")

    # 3. Save to JSON (for inspection)
    with open("barcelona-guide/data/barcelona_wikivoyage.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("\nSaved to data/barcelona_wikivoyage.json")
    print("\nExample of the first chunk:")
    if chunks:
        print(json.dumps(chunks[0], ensure_ascii=False, indent=2))
