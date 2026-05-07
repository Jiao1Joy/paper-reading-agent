import re
import fitz  # PyMuPDF
import arxiv
from duckduckgo_search import DDGS


# ── PDF Parser ──────────────────────────────────────

def parse_pdf(file_path):
    """Extract text, metadata, and section structure from a PDF."""
    doc = fitz.open(file_path)
    metadata = doc.metadata

    title = metadata.get("title", "Unknown")
    authors = metadata.get("author", "Unknown")

    full_text_parts = []
    for page in doc:
        full_text_parts.append(page.get_text())
    full_text = "\n".join(full_text_parts)
    doc.close()

    abstract = _extract_abstract(full_text)
    sections = _extract_sections(full_text)

    return {
        "title": title or "Unknown",
        "authors": authors or "Unknown",
        "abstract": abstract or full_text[:500],
        "sections": sections,
        "full_text": full_text.strip(),
    }


def _extract_abstract(text):
    """Try to locate the abstract paragraph."""
    # Match "Abstract" followed by text until next major heading
    pattern = re.compile(
        r'(?i)abstract\s*\n+(.*?)(?=\n\s*(?:\d+\.?\s*)?(?:introduction|related\s*work|background)\b)',
        re.DOTALL,
    )
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    # Fallback: first 500 non-empty chars after the title area
    return ""


def _extract_sections(text):
    """Heuristically extract section headings and their first paragraph."""
    sections = {}
    # Match lines that look like section headings
    heading_pattern = re.compile(
        r'^\s*(?:\d+[\.\)]\s*)?([A-Z][A-Za-z\s\-]{3,60})\s*$', re.MULTILINE
    )
    matches = list(heading_pattern.finditer(text))

    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else min(len(text), start + 1000)
        body = text[start:end].strip()[:300]
        if heading.lower() not in ("abstract", "references", "acknowledgments"):
            sections[heading] = body

    return sections


# ── ArXiv Fetcher ───────────────────────────────────

def fetch_arxiv(arxiv_id_or_url):
    """Fetch paper metadata from arXiv by ID or URL."""
    arxiv_id = arxiv_id_or_url.strip()

    # Extract ID from URL if needed
    url_match = re.search(r'arxiv\.org/(?:abs|pdf)/([\d.]+(?:v\d+)?)', arxiv_id)
    if url_match:
        arxiv_id = url_match.group(1)

    try:
        search = arxiv.Search(id_list=[arxiv_id])
        paper = next(search.results(), None)
    except Exception:
        return None

    if not paper:
        return None

    return {
        "title": paper.title,
        "authors": ", ".join(str(a) for a in paper.authors),
        "abstract": paper.summary.strip(),
        "arxiv_id": arxiv_id,
        "sections": {"Abstract": paper.summary.strip()},
        "full_text": (
            f"Title: {paper.title}\n"
            f"Authors: {', '.join(str(a) for a in paper.authors)}\n"
            f"Abstract: {paper.summary.strip()}"
        ),
    }


# ── Web Search ──────────────────────────────────────

def web_search(query, max_results=3):
    """Search the web via DuckDuckGo (free, no API key needed)."""
    try:
        with DDGS() as ddgs:
            results = []
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "body": r.get("body", "")[:300],
                    "href": r.get("href", ""),
                })
            return results
    except Exception:
        return [{"title": "Search error", "body": "Web search unavailable", "href": ""}]
