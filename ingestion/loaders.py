"""
File loaders for different document types.
Supports: .txt, .md, .pdf, .docx, .csv, .json, .py, .js, .ts, .html
"""

import json
import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_file(file_path: str) -> str:
    """Load a file and return its text content."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    loaders = {
        ".txt": _load_text,
        ".md": _load_text,
        ".py": _load_text,
        ".js": _load_text,
        ".ts": _load_text,
        ".html": _load_html,
        ".json": _load_json,
        ".csv": _load_csv,
        ".pdf": _load_pdf,
        ".docx": _load_docx,
    }

    loader = loaders.get(suffix, _load_text)
    try:
        return loader(path)
    except Exception as e:
        logger.error(f"Failed to load {file_path}: {e}")
        return ""


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_html(path: Path) -> str:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        return soup.get_text(separator=" ")
    except ImportError:
        logger.warning("beautifulsoup4 not installed, loading HTML as raw text")
        return _load_text(path)


def _load_json(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    return json.dumps(data, indent=2)


def _load_csv(path: Path) -> str:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(", ".join(f"{k}: {v}" for k, v in row.items()))
    return "\n".join(rows)


def _load_pdf(path: Path) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raise ImportError("Install pypdf: pip install pypdf")


def _load_docx(path: Path) -> str:
    try:
        import docx
        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx")
