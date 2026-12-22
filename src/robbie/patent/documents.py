"""Read user-selected invention documents, keeping page and paragraph provenance."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from robbie.utils.progress import tracked
FORMATS = {".md", ".txt", ".pdf", ".docx", ".pptx"}
IGNORE = {
    "venv",
    "node_modules",
    "target",
    "__pycache__",
    "dist",
    "build",
    "checkpoints",
    "data",
    "logs",
}
SENSITIVE = re.compile(r"secret|credential|password|private.?key|api.?key|token|^key\b", re.I)


def _xml(archive, name):
    if archive.getinfo(name).file_size > 32_000_000:
        raise ValueError("Office XML too large")
    return ET.fromstring(archive.read(name))


def passages(path):
    suffix = path.suffix.lower()
    if path.stat().st_size > 64_000_000:
        raise ValueError("File exceeds 64 MB")
    if suffix == ".pdf":
        from pypdf import PdfReader

        with path.open("rb") as stream:
            for n, page in enumerate(PdfReader(stream).pages, 1):
                text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", page.extract_text() or "")
                yield f"page {n}", re.sub(r"(?<![.!?])\n(?=[a-z])", " ", text).strip()
    elif suffix in {".docx", ".pptx"}:
        with ZipFile(path) as archive:
            if suffix == ".docx":
                root = _xml(archive, "word/document.xml")
                for i, para in enumerate(root.iterfind(".//{*}p"), 1):
                    text = "".join(t.text or "" for t in para.iterfind(".//{*}t"))
                    if text.strip():
                        yield f"paragraph {i}", text
            else:
                for name in sorted(archive.namelist()):
                    match = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", name)
                    if match:
                        root = _xml(archive, name)
                        yield (
                            f"slide {match[1]}",
                            "\n".join(
                                "".join(t.text or "" for t in para.iterfind(".//{*}t"))
                                for para in root.iterfind(".//{*}p")
                            ),
                        )
    elif suffix in {".txt", ".md"}:
        for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if line.strip():
                yield f"line {n}", line
    else:
        text = path.read_text(encoding="utf-8-sig")
        for match in re.finditer(r'"""(.*?)"""|///\s*([^\n]+)', text, re.S):
            yield f"line {text.count(chr(10), 0, match.start()) + 1}", match[1] or match[2]


def read_documents(selection, max_files):
    files = {}
    warnings = []
    for raw in str(selection).split("|"):
        if not raw.strip():
            continue
        root = Path(raw.strip().strip('"')).expanduser().resolve(strict=True)
        folder = root.is_dir()
        for path in sorted(root.rglob("*")) if folder else [root]:
            parts = path.relative_to(root).parts if folder else (path.name,)
            if any(s.startswith(".") or s.lower() in IGNORE or SENSITIVE.search(s) for s in parts):
                if not folder:
                    raise ValueError("Sensitive or hidden document excluded")
                continue
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            if path.suffix.lower() not in FORMATS:
                if not folder:
                    raise ValueError(f"Unsupported document: {path.name}")
                if path.suffix.lower() not in {
                    ".py",
                    ".js",
                    ".ts",
                    ".rs",
                    ".cpp",
                    ".ino",
                    ".java",
                    ".go",
                    ".c",
                    ".h",
                }:
                    continue
            files[path] = str(path.relative_to(root)) if folder else path.name
    if any(p.suffix.lower() in FORMATS for p in files):
        files = {p: n for p, n in files.items() if p.suffix.lower() in FORMATS}
    if len(files) > max_files:
        raise ValueError(f"Select at most {max_files} documents using | between paths.")
    blocks = []
    for path, label in tracked(list(files.items()), lambda pair: f'Reading {pair[0].name}'):
        if list(files.values()).count(label) > 1:
            label = str(path)
        try:
            rows = list(passages(path))
        except Exception as exc:
            raise ValueError(f"Cannot read {label}: {exc}") from exc
        if not any(text.strip() for _, text in rows):
            if path.suffix.lower() in FORMATS:
                raise ValueError(f"No readable text in {label}. Scanned documents need OCR.")
            continue
        for location, text in rows:
            if text.strip():
                blocks.append((f"{label}, {location}", text))
            else:
                warnings.append(f"{label}, {location}: no extractable text")
    if not blocks:
        raise ValueError("No readable invention documents found.")
    return blocks, warnings
