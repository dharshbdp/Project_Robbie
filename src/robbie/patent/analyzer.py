"""Decompose project descriptions or local workspaces into structured InventionProfiles."""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from robbie.utils.progress import progress
from robbie.patent.taxonomy import PATENT_SYNONYM_MAP, classify_domain_and_cpc, expand_patent_terms

STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "then",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "at",
    "by",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "shall",
    "should",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "they",
    "them",
    "their",
    "we",
    "our",
    "you",
    "your",
    "project",
    "system",
    "method",
    "device",
    "apparatus",
    "using",
    "used",
    "uses",
    "into",
    "via",
    "also",
    "such",
    "more",
    "which",
    "where",
    "when",
    "through",
    "between",
    "within",
    "based",
    "what",
    "does",
    "how",
    "each",
    "same",
    "other",
    "both",
    "during",
    "per",
}

# Report prose, markdown structural headers, and project revision noise excluded from search queries
QUERY_NOISE_WORDS = STOPWORDS | {
    "rev",
    "clearest",
    "engineering",
    "result",
    "results",
    "summary",
    "overview",
    "study",
    "component",
    "components",
    "mechanism",
    "mechanisms",
    "what",
    "does",
    "simulation",
    "simulated",
    "intended",
    "produces",
    "produce",
    "adds",
    "add",
    "changes",
    "change",
    "moves",
    "move",
    "combined",
    "minus",
    "plus",
    "step",
    "steps",
    "one",
    "two",
    "three",
    "four",
    "five",
    "first",
    "second",
    "third",
    "front-left",
    "rear-right",
    "high",
    "low",
    "new",
    "novel",
    "unique",
    "best",
    "section",
    "table",
    "json",
    "sandbox",
    "file",
    "reduction",
    "peak",
    "unwanted",
    "height",
    "radius",
    "opposite",
    "directions",
    "passes",
    "over",
    "follows",
    "senses",
    "control",
    "smoothly",
    "same",
    "other",
    "95th-percentile",
    "mm",
    "um",
    "nm",
    "cm",
    "kg",
    "hz",
    "khz",
    "mhz",
    "ghz",
    "ms",
    "sec",
}

KNOWN_TECH_ACRONYMS = {
    "AI",
    "ML",
    "LLM",
    "NLP",
    "GPU",
    "CPU",
    "TPU",
    "NPU",
    "VRAM",
    "CUDA",
    "FPGA",
    "ASIC",
    "MEMS",
    "IMU",
    "LIDAR",
    "RADAR",
    "SLAM",
    "PID",
    "MPC",
    "PWM",
    "CAN",
    "SPI",
    "I2C",
    "USB",
    "RF",
    "LED",
    "OLED",
    "CMOS",
    "MOSFET",
    "IGBT",
    "HVDC",
    "BMS",
    "EV",
    "UAV",
    "AGV",
    "ROS",
    "API",
    "SQL",
    "HTTP",
    "TCP",
    "TLS",
    "PCR",
    "CRISPR",
    "MRI",
    "ECG",
    "EEG",
    "CAD",
    "FEA",
}

_GENERIC_HEADING_RE = re.compile(
    r"^(?:components?(?:\s+and\s+\w+)*|mechanism|architecture|overview|summary|results?|"
    r"introduction|background|conclusion|method|methodology|evaluation|benchmarks?|details?|"
    r"simulation\s+results?)$",
    re.IGNORECASE,
)

_TABLE_HEADER_CELLS = {
    "component",
    "what it does",
    "feature",
    "description",
    "parameter",
    "value",
    "metric",
    "result",
    "item",
    "function",
    "purpose",
    "module",
    "role",
}


@dataclass
class AtomicFeature:
    """Single technical limitation or mechanism extracted from an invention."""

    feature_id: str
    text: str
    category: str  # 'hardware_structure' | 'method_step' | 'constraint_control' | 'material_composition' | 'technical_effect' | 'mechanism'
    keywords: List[str] = field(default_factory=list)
    expanded_keywords: List[str] = field(default_factory=list)
    weight: float = 1.0
    origin: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "text": self.text,
            "category": self.category,
            "keywords": list(self.keywords),
            "expanded_keywords": list(self.expanded_keywords),
            "weight": round(self.weight, 2),
            "origin": self.origin,
        }


@dataclass
class InventionProfile:
    """Structured technical decomposition of a project for prior-art search & patent scoring."""

    title: str
    summary: str
    problem_solved: str
    core_mechanism: str
    technical_effect: str
    domain_tags: List[str]
    cpc_codes: List[str]
    features: List[AtomicFeature]
    search_queries: List[str]
    source_path: Optional[str] = None
    fingerprint: str = ""
    document_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "problem_solved": self.problem_solved,
            "core_mechanism": self.core_mechanism,
            "technical_effect": self.technical_effect,
            "domain_tags": list(self.domain_tags),
            "cpc_codes": list(self.cpc_codes),
            "features": [f.to_dict() for f in self.features],
            "search_queries": list(self.search_queries),
            "source_path": self.source_path,
            "fingerprint": self.fingerprint,
            "document_warnings": self.document_warnings,
        }


def _strip_inline_markdown(text: str) -> str:
    """Remove Markdown emphasis, links, sandbox paths, and code ticks cleanly."""
    t = (
        (text or "")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )

    # Drop sandbox/local file markdown links like [Simulation results](sandbox:/...)
    def _repl_link(m: re.Match) -> str:
        label = (m.group(1) or "").strip()
        target = (m.group(2) or "").strip().lower()
        if target.startswith(("sandbox:", "file:", "/", "z:", "c:", "d:")) or target.endswith(
            (".json", ".csv", ".log", ".md")
        ):
            return ""
        return label

    t = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _repl_link, t)
    # Remove stray filenames like summary.json or data/file.csv
    t = re.sub(
        r"\b[A-Za-z0-9_.-]+\.(?:json|csv|yaml|yml|toml|log|parquet|pt)\b",
        "",
        t,
        flags=re.IGNORECASE,
    )
    # Remove markdown emphasis & inline backticks
    t = re.sub(r"\*\*|\_\_|`", "", t)
    t = re.sub(r"(?<!\w)\*|\*(?!\w)", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _clean_markdown_to_technical_lines(raw: str) -> List[str]:
    """Normalize Markdown headings, tables, bullets, and links into clean technical lines."""
    if not raw:
        return []
    # Split inline markdown headings/table rows when text has been flattened onto one line
    normalized = re.sub(r"\s+(#{1,6}\s+)", r"\n\1", raw)
    normalized = re.sub(r"\s+(\|\s*[^|\n]+\s*\|)", r"\n\1", normalized)
    out: List[str] = []
    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip markdown horizontal rules / table separator lines like | --- | --- |
        if re.match(r"^\|?[\s:\-]{3,}(\|[\s:\-]+)*\|?$", line):
            continue
        # Handle markdown headings
        m_head = re.match(r"^#{1,6}\s+(.+)$", line)
        if m_head:
            heading_txt = _strip_inline_markdown(m_head.group(1))
            # If flattened text placed another table/sentence after a generic heading, strip just the heading phrase
            m_trailing = re.match(
                r"^(components?(?:\s+and\s+\w+)*|mechanism|architecture|overview|summary|results?|introduction)\b[:\s]*(.*)$",
                heading_txt,
                re.IGNORECASE,
            )
            if m_trailing:
                rem = (m_trailing.group(2) or "").strip()
                if not rem:
                    continue
                line = rem
            elif not heading_txt or _GENERIC_HEADING_RE.match(heading_txt):
                continue
            else:
                line = heading_txt
        # Handle markdown table rows: "| col1 | col2 |" -> "col1: col2"
        if "|" in line and (line.startswith("|") or line.count("|") >= 2):
            cells = [_strip_inline_markdown(c) for c in line.strip("|").split("|")]
            cells = [c for c in cells if c]
            if not cells:
                continue
            if all(c.lower() in _TABLE_HEADER_CELLS for c in cells):
                continue
            if len(cells) >= 2:
                head_cell = cells[0].rstrip(".:; ")
                body_cell = ". ".join(cells[1:])
                line = (
                    f"{head_cell}: {body_cell}"
                    if head_cell and body_cell
                    else (head_cell or body_cell)
                )
            else:
                line = cells[0]
        else:
            line = _strip_inline_markdown(line)
        line = re.sub(r"^[-*•\u2022]+\s+", "", line).strip()
        if line and len(line) >= 12 and not _GENERIC_HEADING_RE.match(line):
            out.append(line)
    return out


def _extract_keywords(text: str) -> List[str]:
    tokens = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9_-]{1,}\b", text.lower())
    seen: Set[str] = set()
    out: List[str] = []
    for tok in tokens:
        if len(tok) > 2 and tok not in STOPWORDS and not tok.isdigit() and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _extract_query_terms(text: str, project_acronyms: Optional[Set[str]] = None) -> List[str]:
    """Extract clean, searchable technical terms without revision tags, units, or report prose."""
    drop = set(QUERY_NOISE_WORDS)
    if project_acronyms:
        drop.update(a.lower() for a in project_acronyms)
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{2,}\b", text.lower())
    seen: Set[str] = set()
    out: List[str] = []
    for tok in tokens:
        if tok in drop:
            continue
        if re.match(r"^(?:rev|ver|v)\d+$", tok):
            continue
        if re.match(r"^\d+(?:st|nd|rd|th)(?:-|$)", tok):
            continue
        if any(ch.isdigit() for ch in tok) and len(tok) <= 6:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _categorize_feature(clause: str) -> Tuple[str, float]:
    low = clause.lower()
    if any(
        w in low
        for w in (
            "alloy",
            "polymer",
            "resin",
            "electrolyte",
            "coating",
            "catalyst",
            "compound",
            "substrate",
            "nano",
        )
    ):
        return "material_composition", 1.25
    if any(
        w in low
        for w in (
            "threshold",
            "ceiling",
            "guard",
            "interlock",
            "feedback",
            "adaptive",
            "dynamic",
            "closed-loop",
            "bounded",
            "policy",
            "sinusoidal",
            "quadratic",
            "profile",
            "opposed",
            "diagonal load",
        )
    ):
        return "constraint_control", 1.25
    if any(
        w in low
        for w in (
            "sensor",
            "actuator",
            "valve",
            "gear",
            "circuit",
            "electrode",
            "chamber",
            "gpu",
            "vram",
            "antenna",
            "module",
            "processor",
            "cam",
            "track",
            "roller",
            "follower",
            "guide",
            "pin",
            "rail",
            "rails",
            "suspension",
            "cartridge",
            "wheel",
            "chassis",
            "drive",
            "bearing",
            "spring",
            "rover",
        )
    ):
        return "hardware_structure", 1.2
    if any(
        w in low
        for w in (
            "latency",
            "efficiency",
            "reduce",
            "reduces",
            "reduction",
            "throughput",
            "accuracy",
            "prevent",
            "prevents",
            "speed",
            "power",
            "reaction force",
            "unwanted force",
        )
    ):
        return "technical_effect", 1.15
    if any(
        w in low
        for w in (
            "step",
            "detect",
            "compute",
            "extract",
            "classify",
            "route",
            "compress",
            "schedule",
            "measure",
            "train",
            "verify",
            "sense",
            "senses",
            "control",
            "equaliz",
            "align",
        )
    ):
        return "method_step", 1.05
    return "mechanism", 1.0


class InventionDecomposer:
    """Converts project descriptions or codebases into structured patent feature sets and queries."""

    @classmethod
    def from_description(
        cls,
        description: str,
        title: Optional[str] = None,
        domain_hint: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> InventionProfile:
        raw_text = (description or "").strip()
        if not raw_text:
            raise ValueError("Project description cannot be empty for patent evaluation.")

        clean_lines = _clean_markdown_to_technical_lines(raw_text)
        cleaned = re.sub(
            r"\s+", " ", " ".join(clean_lines) if clean_lines else _strip_inline_markdown(raw_text)
        ).strip()
        if not cleaned:
            cleaned = re.sub(r"\s+", " ", raw_text).strip()

        # Detect non-standard project acronyms (e.g., AIDL, ROBBIE) so searches target technical concepts
        project_acronyms: Set[str] = {
            tok
            for tok in re.findall(r"\b[A-Z][A-Z0-9]{1,7}\b", raw_text)
            if tok not in KNOWN_TECH_ACRONYMS
        }
        if title:
            for t_tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]{1,7}\b", title):
                if t_tok.isupper() and t_tok not in KNOWN_TECH_ACRONYMS:
                    project_acronyms.add(t_tok)

        # Split cleaned technical lines into focused clauses
        line_source = "\n".join(clean_lines) if clean_lines else cleaned
        raw_clauses = re.split(
            r"(?<=[.!?;])\s+|\s*\n+\s*|,\s+(?:and|while|wherein|thereby|which)\s+",
            line_source,
        )
        clauses: List[str] = []
        seen_c: Set[str] = set()
        for rc in raw_clauses:
            c = re.sub(r"^[-*•\d.)\s]+", "", re.sub(r"\s+", " ", rc)).strip()
            if len(c) < 18 or _GENERIC_HEADING_RE.match(c):
                continue
            if c.lower() not in seen_c:
                seen_c.add(c.lower())
                clauses.append(c)

        if not clauses:
            clauses = [cleaned]

        # Further break overly long single sentences on commas if needed to isolate distinct features
        if len(clauses) < 3 and len(cleaned) > 120:
            sub_parts = [p.strip() for p in re.split(r",\s+", cleaned) if len(p.strip()) >= 16]
            if len(sub_parts) > len(clauses):
                clauses = sub_parts

        features: List[AtomicFeature] = []
        for idx, clause in enumerate(clauses, 1):
            cat, weight = _categorize_feature(clause)
            kws = _extract_keywords(clause)
            if not kws:
                continue
            exp_kws = sorted(expand_patent_terms(set(kws)))
            features.append(
                AtomicFeature(
                    feature_id=f"F{idx}",
                    text=clause,
                    category=cat,
                    keywords=kws[:12],
                    expanded_keywords=exp_kws[:24],
                    weight=weight,
                )
            )

        if not features:
            kws = _extract_keywords(cleaned) or ["system", "mechanism"]
            features.append(
                AtomicFeature(
                    feature_id="F1",
                    text=cleaned,
                    category="mechanism",
                    keywords=kws[:12],
                    expanded_keywords=sorted(expand_patent_terms(set(kws)))[:24],
                    weight=1.0,
                )
            )

        # Extract problem, mechanism, and technical effect heuristically
        problem_solved = ""
        technical_effect = ""
        for f in features:
            low = f.text.lower()
            if not problem_solved and any(
                k in low
                for k in (
                    "problem",
                    "solve",
                    "prevent",
                    "avoid",
                    "bottleneck",
                    "without",
                    "limit",
                    "fail",
                    "crash",
                )
            ):
                problem_solved = f.text
            if not technical_effect and f.category == "technical_effect":
                technical_effect = f.text
        if not problem_solved:
            problem_solved = f"Addresses efficiency, accuracy, or structural constraints in {features[0].text[:120]}"
        if not technical_effect:
            technical_effect = features[-1].text

        core_mechanism = "; ".join(f.text for f in features[:3])[:380]

        domain_source = f"{domain_hint or ''} {cleaned}".strip()
        domain_tags, cpc_codes = classify_domain_and_cpc(domain_source)

        derived_title = (title or "").strip()
        if not derived_title:
            first_kws = _extract_keywords(features[0].text)[:5]
            derived_title = (
                " ".join(w.capitalize() for w in first_kws) if first_kws else "Project Invention"
            )

        # Generate multi-pass extreme search queries (free of project codenames/report fluff)
        all_kws = _extract_query_terms(
            cleaned, project_acronyms=project_acronyms
        ) or _extract_keywords(cleaned)
        # Keep search feature keywords filtered cleanly without starving claim-chart feature keywords
        query_features = [
            AtomicFeature(
                feature_id=f.feature_id,
                text=f.text,
                category=f.category,
                keywords=_extract_query_terms(f.text, project_acronyms=project_acronyms),
                expanded_keywords=f.expanded_keywords,
                weight=f.weight,
            )
            for f in features
        ]
        queries = cls._build_search_queries(derived_title, all_kws, query_features, domain_tags)

        fingerprint = hashlib.sha256(f"{derived_title}\n{cleaned}".encode("utf-8")).hexdigest()[:16]
        return InventionProfile(
            title=derived_title,
            summary=cleaned[:2400],
            problem_solved=problem_solved,
            core_mechanism=core_mechanism,
            technical_effect=technical_effect,
            domain_tags=domain_tags,
            cpc_codes=cpc_codes,
            features=features,
            search_queries=queries,
            source_path=source_path,
            fingerprint=fingerprint,
        )

    @classmethod
    def _build_search_queries(
        cls,
        title: str,
        all_kws: List[str],
        features: List[AtomicFeature],
        domain_tags: List[str],
    ) -> List[str]:
        queries: List[str] = []
        seen_sets: List[Set[str]] = []

        def _add(q: str):
            q_clean = re.sub(r"\s+", " ", q).strip()
            toks = set(q_clean.lower().split())
            if not q_clean or len(toks) < 2 or q_clean in queries:
                return
            # Avoid near-duplicate queries that differ by only 1 word
            for existing in seen_sets:
                overlap = len(toks & existing) / max(1, min(len(toks), len(existing)))
                if overlap >= 0.85 and len(toks ^ existing) <= 1:
                    return
            seen_sets.append(toks)
            queries.append(q_clean)

        # Anchor terms: hardware structures and core nouns from the primary description
        anchor_terms = [w for w in all_kws if w not in QUERY_NOISE_WORDS]
        if anchor_terms:
            _add(" ".join(anchor_terms[:5]))

        # Ranked feature queries covering distinct mechanisms (constraints, hardware, method)
        ranked_features = sorted(
            features,
            key=lambda f: (
                1
                if f.category
                in ("hardware_structure", "constraint_control", "material_composition")
                else 0,
                f.weight,
                len(f.keywords),
            ),
            reverse=True,
        )
        for feat in ranked_features:
            f_terms = [w for w in feat.keywords if w not in QUERY_NOISE_WORDS]
            if len(f_terms) >= 3:
                _add(" ".join(f_terms[:5]))
            elif len(f_terms) == 2 and anchor_terms:
                combined = f_terms + [w for w in anchor_terms if w not in f_terms][:2]
                _add(" ".join(combined))
            if len(queries) >= 4:
                break

        # Patent-synonym abstracted query for semantic recall across terminology gaps
        syn_terms: List[str] = []
        for kw in anchor_terms[:6]:
            if kw in PATENT_SYNONYM_MAP:
                cand = PATENT_SYNONYM_MAP[kw][0]
                if cand not in syn_terms:
                    syn_terms.append(cand)
            elif kw not in syn_terms:
                syn_terms.append(kw)
        if syn_terms:
            _add(" ".join(syn_terms[:5]))

        # Broad cross-domain / NPL 3-4 word query (ideal for OpenAlex / PatentsView)
        if len(anchor_terms) >= 4:
            broad = [anchor_terms[0], anchor_terms[1]]
            for feat in ranked_features:
                for kw in feat.keywords:
                    if kw not in broad and kw not in QUERY_NOISE_WORDS:
                        broad.append(kw)
                        break
                if len(broad) >= 4:
                    break
            _add(" ".join(broad[:4]))

        return queries[:6]

    @classmethod
    def from_workspace(
        cls,
        directory: str | Path,
        title: Optional[str] = None,
        domain_hint: Optional[str] = None,
        max_files: int = 20,
        description: str = "",
    ) -> InventionProfile:
        from robbie.patent.documents import read_documents

        progress("Finding invention documents")
        blocks, warnings = read_documents(directory, max_files)
        # The optional prompt provides context, never a replacement for the files.
        features = {}
        excluded = False
        previous = None
        inputs = set()
        extracted = set()
        for index, (origin, text) in enumerate(blocks):
            if index % max(1, len(blocks) // 100) == 0:
                progress("Extracting technical features", index, len(blocks))
            name = origin.rsplit(", ", 1)[0]
            inputs.add(name)
            if previous != name:
                previous, excluded = name, False
            keep = []
            for line in text.splitlines():
                heading = re.sub(r"^(?:#+\s*|\d+[.)]\s*)", "", line.strip()).strip(" *:").lower()
                # Prior-art tables describe other inventions, not the applicant's features.
                if heading in {
                    "references",
                    "bibliography",
                    "prior art",
                    "related work",
                    "background",
                    "background of the invention",
                }:
                    excluded = True
                    continue
                if heading in {
                    "claims",
                    "abstract",
                    "description",
                    "technical description",
                    "detailed description",
                    "detailed description of the invention",
                    "summary",
                    "summary of the invention",
                    "objectives",
                    "objective",
                    "invention details",
                    "embodiments",
                    "working principle",
                    "results",
                } or line.startswith("#"):
                    excluded = False
                    continue
                if not excluded:
                    keep.append(line)
            lines = _clean_markdown_to_technical_lines("\n".join(keep))
            if not lines:
                continue
            part = cls.from_description("\n".join(lines), title=title)
            for feat in part.features:
                key = feat.text.strip(" .").casefold()
                if len(key) < 18 or len(feat.keywords) < 2:
                    continue
                extracted.add(name)
                if key in features:
                    continue
                feat.origin = origin
                feat.feature_id = f"F{len(features) + 1}"
                features[key] = feat
        progress("Extracting technical features", len(blocks), len(blocks))
        if not features:
            raise ValueError("No technical passages found in the selected documents.")
        for name in sorted(inputs - extracted):
            warnings.append(f"{name}: no technical features extracted")
        if len(features) > 1500:
            raise ValueError("More than 1500 passages. Select the technical documents separately.")
        combined = "\n".join(f.text for f in features.values())
        profile = cls.from_description(
            combined, title=title, domain_hint=domain_hint, source_path=str(directory)
        )
        profile.features = list(features.values())
        # Include the strongest mechanism from each input in early search passes.
        per_file = {}
        for feature in profile.features:
            file = feature.origin.rsplit(", ", 1)[0]
            terms = _extract_query_terms(feature.text)
            if len(terms) >= 3 and (file not in per_file or feature.weight > per_file[file][0]):
                per_file[file] = (feature.weight, " ".join(terms[:5]))
        queries = [q for _, q in per_file.values()]
        profile.search_queries = list(dict.fromkeys(queries + profile.search_queries))
        if description.strip():
            context = cls.from_description(description, title=title)
            profile.search_queries = list(
                dict.fromkeys(profile.search_queries + context.search_queries)
            )
        profile.document_warnings = warnings
        return profile
