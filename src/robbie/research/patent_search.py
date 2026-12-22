"""Global patent and non-patent literature (NPL) search adapters for Project Robbie."""

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple

from robbie.utils.progress import progress, tracked
from robbie.utils.logger import logger


def _strip_html(text: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = unescape(cleaned).replace("\xa0", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass
class PriorArtDocument:
    """Normalized patent or non-patent literature (NPL) reference."""

    doc_id: str
    doc_type: str  # 'patent' | 'paper' | 'preprint' | 'code' | 'web'
    title: str
    url: str
    abstract: str
    source: str = "web"
    claims: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    cpc_codes: List[str] = field(default_factory=list)
    citations_out: List[str] = field(default_factory=list)
    filing_date: Optional[str] = None
    publication_date: Optional[str] = None
    assignee_or_authors: Optional[str] = None
    cited_by_count: int = 0
    total_cluster_hits: int = 0
    authority_score: float = 1.0
    relevance_score: float = 0.0

    body: List[str] = field(default_factory=list)
    pmcid: str = ""

    def evidence(self):
        for i, claim in enumerate(self.claims, 1):
            number = re.match(r"^\s*(\d+)[.)]", claim)
            yield f"claim {number[1] if number else i}", claim
        for i, paragraph in enumerate(self.body, 1):
            section = "description" if self.doc_type == "patent" else "article"
            yield f"{section} paragraph {i}", paragraph

    def full_text(self) -> str:
        """Only substantive passages can contribute to a score."""
        return "\n".join(text for _, text in self.evidence() if text.strip())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "title": self.title,
            "url": self.url,
            "abstract": self.abstract,
            "source": self.source,
            "claims": list(self.claims),
            "body": list(self.body),
            "pmcid": self.pmcid,
            "limitations": list(self.limitations),
            "cpc_codes": list(self.cpc_codes),
            "citations_out": list(self.citations_out),
            "filing_date": self.filing_date,
            "publication_date": self.publication_date,
            "assignee_or_authors": self.assignee_or_authors,
            "cited_by_count": self.cited_by_count,
            "total_cluster_hits": self.total_cluster_hits,
            "authority_score": round(self.authority_score, 3),
            "relevance_score": round(self.relevance_score, 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PriorArtDocument":
        return cls(
            doc_id=data.get("doc_id", ""),
            doc_type=data.get("doc_type", "patent"),
            title=data.get("title", ""),
            url=data.get("url", ""),
            abstract=data.get("abstract", ""),
            source=data.get("source", "unknown"),
            claims=list(data.get("claims", [])),
            body=list(data.get("body", [])),
            pmcid=data.get("pmcid", ""),
            limitations=list(data.get("limitations", [])),
            cpc_codes=list(data.get("cpc_codes", [])),
            citations_out=list(data.get("citations_out", [])),
            filing_date=data.get("filing_date"),
            publication_date=data.get("publication_date"),
            assignee_or_authors=data.get("assignee_or_authors"),
            cited_by_count=int(data.get("cited_by_count", 0)),
            total_cluster_hits=int(data.get("total_cluster_hits", 0)),
            authority_score=float(data.get("authority_score", 1.0)),
            relevance_score=float(data.get("relevance_score", 0.0)),
        )


def extract_limitations_from_text(text: str, max_items: int = 8) -> List[str]:
    """Extract technical limitations, drawbacks, or unsolved problems from prior-art text."""
    if not text:
        return []

    limitation_cues = re.compile(
        r"\b(however|limitation|drawback|disadvantage|problem|challenge|bottleneck|"
        r"suffer(?:s|ed|ing)?\s+from|fails?\s+to|unable\s+to|cannot|high\s+latency|"
        r"excessive|overhead|degrad(?:es?|ation)|complex(?:ity)?|costly|inaccurate|"
        r"insufficient|shortcoming|prone\s+to|vulnerable\s+to|does\s+not\s+(?:support|handle|prevent))\b",
        re.IGNORECASE,
    )
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
    findings: List[str] = []
    seen = set()
    for sent in sentences:
        s = sent.strip()
        if 35 <= len(s) <= 320 and limitation_cues.search(s):
            norm = s.lower()
            if norm not in seen:
                seen.add(norm)
                findings.append(s)
                if len(findings) >= max_items:
                    break
    return findings


class _PatentSections(HTMLParser):
    """Collect nested claim text and description blocks in document order."""

    def __init__(self):
        super().__init__()
        self.sections = {"claims": [], "description": []}
        self.current = None
        self.depth = 0
        self.parts = []

    def flush(self):
        text = " ".join("".join(self.parts).split())
        if text and self.current:
            self.sections[self.current].append(text)
        self.parts.clear()

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if tag == "section":
            if self.current:
                self.depth += 1
            elif props.get("itemprop") in self.sections:
                self.current = props["itemprop"]
                self.depth = 1
        if not self.current:
            return
        if self.current == "description" and tag in ("div", "p", "li", "tr"):
            self.flush()
        elif self.current == "claims" and (
            "claim" in (props.get("class") or "").split() or props.get("itemprop") == "content"
        ):
            self.flush()
        elif tag in ("br", "div", "p", "td"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if self.current and tag == "section":
            self.depth -= 1
            if not self.depth:
                self.flush()
                self.current = None
        elif self.current and tag in ("div", "p", "td"):
            self.parts.append(" ")

    def handle_data(self, data):
        if self.current:
            self.parts.append(data)


class GooglePatentsSearchEngine:
    """Global patent search via Google Patents public XHR and document pages."""

    XHR_URL = "https://patents.google.com/xhr/query"
    PATENT_BASE = "https://patents.google.com/patent"
    USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )

    def __init__(self):
        self._rate_limited = False

    @classmethod
    def parse_xhr_payload(cls, payload: Dict[str, Any]) -> Tuple[List[PriorArtDocument], int]:
        """Parse Google Patents XHR JSON response into normalized PriorArtDocument items."""
        results_block = payload.get("results", {})
        total_hits = int(results_block.get("total_num_results", 0) or 0)
        clusters = results_block.get("cluster", []) or []
        docs: List[PriorArtDocument] = []
        seen_ids = set()

        for cluster in clusters:
            for item in cluster.get("result", []) or []:
                pat = item.get("patent", {})
                pub_num = (pat.get("publication_number") or "").strip()
                if not pub_num or pub_num in seen_ids:
                    continue
                seen_ids.add(pub_num)

                title = _strip_html(pat.get("title") or pub_num).lstrip(". ").strip()
                snippet = _strip_html(pat.get("snippet") or "")
                assignee = _strip_html(pat.get("assignee") or "") or None
                inventor = _strip_html(pat.get("inventor") or "") or None
                owner = assignee or inventor

                docs.append(
                    PriorArtDocument(
                        doc_id=pub_num,
                        doc_type="patent",
                        title=title or pub_num,
                        url=f"{cls.PATENT_BASE}/{urllib.parse.quote(pub_num)}/en",
                        abstract=snippet,
                        source="google_patents",
                        filing_date=pat.get("filing_date"),
                        publication_date=pat.get("publication_date") or pat.get("grant_date"),
                        assignee_or_authors=owner,
                        total_cluster_hits=total_hits,
                        authority_score=1.8,
                    )
                )
        return docs, total_hits

    @classmethod
    def parse_patent_html(cls, html_text: str, doc_id: str = "") -> Dict[str, Any]:
        """Extract abstract, claims, CPC codes, description limitations, and backward citations."""
        abstract = ""
        m_abs = re.search(
            r'<section\s+itemprop="abstract"[^>]*>(.*?)</section>', html_text, re.S | re.I
        )
        if m_abs:
            abstract = _strip_html(m_abs.group(1))
            abstract = re.sub(r"^Abstract\s*", "", abstract, flags=re.I).strip()

        parser = _PatentSections()
        parser.feed(html_text)
        parser.close()
        claims = []
        for block in parser.sections["claims"]:
            block = re.sub(r"^Claims\s*(?:\(\d+\))?\s*", "", block, flags=re.I)
            claims.extend(
                c.strip()
                for c in re.split(r"(?<!\S)(?=\d+\.\s+[A-Z])", block)
                if len(c.strip()) >= 12
            )
        body = [p for p in parser.sections["description"] if len(p) >= 12]

        cpc_raw = re.findall(r'itemprop="Code"[^>]*>([^<]+)<', html_text, re.I)
        cpc_codes: List[str] = []
        seen_cpc = set()
        for code in cpc_raw:
            c = code.strip()
            # Keep detailed subgroup/group CPC codes (e.g. G06N3/08, H04L9/32)
            if len(c) >= 4 and "/" in c and c not in seen_cpc:
                seen_cpc.add(c)
                cpc_codes.append(c)
            if len(cpc_codes) >= 12:
                break

        limitations = extract_limitations_from_text(" ".join(body), max_items=6)

        cited_raw = re.findall(
            r'<tr[^>]*itemprop="backwardReferencesOrig"[^>]*>.*?<span[^>]*itemprop="publicationNumber"[^>]*>([^<]+)<',
            html_text,
            re.S | re.I,
        )
        if not cited_raw:
            cited_raw = re.findall(r'data-patent-id="([A-Z]{2}\d+[A-Z0-9]*)"', html_text)
        citations_out: List[str] = []
        for cid in cited_raw:
            c = cid.strip()
            if c and c != doc_id and c not in citations_out:
                citations_out.append(c)
            if len(citations_out) >= 10:
                break

        return {
            "abstract": abstract,
            "claims": claims,
            "body": body,
            "cpc_codes": cpc_codes,
            "limitations": limitations,
            "citations_out": citations_out,
        }

    def search(
        self,
        query: str,
        max_results: int = 10,
        cpc: Optional[str] = None,
        timeout: float = 8.0,
    ) -> Tuple[List[PriorArtDocument], int]:
        """Execute a global patent query via Google Patents XHR."""
        if not query or not query.strip() or self._rate_limited:
            return [], 0

        inner_params = [
            f"q={urllib.parse.quote(query.strip())}",
            f"num={max(10, min(max_results, 30))}",
        ]
        if cpc:
            inner_params.append(f"cpc={urllib.parse.quote(cpc.strip())}")
        inner_query = "&".join(inner_params)
        url = f"{self.XHR_URL}?url={urllib.parse.quote(inner_query, safe='')}"

        req = urllib.request.Request(url, headers={"User-Agent": self.USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            docs, total = self.parse_xhr_payload(payload)
            return docs[:max_results], total
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                self._rate_limited = True
            logger.warning(f"Google Patents XHR query failed for '{query}': {e}")
            return [], 0
        except Exception as e:
            logger.warning(f"Google Patents XHR query failed for '{query}': {e}")
            return [], 0

    def fetch_patent_details(self, doc: PriorArtDocument, timeout: float = 8.0) -> PriorArtDocument:
        """Enrich a PriorArtDocument with full abstract, claims, CPC codes, and limitations."""
        if not doc.url or not doc.url.startswith("http") or self._rate_limited:
            return doc
        req = urllib.request.Request(doc.url, headers={"User-Agent": self.USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read(16_000_001)
                if len(raw) > 16_000_000:
                    return doc
                html_text = raw.decode("utf-8", errors="replace")
            details = self.parse_patent_html(html_text, doc_id=doc.doc_id)
            if details["abstract"] and len(details["abstract"]) > len(doc.abstract):
                doc.abstract = details["abstract"]
            if details["body"]:
                doc.body = details["body"]
            if details["claims"]:
                doc.claims = details["claims"]
            if details["cpc_codes"]:
                doc.cpc_codes = details["cpc_codes"]
            if details["limitations"]:
                doc.limitations = details["limitations"]
            if details["citations_out"]:
                doc.citations_out = details["citations_out"]
        except Exception as e:
            logger.debug(f"Patent detail fetch skipped for {doc.doc_id}: {e}")
        return doc


class PatentsViewSearchEngine:
    """Optional USPTO PatentsView Search API v1 client (requires PATENTSVIEW_API_KEY)."""

    API_URL = "https://search.patentsview.org/api/v1/patent/"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("PATENTSVIEW_API_KEY", "").strip()

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def search(
        self, query: str, max_results: int = 8, timeout: float = 8.0
    ) -> List[PriorArtDocument]:
        if not self.available or not query.strip():
            return []
        q_obj = {"_text_any": {"patent_abstract": query.strip()}}
        f_obj = ["patent_id", "patent_title", "patent_abstract", "patent_date"]
        o_obj = {"size": min(max_results, 25)}
        params = urllib.parse.urlencode(
            {
                "q": json.dumps(q_obj),
                "f": json.dumps(f_obj),
                "o": json.dumps(o_obj),
            }
        )
        req = urllib.request.Request(
            f"{self.API_URL}?{params}",
            headers={"X-Api-Key": self.api_key, "User-Agent": "ProjectRobbie/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            docs: List[PriorArtDocument] = []
            for pat in data.get("patents", []) or []:
                pid = str(pat.get("patent_id", "")).strip()
                if not pid:
                    continue
                pub_id = pid if pid.startswith("US") else f"US{pid}"
                docs.append(
                    PriorArtDocument(
                        doc_id=pub_id,
                        doc_type="patent",
                        title=str(pat.get("patent_title", pub_id)).strip(),
                        url=f"https://patents.google.com/patent/{pub_id}/en",
                        abstract=str(pat.get("patent_abstract", "")).strip(),
                        source="patentsview",
                        publication_date=pat.get("patent_date"),
                        authority_score=1.85,
                    )
                )
            return docs
        except Exception as e:
            logger.warning(f"PatentsView search failed for '{query}': {e}")
            return []


class OpenAlexSearchEngine:
    """Cross-domain academic non-patent literature (NPL) search via OpenAlex."""

    API_URL = "https://api.openalex.org/works"

    @staticmethod
    def fetch_article(doc: PriorArtDocument, timeout: float):
        if not re.fullmatch(r"PMC\d+", doc.pmcid):
            return
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{doc.pmcid}/fullTextXML"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                data = response.read(8_000_001)
            if len(data) > 8_000_000:
                return
            root = ET.fromstring(data)
            body = root.find("./{*}body")
            if body is None:
                return
            doc.body = [" ".join("".join(p.itertext()).split()) for p in body.iterfind(".//{*}p")]
            doc.body = [p for p in doc.body if len(p) >= 20]
            if doc.body:
                doc.url = f"https://pmc.ncbi.nlm.nih.gov/articles/{doc.pmcid}/"
        except (OSError, ValueError, ET.ParseError) as exc:
            logger.warning("Full text unavailable for %s: %s", doc.pmcid, exc)

    @staticmethod
    def reconstruct_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
        """Rebuild readable abstract text from OpenAlex inverted-index map."""
        if not inverted_index or not isinstance(inverted_index, dict):
            return ""
        positions: List[Tuple[int, str]] = []
        for word, idxs in inverted_index.items():
            for pos in idxs:
                positions.append((pos, word))
        if not positions:
            return ""
        positions.sort(key=lambda x: x[0])
        return " ".join(w for _, w in positions)

    @classmethod
    def parse_response(cls, payload: Dict[str, Any]) -> Tuple[List[PriorArtDocument], int]:
        total = int((payload.get("meta") or {}).get("count", 0) or 0)
        docs: List[PriorArtDocument] = []
        for work in payload.get("results", []) or []:
            title = (work.get("title") or "").strip()
            if not title:
                continue
            raw_id = str(work.get("id") or "")
            oa_id = raw_id.rsplit("/", 1)[-1] or title[:24]
            doi = work.get("doi")
            primary_loc = work.get("primary_location") or {}
            landing = primary_loc.get("landing_page_url")
            url = doi or landing or raw_id
            abstract = cls.reconstruct_abstract(work.get("abstract_inverted_index"))
            authors = [
                (a.get("author") or {}).get("display_name", "")
                for a in (work.get("authorships") or [])[:3]
            ]
            author_str = ", ".join(a for a in authors if a) or None
            pub_date = work.get("publication_date") or (
                str(work.get("publication_year")) if work.get("publication_year") else None
            )
            docs.append(
                PriorArtDocument(
                    doc_id=f"openalex:{oa_id}",
                    doc_type="paper",
                    title=title,
                    url=url,
                    abstract=abstract,
                    source="openalex",
                    pmcid=str((work.get("ids") or {}).get("pmcid") or "")
                    .rstrip("/")
                    .rsplit("/", 1)[-1]
                    .upper(),
                    limitations=extract_limitations_from_text(abstract, max_items=3),
                    publication_date=pub_date,
                    assignee_or_authors=author_str,
                    cited_by_count=int(work.get("cited_by_count", 0) or 0),
                    total_cluster_hits=total,
                    authority_score=1.65,
                )
            )
        return docs, total

    def search(
        self, query: str, max_results: int = 8, timeout: float = 8.0
    ) -> Tuple[List[PriorArtDocument], int]:
        if not query.strip():
            return [], 0
        params = urllib.parse.urlencode(
            {
                "search": query.strip(),
                "per-page": min(max_results, 20),
            }
        )
        req = urllib.request.Request(
            f"{self.API_URL}?{params}",
            headers={"User-Agent": "ProjectRobbie/1.0 (mailto:robbie-research@localhost)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return self.parse_response(data)
        except Exception as e:
            logger.warning(f"OpenAlex search failed for '{query}': {e}")
            return [], 0


class ArxivSearchEngine:
    """Scientific preprint search via arXiv Atom API."""

    API_URL = "https://export.arxiv.org/api/query"

    @staticmethod
    def fetch_article(doc: PriorArtDocument, timeout: float):
        ident = doc.doc_id.removeprefix("arxiv:")
        if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", ident):
            return
        url = f"https://arxiv.org/html/{ident}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                data = response.read(8_000_001)
            if len(data) > 8_000_000:
                return
            html = data.decode("utf-8", errors="replace")
            article = re.search(r"<article\b[^>]*>(.*?)</article>", html, re.I | re.S)
            if not article:
                return
            sections = re.split(r"<section\b", article[1], flags=re.I)[1:]
            for section in sections:
                if "ltx_bibliography" in section[:200]:
                    break
                for para in re.findall(r"<p\b[^>]*>(.*?)</p>", section, re.I | re.S):
                    text = _strip_html(para)
                    if len(text) >= 20 and text != doc.abstract:
                        doc.body.append(text)
            if doc.body:
                doc.url = url
        except (OSError, ValueError) as exc:
            logger.warning("Article unavailable for %s: %s", ident, exc)

    @classmethod
    def parse_atom(cls, xml_text: str) -> List[PriorArtDocument]:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        docs: List[PriorArtDocument] = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)
            id_el = entry.find("atom:id", ns)
            pub_el = entry.find("atom:published", ns)
            if title_el is None or id_el is None:
                continue
            title = re.sub(r"\s+", " ", (title_el.text or "")).strip()
            summary = (
                re.sub(r"\s+", " ", (summary_el.text or "")).strip()
                if summary_el is not None
                else ""
            )
            url = (id_el.text or "").strip()
            arxiv_id = url.rsplit("/", 1)[-1]
            authors = [
                (a.find("atom:name", ns).text or "").strip()
                for a in entry.findall("atom:author", ns)[:3]
                if a.find("atom:name", ns) is not None
            ]
            pub_date = (pub_el.text or "")[:10] if pub_el is not None and pub_el.text else None
            docs.append(
                PriorArtDocument(
                    doc_id=f"arxiv:{arxiv_id}",
                    doc_type="preprint",
                    title=title,
                    url=url,
                    abstract=summary,
                    source="arxiv",
                    limitations=extract_limitations_from_text(summary, max_items=3),
                    publication_date=pub_date,
                    assignee_or_authors=", ".join(a for a in authors if a) or None,
                    authority_score=1.55,
                )
            )
        return docs

    def search(
        self, query: str, max_results: int = 6, timeout: float = 8.0
    ) -> List[PriorArtDocument]:
        if not query.strip():
            return []
        params = urllib.parse.urlencode(
            {
                "search_query": f"all:{query.strip()}",
                "start": 0,
                "max_results": min(max_results, 15),
            }
        )
        req = urllib.request.Request(
            f"{self.API_URL}?{params}",
            headers={"User-Agent": "ProjectRobbie/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_text = resp.read().decode("utf-8", errors="replace")
            return self.parse_atom(xml_text)
        except Exception as e:
            logger.warning(f"arXiv search failed for '{query}': {e}")
            return []


class GitHubPriorArtEngine:
    """Open-source code prior-art search via GitHub Search API."""

    API_URL = "https://api.github.com/search/repositories"

    @classmethod
    def parse_response(cls, payload: Dict[str, Any]) -> Tuple[List[PriorArtDocument], int]:
        total = int(payload.get("total_count", 0) or 0)
        docs: List[PriorArtDocument] = []
        for item in payload.get("items", []) or []:
            full_name = item.get("full_name") or ""
            url = item.get("html_url") or ""
            if not full_name or not url:
                continue
            desc = (item.get("description") or "").strip()
            topics = ", ".join(item.get("topics") or [])
            abstract = desc + (f" [Topics: {topics}]" if topics else "")
            docs.append(
                PriorArtDocument(
                    doc_id=f"github:{full_name}",
                    doc_type="code",
                    title=f"GitHub Repository: {full_name}",
                    url=url,
                    abstract=abstract,
                    source="github",
                    publication_date=(item.get("created_at") or "")[:10] or None,
                    assignee_or_authors=(item.get("owner") or {}).get("login"),
                    cited_by_count=int(item.get("stargazers_count", 0) or 0),
                    total_cluster_hits=total,
                    authority_score=1.45,
                )
            )
        return docs, total

    def search(
        self, query: str, max_results: int = 5, timeout: float = 6.0
    ) -> Tuple[List[PriorArtDocument], int]:
        if not query.strip():
            return [], 0
        params = urllib.parse.urlencode(
            {
                "q": query.strip(),
                "sort": "stars",
                "order": "desc",
                "per_page": min(max_results, 10),
            }
        )
        req = urllib.request.Request(
            f"{self.API_URL}?{params}",
            headers={
                "User-Agent": "ProjectRobbie/1.0",
                "Accept": "application/vnd.github+json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return self.parse_response(data)
        except Exception as e:
            logger.warning(f"GitHub prior-art search failed for '{query}': {e}")
            return [], 0


class UnifiedPatentSearchEngine:
    """Multi-pass prior-art orchestrator across global patents, academic papers, and open-source code."""

    def __init__(self):
        self.patents_engine = GooglePatentsSearchEngine()
        self.patentsview_engine = PatentsViewSearchEngine()
        self.openalex_engine = OpenAlexSearchEngine()
        self.arxiv_engine = ArxivSearchEngine()
        self.github_engine = GitHubPriorArtEngine()

    def search_multi_pass(
        self,
        queries: List[str],
        cpc_codes: Optional[List[str]] = None,
        depth: str = "deep",  # 'standard' | 'deep' | 'extreme'
        timeout: float = 8.0,
        fetch_details_count: int = 4,
        include_citation_snowball: bool = True,
    ) -> Tuple[List[PriorArtDocument], Dict[str, Any]]:
        """Run multi-query prior-art retrieval across patents + NPL + citation snowballing."""
        depth_cfg = {
            "standard": {
                "pat_per_q": 6,
                "oa_per_q": 5,
                "ax_per_q": 4,
                "gh_per_q": 3,
                "max_queries": 2,
                "details": 2,
            },
            "deep": {
                "pat_per_q": 10,
                "oa_per_q": 6,
                "ax_per_q": 4,
                "gh_per_q": 4,
                "max_queries": 4,
                "details": 4,
            },
            "extreme": {
                "pat_per_q": 15,
                "oa_per_q": 8,
                "ax_per_q": 6,
                "gh_per_q": 5,
                "max_queries": 6,
                "details": 6,
            },
        }.get(
            depth,
            {
                "pat_per_q": 10,
                "oa_per_q": 6,
                "ax_per_q": 4,
                "gh_per_q": 4,
                "max_queries": 4,
                "details": 4,
            },
        )

        details_limit = (
            max(fetch_details_count, depth_cfg["details"]) if fetch_details_count > 0 else 0
        )
        docs_by_id: Dict[str, PriorArtDocument] = {}
        total_patent_hits = 0
        total_paper_hits = 0
        queries_run: List[str] = []
        patent_ranks = {}

        def _add(candidates: List[PriorArtDocument]):
            for rank, d in enumerate(candidates):
                if d.doc_type == "patent":
                    patent_ranks[d.doc_id.upper()] = min(
                        rank, patent_ranks.get(d.doc_id.upper(), rank)
                    )
                key = d.doc_id.upper() if d.doc_type == "patent" else d.url.lower()
                if key not in docs_by_id:
                    docs_by_id[key] = d
                else:
                    existing = docs_by_id[key]
                    if len(d.abstract) > len(existing.abstract):
                        existing.abstract = d.abstract

        active_queries = [q.strip() for q in queries if q and q.strip()][: depth_cfg["max_queries"]]
        for idx, q in enumerate(active_queries):
            queries_run.append(q)
            progress(f"Searching Google Patents for query {idx + 1} of {len(active_queries)}", idx, len(active_queries))
            pat_docs, pat_total = self.patents_engine.search(
                q, max_results=depth_cfg["pat_per_q"], timeout=timeout
            )
            total_patent_hits = max(total_patent_hits, pat_total)
            _add(pat_docs)

            if idx == 0 and self.patentsview_engine.available:
                progress(f"Searching PatentsView for query {idx + 1} of {len(active_queries)}", idx, len(active_queries))
                _add(
                    self.patentsview_engine.search(
                        q, max_results=depth_cfg["pat_per_q"], timeout=timeout
                    )
                )

            if idx < 2:
                progress(f"Searching OpenAlex for query {idx + 1} of {len(active_queries)}", idx, len(active_queries))
                oa_docs, oa_total = self.openalex_engine.search(
                    q, max_results=depth_cfg["oa_per_q"], timeout=timeout
                )
                total_paper_hits = max(total_paper_hits, oa_total)
                _add(oa_docs)
                progress(f"Searching arXiv for query {idx + 1} of {len(active_queries)}", idx, len(active_queries))
                _add(
                    self.arxiv_engine.search(q, max_results=depth_cfg["ax_per_q"], timeout=timeout)
                )

            if idx == 0:
                progress(f"Searching GitHub for query {idx + 1} of {len(active_queries)}", idx, len(active_queries))
                gh_docs, _ = self.github_engine.search(
                    q, max_results=depth_cfg["gh_per_q"], timeout=timeout
                )
                _add(gh_docs)

        if active_queries:
            progress("Search queries complete", len(active_queries), len(active_queries))

        # CPC-scoped pass in deep/extreme mode
        if cpc_codes and active_queries and depth in ("deep", "extreme"):
            for cpc in tracked(cpc_codes[:2], lambda item: f"Searching patent class {item}"):
                cpc_docs, cpc_total = self.patents_engine.search(
                    active_queries[0], max_results=6, cpc=cpc, timeout=timeout
                )
                total_patent_hits = max(total_patent_hits, cpc_total)
                _add(cpc_docs)

        all_docs = list(docs_by_id.values())

        # Fetch full claims, CPCs, and limitations for top patent candidates
        patent_candidates = [d for d in all_docs if d.doc_type == "patent"]
        # Take high-ranking hits across queries before filling from one query.
        patent_candidates.sort(key=lambda d: patent_ranks[d.doc_id.upper()])
        enriched_patents: List[PriorArtDocument] = []
        for pat in tracked(patent_candidates[:details_limit], lambda item: f"Fetching claims and description for {item.doc_id}"):
            self.patents_engine.fetch_patent_details(pat, timeout=timeout)
            enriched_patents.append(pat)

        articles = [d for d in all_docs if d.source == "arxiv"]
        for article in tracked(articles[:details_limit], lambda item: f"Fetching article {item.doc_id}"):
            self.arxiv_engine.fetch_article(article, timeout=timeout)

        papers = [d for d in all_docs if d.source == "openalex" and d.pmcid]
        for paper in tracked(papers[:details_limit], lambda item: f"Reading article {item.pmcid}"):
            self.openalex_engine.fetch_article(paper, timeout=timeout)

        # 1-hop backward citation snowballing for top patents in extreme mode
        if include_citation_snowball and depth == "extreme" and enriched_patents:
            snowball_ids: List[str] = []
            for pat in enriched_patents[:2]:
                for cid in pat.citations_out[:2]:
                    if cid.upper() not in docs_by_id and cid not in snowball_ids:
                        snowball_ids.append(cid)
            for cid in tracked(snowball_ids[:3], lambda item: f"Checking cited patent {item}"):
                stub = PriorArtDocument(
                    doc_id=cid,
                    doc_type="patent",
                    title=f"Cited Prior Art Patent {cid}",
                    url=f"{GooglePatentsSearchEngine.PATENT_BASE}/{urllib.parse.quote(cid)}/en",
                    abstract="",
                    source="google_patents_citation",
                    authority_score=1.75,
                )
                self.patents_engine.fetch_patent_details(stub, timeout=timeout)
                if stub.abstract or stub.claims or stub.body:
                    _add([stub])

        final_docs = list(docs_by_id.values())
        stats = {
            "queries_executed": queries_run,
            "total_unique_docs": len(final_docs),
            "patents_found": sum(1 for d in final_docs if d.doc_type == "patent"),
            "papers_found": sum(1 for d in final_docs if d.doc_type in ("paper", "preprint")),
            "code_found": sum(1 for d in final_docs if d.doc_type == "code"),
            "total_patent_cluster_hits": total_patent_hits,
            "total_paper_cluster_hits": total_paper_hits,
            "google_patents_rate_limited": bool(
                getattr(self.patents_engine, "_rate_limited", False)
            ),
            "depth": depth,
        }
        return final_docs, stats
