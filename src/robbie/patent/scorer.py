"""Hybrid lexical/semantic claim-chart matching and retrieved-text overlap scoring."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from robbie.utils.progress import progress
from robbie.patent.analyzer import AtomicFeature, InventionProfile
from robbie.patent.taxonomy import PATENT_SYNONYM_MAP
from robbie.research.patent_search import PriorArtDocument


@dataclass
class FeatureMatch:
    """Element-by-element comparison between an invention feature and retrieved prior art."""

    feature_id: str
    feature_text: str
    category: str
    status: str
    similarity: float
    best_doc_id: Optional[str] = None
    best_doc_title: Optional[str] = None
    best_doc_url: Optional[str] = None
    best_doc_type: Optional[str] = None
    matched_excerpt: str = ""
    covering_docs_count: int = 0
    origin: str = ""
    matched_section: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "feature_text": self.feature_text,
            "category": self.category,
            "status": self.status,
            "similarity": round(self.similarity, 3),
            "best_doc_id": self.best_doc_id,
            "best_doc_title": self.best_doc_title,
            "best_doc_url": self.best_doc_url,
            "best_doc_type": self.best_doc_type,
            "matched_excerpt": self.matched_excerpt,
            "covering_docs_count": self.covering_docs_count,
            "origin": self.origin,
            "matched_section": self.matched_section,
        }


@dataclass
class NoveltyScoreBreakdown:
    """Text comparison only. Legacy score keys are retained for saved dossiers."""

    overall_score: float
    anticipation_safety: float  # Inverse closest-reference overlap
    non_obviousness: float  # Inverse combined overlap, not a legal conclusion
    technical_specificity: float  # Descriptive only
    whitespace_score: float  # Unmatched feature percentage
    patentability_band: str
    novel_feature_count: int
    partial_feature_count: int
    disclosed_feature_count: int
    killer_reference_id: Optional[str] = None
    killer_reference_coverage: float = 0.0
    combined_top3_coverage: float = 0.0
    evidence_status: str = "insufficient"
    relevant_documents: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_status": self.evidence_status,
            "relevant_documents": self.relevant_documents,
            "overall_score": round(self.overall_score, 1),
            "anticipation_safety": round(self.anticipation_safety, 1),
            "non_obviousness": round(self.non_obviousness, 1),
            "technical_specificity": round(self.technical_specificity, 1),
            "whitespace_score": round(self.whitespace_score, 1),
            "patentability_band": self.patentability_band,
            "novel_feature_count": self.novel_feature_count,
            "partial_feature_count": self.partial_feature_count,
            "disclosed_feature_count": self.disclosed_feature_count,
            "killer_reference_id": self.killer_reference_id,
            "killer_reference_coverage": round(self.killer_reference_coverage, 3),
            "combined_top3_coverage": round(self.combined_top3_coverage, 3),
        }


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b[a-z0-9]{2,}\b", text.lower())


def _stem_token(tok: str) -> str:
    low = tok.lower()
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    if low.endswith("ing") and len(low) > 5:
        return low[:-3]
    if low.endswith("ed") and len(low) > 4:
        return low[:-2]
    if low.endswith("es") and len(low) > 4 and not low.endswith(("ses", "xes", "zes")):
        return (
            low[:-1]
            if low.endswith(("ces", "ges", "ses", "tes", "ves", "nes", "les", "res"))
            else low[:-2]
        )
    if low.endswith("s") and len(low) > 3 and not low.endswith("ss"):
        return low[:-1]
    return low


def _expand_token_set(tokens: List[str]) -> Set[str]:
    out: Set[str] = set()
    for t in tokens:
        for part in t.lower().split("-"):
            if len(part) >= 2:
                out.add(part)
                out.add(_stem_token(part))
    return out


def _char_trigrams(text: str) -> Counter:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if len(norm) < 3:
        return Counter([norm]) if norm else Counter()
    return Counter(norm[i : i + 3] for i in range(len(norm) - 2))


def _cosine_counter(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    if not common:
        return 0.0
    dot = sum(c1[k] * c2[k] for k in common)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0


def _split_doc_sentences(doc: PriorArtDocument) -> List[str]:
    text = doc.full_text()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


class PassageIndex:
    """Shortlist by term overlap, then compare one passage at a time."""

    def __init__(self, doc):
        self.rows = []
        self.exact = {}
        self.postings = defaultdict(list)
        for section, block in doc.evidence():
            for sentence in re.split(r"(?<=[.!?;])\s+|\n+", block):
                sentence = sentence.strip()
                if not sentence:
                    continue
                for stem in _expand_token_set(_tokenize(sentence)):
                    self.postings[stem].append(len(self.rows))
                self.exact.setdefault(sentence.casefold().strip(" ."), (sentence, section))
                self.rows.append((section, sentence))

    def match(self, feature, idf):
        exact = self.exact.get(feature.text.casefold().strip(" ."))
        if exact:
            return (1.0, *exact)
        terms = _expand_token_set(_tokenize(feature.text) + feature.expanded_keywords)
        for key in feature.keywords:
            for synonym in PATENT_SYNONYM_MAP.get(key, ()):
                terms.update(_tokenize(synonym))
        hits = Counter(i for term in sorted(terms) for i in self.postings.get(term, ()))
        best = (0.0, "", "")
        for idx in sorted(
            hits, key=lambda i: (-hits[i], abs(len(self.rows[i][1]) - len(feature.text)), i)
        )[:8]:
            section, text = self.rows[idx]
            passage = PriorArtDocument("", "", "", "", "", body=[text])
            sim, excerpt = NoveltyScorer._feature_doc_similarity(feature, passage, [text], idf)
            if sim > best[0]:
                best = (sim, excerpt, section)
            if sim == 1:
                break
        return best


def _band_for_score(score: float) -> str:
    if score < 25:
        return "High text overlap"
    if score < 55:
        return "Moderate text overlap"
    return "Lower overlap in retrieved text"


class NoveltyScorer:
    """Computes element-by-element claim charts and retrieved-text distance scores."""

    @staticmethod
    def _compute_corpus_idf(docs: List[PriorArtDocument]) -> Dict[str, float]:
        n_docs = max(1, len(docs))
        df: Counter = Counter()
        for d in docs:
            toks = set(_tokenize(d.full_text()))
            for t in toks:
                df[t] += 1
        return {t: math.log((n_docs + 1.5) / (count + 0.5)) + 0.5 for t, count in df.items()}

    @staticmethod
    def _feature_doc_similarity(
        feature: AtomicFeature,
        doc: PriorArtDocument,
        doc_sentences: List[str],
        idf: Dict[str, float],
    ) -> Tuple[float, str]:
        doc_text = doc.full_text()
        if not doc_text:
            return 0.0, ""

        raw_doc_tokens = _tokenize(doc_text)
        doc_tokens = set(raw_doc_tokens)
        doc_stems = _expand_token_set(raw_doc_tokens)
        if not doc_tokens:
            return 0.0, ""

        # An exact sentence remains an exact match even when keyword expansion
        # or document frequency changes in a later search.
        for sentence in doc_sentences:
            if sentence.casefold().strip(" .") == feature.text.casefold().strip(" ."):
                return 1.0, sentence

        # 1. IDF-weighted keyword + morphological stem + synonym match against full document
        raw_kws = feature.keywords or _tokenize(feature.text)
        # Flatten hyphenated keywords (e.g., "load-bearing" -> "load", "bearing") for fair token matching
        kws: List[str] = []
        seen_kw: Set[str] = set()
        for raw_k in raw_kws:
            parts = [p for p in raw_k.lower().split("-") if len(p) >= 2] or [raw_k.lower()]
            for part in parts:
                if part not in seen_kw:
                    seen_kw.add(part)
                    kws.append(part)

        total_w = 0.0
        matched_w = 0.0
        for kw in kws:
            w = idf.get(kw, 1.5)
            total_w += w
            stem = _stem_token(kw)
            if kw in doc_tokens:
                matched_w += w
            elif stem in doc_stems:
                matched_w += w * 0.90
            elif kw in PATENT_SYNONYM_MAP:
                # Check if any patent-terminology equivalent appears in the doc
                syn_hit = False
                for syn in PATENT_SYNONYM_MAP[kw]:
                    syn_toks = set(_tokenize(syn))
                    if syn_toks and (
                        syn_toks.issubset(doc_tokens)
                        or {_stem_token(s) for s in syn_toks}.issubset(doc_stems)
                    ):
                        syn_hit = True
                        break
                if syn_hit:
                    matched_w += w * 0.85

        kw_recall = (matched_w / total_w) if total_w > 0 else 0.0

        # 2. Best sentence/claim local overlap + char-trigram similarity
        feat_trigrams = _char_trigrams(feature.text)
        feat_kw_set = set(kws)
        feat_stem_set = {_stem_token(k) for k in kws}
        feat_exp_set = _expand_token_set(list(feature.expanded_keywords or kws))
        best_sent = ""
        best_sent_score = 0.0

        for sent in doc_sentences:
            s_raw = _tokenize(sent)
            s_toks = set(s_raw)
            s_stems = _expand_token_set(s_raw)
            if not s_toks:
                continue
            direct_overlap = len(feat_stem_set & s_stems) / max(1, len(feat_kw_set))
            exp_overlap = len(feat_exp_set & s_stems) / max(1, len(feat_kw_set))
            tri_sim = _cosine_counter(feat_trigrams, _char_trigrams(sent))
            local_score = (
                (0.48 * direct_overlap) + (0.22 * min(1.0, exp_overlap)) + (0.30 * tri_sim)
            )
            if local_score > best_sent_score:
                best_sent_score = local_score
                best_sent = sent

        # 3. Blend document-level keyword coverage and best matching sentence/claim evidence
        combined = min(1.0, (0.55 * kw_recall) + (0.45 * best_sent_score))
        if kw_recall >= 0.85 and best_sent_score >= 0.52:
            combined = max(combined, 0.80)

        # A scattered keyword match or contradictory constraint needs manual review.
        def numbers(text):
            return {
                x.replace(" ", "")
                for x in re.findall(
                    r"(?<!\w)\d+(?:\.\d+)?\s*(?:mm|cm|ms|khz|hz|gb|mb|rpm|kg|v|w|%)?",
                    text.lower().strip(),
                )
            }

        negation = r"\b(?:no|not|never|without|lacks?|excludes?)\b"
        if (
            best_sent_score < 0.45
            or not numbers(feature.text) <= numbers(best_sent)
            or bool(re.search(negation, feature.text, re.I))
            != bool(re.search(negation, best_sent, re.I))
        ):
            combined = min(combined, 0.57)
        return round(combined, 4), best_sent

    @classmethod
    def evaluate(
        cls,
        profile: InventionProfile,
        prior_art: List[PriorArtDocument],
        search_stats: Optional[Dict[str, Any]] = None,
    ) -> Tuple[NoveltyScoreBreakdown, List[FeatureMatch], List[PriorArtDocument]]:
        """Score invention against retrieved prior art and return (score, claim_chart, ranked_docs)."""
        features = profile.features
        unique = {}
        for doc in prior_art:
            key = doc.doc_id.strip().upper() or doc.url.strip()
            if key:
                if key not in unique or len(doc.full_text()) > len(unique[key].full_text()):
                    unique[key] = doc
        leads = [d for d in unique.values() if not d.full_text()]
        prior_art = [d for d in unique.values() if d.full_text()]
        if search_stats is not None:
            search_stats.update(scored_documents=len(prior_art), discovery_only=len(leads))
        if not prior_art or not features:
            chart = [
                FeatureMatch(f.feature_id, f.text, f.category, "unassessed", 0.0, origin=f.origin)
                for f in features
            ]
            return (
                NoveltyScoreBreakdown(
                    0,
                    0,
                    0,
                    cls._technical_specificity(profile),
                    0,
                    "Insufficient evidence",
                    0,
                    0,
                    0,
                ),
                chart,
                prior_art + leads,
            )

        idf = cls._compute_corpus_idf(prior_art)
        sections = {}

        # Matrix: feature_idx -> doc_idx -> (sim, excerpt)
        matrix: Dict[str, Dict[int, Tuple[float, str]]] = {f.feature_id: {} for f in features}
        doc_weighted_cov: Dict[int, float] = {}
        total_feat_weight = sum(f.weight for f in features) or 1.0

        for d_idx, doc in enumerate(prior_art):
            cov_sum = 0.0
            index = PassageIndex(doc)
            for offset, f in enumerate(features):
                count = d_idx * len(features) + offset
                total = len(features) * len(prior_art)
                if offset == 0 or count % max(1, total // 100) == 0:
                    progress(f"Comparing {f.feature_id} with {doc.doc_id}", count, total)
                sim, excerpt, section = index.match(f, idf)
                # Every nonzero contribution needs a passage strong enough to cite.
                if sim < 0.30:
                    sim, excerpt, section = 0.0, "", ""
                sections[f.feature_id, d_idx] = section
                matrix[f.feature_id][d_idx] = (sim, excerpt)
                cov_sum += f.weight * sim
            cov_ratio = min(1.0, cov_sum / total_feat_weight)
            doc_weighted_cov[d_idx] = cov_ratio
            doc.relevance_score = round(cov_ratio * doc.authority_score, 4)

        progress("Feature comparisons complete", total, total)
        progress("Calculating overlap and building the claim chart")
        # Build element-by-element claim chart
        claim_chart: List[FeatureMatch] = []
        novel_cnt = 0
        partial_cnt = 0
        disclosed_cnt = 0

        for f in features:
            best_d_idx = -1
            best_sim = 0.0
            best_excerpt = ""
            covering_cnt = 0

            for d_idx, (sim, excerpt) in matrix[f.feature_id].items():
                if sim >= 0.30:
                    covering_cnt += 1
                if sim > best_sim:
                    best_sim = sim
                    best_d_idx = d_idx
                    best_excerpt = excerpt

            if best_sim >= 0.72:
                status = "strong match"
                disclosed_cnt += 1
            elif best_sim >= 0.30:
                status = "partial"
                partial_cnt += 1
            else:
                status = "unmatched"
                novel_cnt += 1

            best_doc = prior_art[best_d_idx] if best_sim >= 0.30 else None
            claim_chart.append(
                FeatureMatch(
                    feature_id=f.feature_id,
                    feature_text=f.text,
                    category=f.category,
                    status=status,
                    similarity=best_sim,
                    best_doc_id=best_doc.doc_id if best_doc else None,
                    best_doc_title=best_doc.title if best_doc else None,
                    best_doc_url=best_doc.url if best_doc else None,
                    best_doc_type=best_doc.doc_type if best_doc else None,
                    matched_excerpt=best_excerpt if best_doc else "",
                    covering_docs_count=covering_cnt,
                    origin=f.origin,
                    matched_section=sections[f.feature_id, best_d_idx] if best_doc else "",
                )
            )

        # Greedily add complementary references. Duplicates cannot crowd out a
        # document covering a different feature. Neither metric resolves inventiveness.
        remaining = set(doc_weighted_cov)
        covered = {f.feature_id: 0.0 for f in features}

        def gain(i):
            return sum(
                f.weight * max(0, matrix[f.feature_id][i][0] - covered[f.feature_id])
                for f in features
            )

        for k in range(min(3, len(remaining))):
            idx = max(remaining, key=lambda i: (gain(i), prior_art[i].doc_id))
            if k == 0:
                killer_cov = doc_weighted_cov[idx]
                killer_id = prior_art[idx].doc_id
            remaining.remove(idx)
            for fid in covered:
                covered[fid] = max(covered[fid], matrix[fid][idx][0])
        combined_top3_cov = (
            sum(f.weight * covered[f.feature_id] for f in features) / total_feat_weight
        )
        relevant = [
            d for i, d in enumerate(prior_art) if any(row[i][0] >= 0.30 for row in matrix.values())
        ]
        distinct = {" ".join(_tokenize(d.full_text())) for d in relevant}
        limited = bool((search_stats or {}).get("google_patents_rate_limited"))
        enough = (
            len(distinct) >= 2 and any(d.doc_type == "patent" for d in relevant) and not limited
        )
        anticipation_safety = 100 * (1 - killer_cov)
        non_obviousness = 100 * (1 - combined_top3_cov)
        technical_specificity = cls._technical_specificity(profile)
        whitespace_score = 100 * novel_cnt / len(features)
        # A higher value means less overlap, never a probability of a grant.
        overall_score = round((anticipation_safety + non_obviousness) / 2, 1) if enough else 0.0

        breakdown = NoveltyScoreBreakdown(
            overall_score=overall_score,
            anticipation_safety=round(anticipation_safety, 1),
            non_obviousness=round(non_obviousness, 1),
            technical_specificity=round(technical_specificity, 1),
            whitespace_score=round(whitespace_score, 1),
            patentability_band=_band_for_score(overall_score)
            if enough
            else ("Patent search rate limited" if limited else "Insufficient relevant references"),
            evidence_status="screened" if enough else "insufficient",
            relevant_documents=len(distinct),
            novel_feature_count=novel_cnt,
            partial_feature_count=partial_cnt,
            disclosed_feature_count=disclosed_cnt,
            killer_reference_id=killer_id if relevant else None,
            killer_reference_coverage=killer_cov,
            combined_top3_coverage=combined_top3_cov,
        )

        ranked_docs = sorted(
            prior_art,
            key=lambda d: (d.relevance_score, 1 if d.doc_type == "patent" else 0),
            reverse=True,
        )
        return breakdown, claim_chart, ranked_docs + leads

    @staticmethod
    def _technical_specificity(profile: InventionProfile) -> float:
        text = f"{profile.summary} {profile.core_mechanism} {profile.technical_effect}"
        low = text.lower()
        concrete_cats = sum(
            1
            for f in profile.features
            if f.category
            in (
                "hardware_structure",
                "constraint_control",
                "material_composition",
                "technical_effect",
            )
        )
        has_numbers_units = len(
            re.findall(
                r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|hz|khz|mhz|ghz|gb|mb|kb|w|kw|v|mv|ma|mm|cm|nm|um|µm|n|kn|kg|c|k|rpm|psi|bar|db|deg|rad)\b",
                low,
            )
        )
        tech_verbs = len(
            re.findall(
                r"\b(feedback|threshold|interlock|compress|quantize|modulate|actuate|synthesize|calibrate|allocate|partition|cascade|hybrid|deterministic|bound|ceiling|sense|senses|align|alignment|follow|follows|drive|reduce|reduces|measure|damp|equalize|compensate|oppose|opposed)\b",
                low,
            )
        )

        score = 44.0
        score += min(20.0, len(profile.features) * 3.0)
        score += min(16.0, concrete_cats * 3.5)
        score += min(10.0, has_numbers_units * 3.0)
        score += min(10.0, tech_verbs * 2.0)
        return round(max(20.0, min(96.0, score)), 1)

    @staticmethod
    def project_boosted_score(
        base: NoveltyScoreBreakdown,
        verified_boosters: List[Any],
    ) -> Tuple[float, NoveltyScoreBreakdown]:
        """Suggestions alone never change the measured baseline."""
        return base.overall_score, base
