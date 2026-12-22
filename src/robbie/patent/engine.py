"""Top-level PatentResearchEngine orchestrating extreme patentability evaluation and boosting."""

import html
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from robbie.utils.progress import progress
from robbie.patent.analyzer import (
    AtomicFeature,
    InventionDecomposer,
    InventionProfile,
    _extract_keywords,
    _extract_query_terms,
)
from robbie.patent.booster import BoosterPivot, NoveltyBooster
from robbie.patent.scorer import FeatureMatch, NoveltyScoreBreakdown, NoveltyScorer
from robbie.patent.store import PatentDossierStore
from robbie.patent.taxonomy import expand_patent_terms
from robbie.research.patent_search import PriorArtDocument, UnifiedPatentSearchEngine

PATENT_DISCLAIMER = (
    "Text distance is 100 minus the mean of closest and combined overlap percentages. It does not establish novelty, inventive step or filing-date eligibility. "
    "Not formal legal advice or a substitute for a registered patent attorney/agent."
)


@dataclass
class PatentEvaluationReport:
    """Complete patentability dossier, claim chart, novelty score, and design suggestions."""

    dossier_id: str
    profile: InventionProfile
    score: NoveltyScoreBreakdown
    claim_chart: List[FeatureMatch]
    prior_art: List[PriorArtDocument]
    search_stats: Dict[str, Any]
    boosters: List[BoosterPivot] = field(default_factory=list)
    boosted_score: float = 0.0
    projected_breakdown: Optional[NoveltyScoreBreakdown] = None
    draft_claims: List[str] = field(default_factory=list)
    latency_sec: float = 0.0
    disclaimer: str = PATENT_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dossier_id": self.dossier_id,
            "evidence_version": 2,
            "profile": self.profile.to_dict(),
            "score": self.score.to_dict(),
            "claim_chart": [m.to_dict() for m in self.claim_chart],
            "prior_art": [d.to_dict() for d in self.prior_art],
            "search_stats": self.search_stats,
            "boosters": [b.to_dict() for b in self.boosters],
            "boosted_score": round(self.boosted_score, 1)
            if self.projected_breakdown
            else self.score.overall_score,
            "projected_breakdown": self.projected_breakdown.to_dict()
            if self.projected_breakdown
            else self.score.to_dict(),
            "draft_claims": list(self.draft_claims),
            "latency_sec": round(self.latency_sec, 2),
            "disclaimer": self.disclaimer,
        }

    def to_markdown(self) -> str:
        s = self.score
        value = (
            f"{s.overall_score:.1f} / 100"
            if s.evidence_status == "screened"
            else "Insufficient evidence"
        )
        lines = [
            f"### Patentability & Novelty Research Report: {self.profile.title}",
            f"**Dossier ID:** `{self.dossier_id}` | **Domains:** {', '.join(self.profile.domain_tags)} | **CPC Classes:** `{', '.join(self.profile.cpc_codes)}`",
            f"**Text distance:** **{value}** (*{s.patentability_band}*)",
        ]
        lines.extend(
            f"- Extraction warning: {warning}" for warning in self.profile.document_warnings
        )
        lines.extend(
            [
                f"Compared {self.search_stats.get('scored_documents', 0)} sources with claims or body text. "
                f"Excluded {self.search_stats.get('discovery_only', 0)} search-only results from scoring.",
                f"*{self.search_stats.get('total_unique_docs', len(self.prior_art))} prior-art items consulted "
                f"({self.search_stats.get('patents_found', 0)} patents, {self.search_stats.get('papers_found', 0)} papers, "
                f"{self.search_stats.get('code_found', 0)} code repos) in {self.latency_sec:.2f}s*\n",
                "#### 1. Retrieved text overlap",
                f"- Closest reference: {s.killer_reference_id or 'None'} ({s.killer_reference_coverage:.1%})",
                f"- Combined coverage of up to three references: {s.combined_top3_coverage:.1%}",
                f"- Distinct relevant texts: {s.relevant_documents}",
                "#### 2. Element-by-Element Claim Chart",
            ]
        )

        for fm in self.claim_chart:
            tag = {"novel": "UNMATCHED", "partial": "PARTIAL", "disclosed": "DISCLOSED"}.get(
                fm.status, fm.status.upper()
            )
            ref = (
                f" -> Closest: [{fm.best_doc_id}]({fm.best_doc_url}) ({fm.similarity * 100:.0f}% match)"
                if fm.best_doc_id
                else ""
            )
            lines.append(f"- **[{fm.feature_id}] [{tag}]** {fm.feature_text}{ref}")
            if fm.origin:
                lines.append(f"  - Input: {fm.origin}")
            if fm.matched_excerpt:
                lines.append(f"  - Matched {fm.matched_section}: {fm.matched_excerpt}")

        if self.boosters:
            lines.append("\n#### 3. Design hypotheses for review")
            for b in self.boosters:
                badge = b.verification_status
                lines.append(f"- **[{b.pivot_id}] {b.title}** — *{badge}*")
                lines.append(
                    f"  - *Matched passage ({b.source_citation}):* {b.prior_art_limitation}"
                )
                for match in b.evidence:
                    lines.append(f"  - [{match['doc_id']}]({match['url']}): {match['excerpt']}")
                lines.append(f"  - *Proposed change:* {b.proposed_modification}")

        if self.draft_claims:
            lines.append("\n#### 4. Original features")
            for cl in self.draft_claims:
                lines.append(f"- {cl}")

        if self.prior_art:
            lines.append("\n#### 5. Top Prior-Art References")
            for idx, doc in enumerate(self.prior_art[:10], 1):
                date_str = f", {doc.publication_date}" if doc.publication_date else ""
                lines.append(
                    f"[{idx}] **{doc.doc_id}** ({doc.doc_type}{date_str}, rel={doc.relevance_score:.2f}) — [{doc.title}]({doc.url})"
                )

        lines.append(f"\n> *{self.disclaimer}*")
        return "\n".join(lines)

    def to_html(self) -> str:
        s = self.score
        value = (
            f"{s.overall_score:.1f}/100"
            if s.evidence_status == "screened"
            else "Insufficient evidence"
        )
        title = html.escape(self.profile.title)
        domains = html.escape(", ".join(self.profile.domain_tags))
        cpcs = html.escape(", ".join(self.profile.cpc_codes))
        chart_rows = []
        for fm in self.claim_chart:
            badge_cls = f"badge-{fm.status}"
            ref_html = (
                f'<a href="{html.escape(fm.best_doc_url or "#")}" target="_blank" rel="noopener noreferrer">'
                f"{html.escape(fm.best_doc_id or '')}</a> ({fm.similarity * 100:.0f}%)"
                if fm.best_doc_id
                else "No matching passage"
            )
            chart_rows.append(
                f"<tr><td><strong>{html.escape(fm.feature_id)}</strong></td>"
                f"<td>{html.escape(fm.feature_text)}<br>{html.escape(fm.origin)}</td>"
                f'<td><span class="patent-status-badge {badge_cls}">{html.escape(fm.status.upper())}</span></td>'
                f"<td>{ref_html}<br>{html.escape(fm.matched_section)} {html.escape(fm.matched_excerpt)}</td></tr>"
            )
        return (
            f'<article class="robbie-patent-report">'
            f"<h2>{title}</h2>"
            f"<p><strong>Domains:</strong> {domains} &bull; <strong>CPC:</strong> <code>{cpcs}</code></p>"
            f"<p><strong>Text distance:</strong> {value} ({html.escape(s.patentability_band)})</p>"
            f"<table><thead><tr><th>ID</th><th>Feature</th><th>Status</th><th>Closest Prior Art</th></tr></thead>"
            f"<tbody>{''.join(chart_rows)}</tbody></table>"
            f'<p class="patent-disclaimer">{html.escape(self.disclaimer)}</p>'
            f"</article>"
        )


class PatentResearchEngine:
    """Coordinates universal domain decomposition, deep prior-art search, scoring, and boosting."""

    def __init__(
        self,
        search_engine: Optional[UnifiedPatentSearchEngine] = None,
        store: Optional[PatentDossierStore] = None,
    ):
        self.search_engine = search_engine or UnifiedPatentSearchEngine()
        self.store = store or PatentDossierStore()
        self.booster = NoveltyBooster(search_engine=self.search_engine)

    def evaluate_project(
        self,
        description: Optional[str] = None,
        workspace_path: Optional[str | Path] = None,
        title: Optional[str] = None,
        domain_hint: Optional[str] = None,
        depth: str = "deep",
        auto_boost: bool = True,
        verify_online: bool = True,
        timeout: float = 8.0,
    ) -> PatentEvaluationReport:
        t0 = time.time()

        progress("Preparing invention analysis")
        if workspace_path:
            profile = InventionDecomposer.from_workspace(
                workspace_path, title=title, domain_hint=domain_hint, description=description or ""
            )
        elif description and description.strip():
            profile = InventionDecomposer.from_description(
                description, title=title, domain_hint=domain_hint
            )
        else:
            raise ValueError("Provide either a project description or a workspace_path.")

        prior_art, search_stats = self.search_engine.search_multi_pass(
            queries=profile.search_queries,
            cpc_codes=profile.cpc_codes,
            depth=depth,
            timeout=timeout,
            include_citation_snowball=(depth == "extreme"),
        )
        self.store.cache_documents(prior_art)

        progress("Preparing the original feature comparison")
        score, claim_chart, ranked_docs = NoveltyScorer.evaluate(
            profile=profile, prior_art=prior_art, search_stats=search_stats
        )

        boosters: List[BoosterPivot] = []
        boosted_score = score.overall_score
        projected_breakdown = score
        draft_claims: List[str] = []

        if auto_boost:
            boosters, draft_claims = self.booster.generate_and_verify_boosters(
                profile=profile,
                score=score,
                claim_chart=claim_chart,
                prior_art=ranked_docs,
                max_boosters=4,
                verify_online=verify_online,
                timeout=timeout,
            )
            boosted_score, projected_breakdown = NoveltyScorer.project_boosted_score(
                score, boosters
            )

        dossier_id = f"pat_{profile.fingerprint}_{int(time.time())}"
        report = PatentEvaluationReport(
            dossier_id=dossier_id,
            profile=profile,
            score=score,
            claim_chart=claim_chart,
            prior_art=ranked_docs,
            search_stats=search_stats,
            boosters=boosters,
            boosted_score=boosted_score,
            projected_breakdown=projected_breakdown,
            draft_claims=draft_claims,
            latency_sec=time.time() - t0,
        )
        progress("Saving the patent report")
        self.store.save_dossier(report.to_dict())
        return report

    def boost_existing_dossier(
        self,
        dossier_id: str,
        verify_online: bool = True,
        timeout: float = 8.0,
        re_research: bool = True,
        feature_id: str = "",
        revision: str = "",
    ) -> Dict[str, Any]:
        """Re-run prior-art research, re-scoring, and design comparisons on a saved dossier."""
        t0 = time.time()
        progress("Loading saved evidence")
        existing = self.store.get_dossier(dossier_id)
        if not existing:
            raise KeyError(f"Patent dossier not found: {dossier_id}")

        prof_dict = existing["profile"]
        if prof_dict.get("source_path") and existing.get("evidence_version") != 2:
            raise ValueError(
                "Start a new evaluation with the original files. This older dossier only saved snippets."
            )
        raw_desc = str(prof_dict.get("summary") or "").strip()
        # Recover full invention details from saved claim_chart rows if earlier version truncated summary
        missing_tails: List[str] = []
        raw_lower = raw_desc.lower()
        for row in existing.get("claim_chart", []) or []:
            ft = str(row.get("feature_text") or "").strip()
            if len(ft) >= 18 and ft[:40].lower() not in raw_lower:
                missing_tails.append(ft)
        full_description = f"{raw_desc}\n" + "\n".join(missing_tails) if missing_tails else raw_desc

        profile = InventionDecomposer.from_description(
            full_description,
            title=prof_dict["title"],
            domain_hint=None,
            source_path=prof_dict.get("source_path"),
        )

        # Keep feature IDs and weights stable across revisions of current-format reports.
        if existing.get("score", {}).get("evidence_status") and prof_dict.get("features"):
            profile = InventionProfile(
                **{**prof_dict, "features": [AtomicFeature(**row) for row in prof_dict["features"]]}
            )
        revised = None
        revision = revision.strip()
        if revision:
            original = next((f for f in profile.features if f.feature_id == feature_id), None)
            if not original:
                raise ValueError("Select a feature from the current claim chart.")
            terms = _extract_query_terms(revision)
            shared = set(terms) & set(_extract_query_terms(original.text))
            if not shared or len(terms) < 3:
                raise ValueError(
                    "Describe the revised mechanism and keep its original technical context."
                )
            keywords = _extract_keywords(revision)
            updated = replace(
                original,
                text=revision,
                keywords=keywords[:12],
                expanded_keywords=sorted(expand_patent_terms(set(keywords)))[:24],
            )
            if revision == original.text:
                updated = original
            else:
                updated.origin = "User revision"
            revised = replace(
                profile, features=[updated if f is original else f for f in profile.features]
            )

        prior_art = [PriorArtDocument.from_dict(d) for d in existing.get("prior_art", [])]
        search_stats = dict(existing.get("search_stats") or {})
        revision_docs = []
        revision_stats = {}
        if verify_online and re_research:

            def search(queries):
                return self.search_engine.search_multi_pass(
                    queries=queries,
                    cpc_codes=profile.cpc_codes,
                    depth=str(search_stats.get("depth") or "deep"),
                    timeout=timeout,
                    include_citation_snowball=False,
                )

            fresh, search_stats = search(profile.search_queries)
            prior_art.extend(fresh)
            if revised:
                new_terms = [t for t in terms if t not in shared]
                queries = [" ".join((sorted(shared)[:2] + new_terms[:4])), " ".join(terms[:6])]
                revision_docs, revision_stats = search(queries)
                prior_art.extend(revision_docs)
            self.store.cache_documents(fresh + revision_docs)

        progress("Preparing the original feature comparison")
        score, claim_chart, ranked_docs = NoveltyScorer.evaluate(
            profile=profile, prior_art=prior_art, search_stats=search_stats
        )
        boosters, draft_claims = self.booster.generate_and_verify_boosters(
            profile=profile,
            score=score,
            claim_chart=claim_chart,
            prior_art=ranked_docs,
            max_boosters=5,
            verify_online=verify_online,
            timeout=timeout,
        )
        boosted_score, projected_breakdown = NoveltyScorer.project_boosted_score(score, boosters)

        search_stats.update(
            total_unique_docs=len(ranked_docs),
            patents_found=sum(d.doc_type == "patent" for d in ranked_docs),
            papers_found=sum(d.doc_type in ("paper", "preprint") for d in ranked_docs),
            code_found=sum(d.doc_type == "code" for d in ranked_docs),
        )
        existing.pop("comparison", None)
        if revised:
            progress("Checking the revised feature")
            candidate, rows, _ = NoveltyScorer.evaluate(revised, [replace(d) for d in ranked_docs])
            match = next(row for row in rows if row.feature_id == feature_id)
            baseline = next(row for row in claim_chart if row.feature_id == feature_id)
            # Require fresh supporting context for the changed feature itself.
            _, fresh_rows, _ = NoveltyScorer.evaluate(
                replace(revised, features=[updated]),
                [d for d in revision_docs if d.doc_type == "patent"],
            )
            reason = ""
            if revision_stats.get("google_patents_rate_limited") or search_stats.get(
                "google_patents_rate_limited"
            ):
                reason = "Patent search was rate limited."
            elif not (score.evidence_status == candidate.evidence_status == "screened"):
                reason = "Each version needs two distinct relevant texts, including a patent."
            elif not baseline.best_doc_id:
                reason = "No relevant passage found for the original feature."
            elif not fresh_rows[0].best_doc_id:
                reason = "No fresh patent passage matched the revised feature."
            # Suppress apparent gains from reordering, padding, or losing context.
            support = []
            if candidate.overall_score > score.overall_score:
                added = set(terms) - shared
                for doc in revision_docs:
                    if doc.doc_type != "patent":
                        continue
                    _, passages, _ = NoveltyScorer.evaluate(
                        replace(revised, features=[updated]), [doc]
                    )
                    passage = passages[0]
                    evidence_terms = set(_extract_query_terms(passage.matched_excerpt))
                    if (
                        passage.best_doc_id
                        and added
                        and added <= evidence_terms
                        and shared & evidence_terms
                    ):
                        support.append(passage.to_dict())
                if not reason and (len(shared) < 2 or not support):
                    reason = "Too little shared context or no fresh patent passage supporting the added terms."
            valid = not reason
            if valid:
                projected_breakdown = candidate
                boosted_score = candidate.overall_score
            existing["comparison"] = {
                "reason": reason,
                "status": "compared" if valid else "insufficient",
                "feature_id": feature_id,
                "revision": revision,
                "match": match.to_dict(),
                "search_stats": revision_stats,
                "support": support,
                "delta": round(boosted_score - score.overall_score, 1) if valid else None,
            }
        refreshed = PatentEvaluationReport(
            dossier_id,
            profile,
            score,
            claim_chart,
            ranked_docs,
            search_stats,
            boosters,
            boosted_score,
            projected_breakdown,
            draft_claims,
            time.time() - t0,
        )
        existing.update(refreshed.to_dict())
        existing["markdown"] = refreshed.to_markdown()
        if revised:
            delta = existing["comparison"]["delta"]
            change = f"{delta:+.1f} points" if delta is not None else reason
            existing["markdown"] += f"\n\n#### Revision of {feature_id} ({change})\n{revision}\n"
            if match.best_doc_id:
                existing["markdown"] += (
                    f"\nClosest passage ({match.best_doc_id}): {match.matched_excerpt}"
                )
            for item in support:
                existing["markdown"] += (
                    f"\nChanged terms ({item['best_doc_id']}): {item['matched_excerpt']}"
                )
        progress("Saving the patent report")
        self.store.save_dossier(existing)
        return existing
