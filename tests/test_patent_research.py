"""Unit and integration tests for Project Robbie Patent & Novelty Research Engine."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from robbie.core.conversation.engine import ChatEngine
from robbie.core.tokenizer.char_tokenizer import CharTokenizer
from robbie.patent import (
    InventionDecomposer,
    NoveltyBooster,
    NoveltyScorer,
    PatentDossierStore,
    PatentResearchEngine,
    classify_domain_and_cpc,
    expand_patent_terms,
)
from robbie.research.patent_search import (
    ArxivSearchEngine,
    GitHubPriorArtEngine,
    GooglePatentsSearchEngine,
    OpenAlexSearchEngine,
    PriorArtDocument,
    UnifiedPatentSearchEngine,
)
from robbie.research.search import SearchResult, UnifiedSearchEngine


def test_cross_domain_cpc_classification_covers_everything():
    cases = [
        ("Neural transformer attention caching in GPU VRAM", "G06"),
        ("Solid-state lithium battery cathode electrolyte charging circuit", "H01M"),
        ("Articulated robotic gripper actuator with torque feedback and planetary gear", "B25J"),
        ("Wearable ECG diagnostic implant with polymer biosensor coating", "A61"),
        ("Photovoltaic solar microgrid inverter with thermal cooling valve", "Y02E"),
    ]
    for text, expected_prefix in cases:
        tags, cpcs = classify_domain_and_cpc(text)
        assert tags
        assert any(code.startswith(expected_prefix) for code in cpcs), f"{text} -> {cpcs}"

    expanded = expand_patent_terms({"battery", "drone", "caching"})
    assert "electrochemical" in expanded
    assert "uav" in expanded


def test_patent_mode_does_not_penalize_historical_prior_art():
    engine = UnifiedSearchEngine()
    old_patent = SearchResult(
        title="Neural Attention Cache System",
        url="https://patents.google.com/patent/US6012345A/en",
        snippet="Neural attention cache system storing quantized tensors.",
        source="web",
        published_date="1999",
        authority_score=1.8,
    )
    ranked = engine.rank_sources([old_patent], "neural attention cache", patent_mode=True)
    assert ranked[0].is_outdated is False


def test_google_patents_xhr_and_html_parsing():
    xhr_sample = {
        "results": {
            "total_num_results": 420,
            "cluster": [
                {
                    "result": [
                        {
                            "patent": {
                                "publication_number": "US11223344B2",
                                "title": "Adaptive <b>VRAM</b> Ceiling Controller",
                                "snippet": "Enforces dynamic memory limit prior to saturation.",
                                "filing_date": "2021-03-10",
                                "publication_date": "2024-01-15",
                                "assignee": "Example Labs",
                            }
                        }
                    ]
                }
            ],
        }
    }
    docs, total = GooglePatentsSearchEngine.parse_xhr_payload(xhr_sample)
    assert total == 420
    assert len(docs) == 1
    assert docs[0].doc_id == "US11223344B2"
    assert docs[0].title == "Adaptive VRAM Ceiling Controller"

    html_sample = """
    <html>
      <section itemprop="abstract">Abstract A system enforcing GPU ceiling thresholds.</section>
      <section itemprop="claims">
        <div class="claim-text">1. A controller enforcing a 4.8 GB memory ceiling on a GPU.</div>
      </section>
      <section itemprop="description">
        However, prior controllers suffer from sudden out-of-memory crashes under display load.
      </section>
      <span itemprop="Code">G06F9/50</span>
      <tr itemprop="backwardReferencesOrig"><span itemprop="publicationNumber">US9988776B1</span></tr>
    </html>
    """
    parsed = GooglePatentsSearchEngine.parse_patent_html(html_sample, doc_id="US11223344B2")
    assert "GPU ceiling thresholds" in parsed["abstract"]
    assert len(parsed["claims"]) == 1
    assert "G06F9/50" in parsed["cpc_codes"]
    assert any("suffer from" in lim.lower() for lim in parsed["limitations"])
    assert "US9988776B1" in parsed["citations_out"]


def test_npl_parsers_openalex_arxiv_github():
    oa_payload = {
        "meta": {"count": 12},
        "results": [
            {
                "id": "https://openalex.org/W123456",
                "title": "Closed-Loop Thermal Scheduling",
                "doi": "https://doi.org/10.1000/test",
                "publication_date": "2023-05-01",
                "cited_by_count": 19,
                "authorships": [{"author": {"display_name": "A. Researcher"}}],
                "abstract_inverted_index": {"Closed-loop": [0], "thermal": [1], "scheduling": [2], "prevents": [3], "throttling.": [4]},
            }
        ],
    }
    oa_docs, total = OpenAlexSearchEngine.parse_response(oa_payload)
    assert total == 12
    assert oa_docs[0].abstract == "Closed-loop thermal scheduling prevents throttling."

    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.00001v1</id>
        <published>2025-01-01T00:00:00Z</published>
        <title>Planetary Gear Torque Observer</title>
        <summary>However, existing gearboxes suffer from backlash oscillation.</summary>
        <author><name>Jane Doe</name></author>
      </entry>
    </feed>"""
    ax_docs = ArxivSearchEngine.parse_atom(arxiv_xml)
    assert len(ax_docs) == 1
    assert ax_docs[0].doc_id == "arxiv:2501.00001v1"
    assert len(ax_docs[0].limitations) == 1

    gh_docs, _ = GitHubPriorArtEngine.parse_response({
        "total_count": 1,
        "items": [{
            "full_name": "org/repo",
            "html_url": "https://github.com/org/repo",
            "description": "Open-source patent novelty engine",
            "topics": ["patent", "search"],
            "created_at": "2024-02-02T00:00:00Z",
            "owner": {"login": "org"},
            "stargazers_count": 50,
        }],
    })
    assert gh_docs[0].doc_id == "github:org/repo"


def test_workspace_decomposer_skips_sensitive_files(tmp_path):
    (tmp_path / "README.md").write_text(
        "Closed-loop hydraulic valve controller reducing pressure surge by 35% using dual piezoceramic sensors.",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("SECRET_KEY=topsecret_should_not_appear", encoding="utf-8")
    (tmp_path / "controller.py").write_text('"""Adaptive hydraulic feedback loop module."""\n', encoding="utf-8")

    profile = InventionDecomposer.from_workspace(tmp_path)
    assert "topsecret_should_not_appear" not in profile.summary
    assert len(profile.features) >= 1
    assert len(profile.search_queries) >= 1


def test_novelty_scorer_anticipation_vs_high_novelty():
    desc = (
        "A closed-loop GPU memory guard enforces a 4.8 GB allocator ceiling during FP16 mixed precision training, "
        "triggers 12-second thermal cooldown intervals every 100 steps, and executes 8-bit optimizer compression."
    )
    profile = InventionDecomposer.from_description(desc, title="Thermal VRAM Guard")

    # Case 1: Single killer patent discloses virtually everything -> low §102 safety
    killer_doc = PriorArtDocument(
        doc_id="US9999999B2",
        doc_type="patent",
        title="Closed-loop GPU memory guard with thermal cooldown and 8-bit optimizer compression",
        url="https://patents.google.com/patent/US9999999B2/en",
        abstract=desc,
        source="google_patents",
        claims=[desc],
        total_cluster_hits=50000,
    )
    low_score, low_chart, _ = NoveltyScorer.evaluate(profile, [killer_doc])

    # Case 2: Unrelated prior art cannot support a score
    unrelated_doc = PriorArtDocument(
        doc_id="US1111111B1",
        doc_type="patent",
        title="Agricultural Soil Moisture Drip Valve",
        url="https://patents.google.com/patent/US1111111B1/en",
        abstract="Crop irrigation.",
        body=["An irrigation drip valve using solar evaporation tubes for greenhouse crops."],
        source="google_patents",
        total_cluster_hits=50,
    )
    high_score, high_chart, _ = NoveltyScorer.evaluate(profile, [unrelated_doc])

    assert low_score.anticipation_safety < high_score.anticipation_safety
    assert high_score.evidence_status == "insufficient"
    assert low_score.killer_reference_coverage > 0.8
    assert low_score.killer_reference_id == "US9999999B2"
    assert high_score.novel_feature_count >= low_score.novel_feature_count
    assert len(low_chart) == len(profile.features)


def test_novelty_booster_verifies_collision_and_persists_dossier(tmp_path):
    db_path = tmp_path / "patents.db"
    store = PatentDossierStore(db_path=db_path)
    mock_search = MagicMock(spec=UnifiedPatentSearchEngine)
    mock_search.patents_engine = MagicMock()
    mock_search.openalex_engine = MagicMock()

    blocking_doc = PriorArtDocument(
        doc_id="US7777777B2",
        doc_type="patent",
        title="Smart Battery Charging Circuit",
        url="https://patents.google.com/patent/US7777777B2/en",
        abstract="Battery circuit.",
        claims=["A smart battery charging circuit adjusting current."],
        source="google_patents",
        limitations=["However, prior chargers suffer from severe thermal runaway when ambient temperature exceeds 45C."],
        total_cluster_hits=1000,
    )
    mock_search.search_multi_pass.return_value = (
        [blocking_doc],
        {"total_unique_docs": 1, "patents_found": 1, "papers_found": 0, "code_found": 0, "total_patent_cluster_hits": 1000, "total_paper_cluster_hits": 0},
    )
    # Verification searches return no results, so no points can be awarded
    mock_search.patents_engine.search.return_value = ([], 0)
    mock_search.openalex_engine.search.return_value = ([], 0)

    engine = PatentResearchEngine(search_engine=mock_search, store=store)
    report = engine.evaluate_project(
        description="Smart lithium battery charging circuit adjusting current dynamically.",
        title="Adaptive Battery Charger",
        depth="standard",
        auto_boost=True,
        verify_online=True,
    )

    assert report.boosted_score == report.score.overall_score
    assert report.boosters and all(not b.verified_safe and not b.projected_score_gain for b in report.boosters)
    assert len(report.draft_claims) >= 1
    assert "adjusting current" in report.to_markdown().lower()
    assert "unverified" in report.to_markdown().lower()

    listed = store.list_dossiers()
    assert len(listed) == 1
    assert listed[0]["dossier_id"] == report.dossier_id
    loaded = store.get_dossier(report.dossier_id)
    assert loaded["profile"]["title"] == "Adaptive Battery Charger"
    assert store.delete_dossier(report.dossier_id) is True


def test_chat_engine_patent_command_and_bridge(tmp_path):
    tok = CharTokenizer()
    tok.train(["User: Robbie: \nabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789?."])
    model = MagicMock()
    model.config.block_size = 256
    chat = ChatEngine(model, tok, device="cpu")

    mock_report = MagicMock()
    mock_report.to_markdown.return_value = "### Patentability & Novelty Research Report: Demo\n**Novelty Score:** **78.0 / 100**"

    with patch("robbie.patent.PatentResearchEngine.evaluate_project", return_value=mock_report) as mock_eval:
        reply = chat.respond("/patent Solid-state cryogenic quantum memory router reducing decoherence by 40%")
        assert "Patentability & Novelty Research Report" in reply
        mock_eval.assert_called_once()

        reply_nl = chat.respond("evaluate the patentability of an ultrasonic microfluidic blood filter")
        assert "78.0 / 100" in reply_nl
        assert mock_eval.call_count == 2

    # Verify editor/bridge.py patent dispatch works end-to-end with offline verify_online=False
    import editor.bridge as bridge

    with patch("robbie.patent.store.DEFAULT_PATENT_DB", tmp_path / "bridge_patents.db"):
        with patch("robbie.research.patent_search.UnifiedPatentSearchEngine.search_multi_pass", return_value=([], {"total_unique_docs": 0, "patents_found": 0, "papers_found": 0, "code_found": 0})):
            res = bridge.dispatch("patent", {
                "action": "evaluate",
                "title": "Bridge Test Invention",
                "description": "Closed-loop actuator controller with hard ceiling interlocks.",
                "verify_online": False,
            })
            assert res["profile"]["title"] == "Bridge Test Invention"
            assert res["boosted_score"] >= res["score"]["overall_score"]
            listed = bridge.dispatch("patent", {"action": "list"})
            assert len(listed["dossiers"]) == 1


def test_markdown_decomposer_and_mechanical_cpc():
    from robbie.patent.analyzer import InventionDecomposer

    md_desc = """**AIDL Rev 7 is a rover suspension cartridge that uses its load-bearing rails to sense alignment and control how smoothly the rover changes its diagonal wheel load.**
Rev 7's clearest engineering result is a **95.8% reduction in the 95th-percentile peak unwanted force** during simulation. summary.json[Simulation results](sandbox:/Z:/AIDL/rev7_study/results/summary.json)

### Components and mechanism

| Component | What it does |
| --- | --- |
| Two opposed cam tracks | Each track has a quadratic base profile with a **2.857 mm pitch** sinusoidal pattern. |
| Two roller followers and instrumented guide pins | A **6 mm-radius roller** follows each track and senses horizontal reaction force. |
| Spacing drive | Moves the two guides in opposite directions by **1.429 mm each** per step. |
"""
    profile = InventionDecomposer.from_description(md_desc, title="AIDL")
    assert any(c in profile.cpc_codes for c in ("F16H", "B60G", "F16C", "G01L"))
    assert "G06N" not in profile.cpc_codes[:3]
    joined_features = "\n".join(f.text for f in profile.features)
    assert "sandbox:/" not in joined_features
    assert "| Component |" not in joined_features
    assert "### Components" not in joined_features
    assert "**" not in joined_features
    assert all("aidl" not in q.lower() and "sandbox" not in q.lower() for q in profile.search_queries)
    assert any("cam" in q or "suspension" in q or "roller" in q for q in profile.search_queries)


def test_boost_existing_dossier_recovers_features_and_preserves_cached_patents(tmp_path):
    from robbie.patent.engine import PatentResearchEngine
    from robbie.patent.store import PatentDossierStore
    from robbie.research.patent_search import PriorArtDocument, UnifiedPatentSearchEngine

    class _NoNetEngine:
        def search(self, *args, **kwargs):
            return [], 0

    class StubSearch(UnifiedPatentSearchEngine):
        def __init__(self):
            super().__init__()
            self.patents_engine = _NoNetEngine()
            self.openalex_engine = _NoNetEngine()

        def search_multi_pass(self, queries, cpc_codes=None, depth="deep", timeout=8.0, include_citation_snowball=True):
            # Simulate Google Patents temporarily returning 0 while OpenAlex returns a mechanical suspension paper
            paper = PriorArtDocument(
                doc_id="openalex:W999001",
                doc_type="paper",
                title="Cam-actuated suspension mechanisms for planetary rovers",
                url="https://openalex.org/W999001",
                abstract="A rover suspension uses cam tracks and roller followers to equalize wheel load.",
                source="openalex",
                limitations=["Static cam tracks lack differential reaction-force cancellation."],
                authority_score=1.65,
            )
            return [paper], {
                "queries_executed": list(queries[:2]),
                "total_unique_docs": 1,
                "patents_found": 0,
                "papers_found": 1,
                "code_found": 0,
                "total_patent_cluster_hits": 0,
                "total_paper_cluster_hits": 42,
                "google_patents_rate_limited": True,
                "depth": depth,
            }

    store = PatentDossierStore(db_path=tmp_path / "patents.db")
    legacy_dossier = {
        "dossier_id": "pat_legacy_123",
        "profile": {
            "title": "AIDL",
            "summary": "**AIDL Rev 7 is a rover suspension cartridge with load-bearing rails. ### Components and mechanism",
            "domain_tags": ["Computing, AI, Software & Physics"],
            "cpc_codes": ["G06F", "G06N"],
            "features": [],
            "search_queries": ["aidl rev"],
            "source_path": None,
            "fingerprint": "legacy123",
        },
        "score": {"overall_score": 88.6},
        "claim_chart": [
            {"feature_id": "F1", "feature_text": "### Components and mechanism", "similarity": 0.56},
            {"feature_id": "F2", "feature_text": "Two opposed cam tracks with quadratic base and sinusoidal pattern.", "similarity": 0.2},
            {"feature_id": "F3", "feature_text": "Two roller followers and instrumented guide pins sensing reaction force.", "similarity": 0.25},
        ],
        "prior_art": [
            {
                "doc_id": "US1234567B2",
                "doc_type": "patent",
                "title": "Wheeled vehicle suspension guide linkage",
                "url": "https://patents.google.com/patent/US1234567B2/en",
                "abstract": "Vehicle suspension cartridge using guide rails and roller followers.",
                "source": "google_patents",
                "authority_score": 2.0,
            }
        ],
        "search_stats": {"depth": "deep"},
    }
    store.save_dossier(legacy_dossier)

    engine = PatentResearchEngine(search_engine=StubSearch(), store=store)
    updated = engine.boost_existing_dossier("pat_legacy_123", verify_online=True, re_research=True)
    assert "### Components" not in " ".join(f["feature_text"] for f in updated["claim_chart"])
    assert any("cam" in f["feature_text"].lower() for f in updated["claim_chart"])
    assert any(d["doc_id"] == "US1234567B2" for d in updated["prior_art"])
    assert any(d["doc_id"] == "openalex:W999001" for d in updated["prior_art"])
    assert any(c in updated["profile"]["cpc_codes"] for c in ("F16H", "B60G", "F16C", "G01L"))
    assert updated["boosted_score"] == updated["score"]["overall_score"]
    assert all(b["projected_score_gain"] == 0 for b in updated["boosters"])
    assert all("aidl" not in b["verification_query"].lower() for b in updated["boosters"])

def _reference(key, text):
    return PriorArtDocument(key, "patent", "Valve", "https://example.org/" + key, "", claims=[text])


def test_missing_duplicate_and_conflicting_evidence():
    text = "Optical valve controller limits hydraulic pressure at 50 bar"
    profile = InventionDecomposer.from_description(text)
    for docs in ([], [_reference("A", text), _reference("B", text)]):
        score, _, _ = NoveltyScorer.evaluate(profile, docs)
        assert score.evidence_status == "insufficient"
        assert score.overall_score == 0
    for conflict in (text.replace("50", "80"), text.replace("limits", "does not limit")):
        _, rows, _ = NoveltyScorer.evaluate(profile, [_reference("C", conflict)])
        assert rows[0].status == "partial"
    doc = _reference("D", "Hydraulic actuator")
    doc.claims = ["Different mechanism"] * 12 + [text]
    _, rows, _ = NoveltyScorer.evaluate(profile, [doc])
    assert rows[0].status == "strong match"
    assert rows[0].matched_excerpt == text


def test_revision_changes_only_with_fresh_evidence(tmp_path):
    original = "Hydraulic valve regulates pressure using spring feedback"
    revision = "Hydraulic valve regulates pressure using optical feedback"
    docs = [_reference("A", original), _reference("B", "Hydraulic valve pressure via optical sensors")]
    search = MagicMock()
    search.search_multi_pass.return_value = (docs, {"depth": "deep"})
    search.patents_engine.search.return_value = ([], 0)
    search.openalex_engine.search.return_value = ([], 0)
    engine = PatentResearchEngine(search_engine=search, store=PatentDossierStore(tmp_path / "test.db"))
    report = engine.evaluate_project(description=original, auto_boost=False)
    def compare(text, **kwargs):
        return engine.boost_existing_dossier(report.dossier_id, feature_id="F1", revision=text, **kwargs)
    assert compare(original)["comparison"]["delta"] == 0
    assert compare(revision, verify_online=False)["comparison"]["delta"] is None
    assert compare(original + " imaginary hyperflux")["comparison"]["delta"] is None
    result = compare(revision)
    assert result["comparison"]["delta"] > 0
    assert result["comparison"]["match"]["best_doc_id"]
    assert result["profile"]["features"][0]["text"] == original
    search.search_multi_pass.return_value = ([_reference("C", revision)], {})
    result = compare(revision)
    assert result["comparison"]["delta"] == 0
    assert result["comparison"]["match"]["best_doc_id"] == "C"
    assert len(result["prior_art"]) == 3
    search.search_multi_pass.return_value = (docs, {"google_patents_rate_limited": True})
    assert compare(revision)["comparison"]["delta"] is None

def test_revision_can_lower_distance_to_zero(tmp_path):
    text = "Hydraulic valve regulates pressure using optical feedback"
    known = "Hydraulic valve regulates pressure using spring feedback"
    docs = [_reference("A", known), _reference("B", "Hydraulic valve pressure via optical sensors")]
    search = MagicMock()
    search.search_multi_pass.return_value = (docs, {})
    search.patents_engine.search.return_value = ([], 0)
    search.openalex_engine.search.return_value = ([], 0)
    engine = PatentResearchEngine(search_engine=search, store=PatentDossierStore(tmp_path / "drop.db"))
    report = engine.evaluate_project(description=text, auto_boost=False)
    compared = engine.boost_existing_dossier(report.dossier_id, feature_id="F1", revision=known)
    assert compared["comparison"]["delta"] < 0
    assert compared["boosted_score"] == 0
    assert "Revision of F1" in compared["markdown"]


def test_collision_is_traceable_and_never_awarded_points(tmp_path):
    from robbie.patent.booster import DIFFERENTIATION_STRATEGIES
    claim = next(s["claim_tpl"] for s in DIFFERENTIATION_STRATEGIES if s["key"] == "closed_loop_telemetry")
    text = "Battery charging circuit regulates thermal power"
    search = MagicMock()
    search.search_multi_pass.return_value = ([_reference("A", text)], {})
    search.patents_engine.search.return_value = ([_reference("X", claim)], 1)
    search.openalex_engine.search.return_value = ([], 0)
    engine = PatentResearchEngine(search_engine=search, store=PatentDossierStore(tmp_path / "collision.db"))
    report = engine.evaluate_project(description=text, auto_boost=True, verify_online=True)
    pivot = next(b for b in report.boosters if b.draft_claim_limitation == claim)
    assert pivot.verification_status == "Potential collision"
    assert pivot.evidence[0]["doc_id"] == "X"
    assert pivot.evidence[0]["excerpt"] == claim
    assert not pivot.verified_safe and not pivot.projected_score_gain
