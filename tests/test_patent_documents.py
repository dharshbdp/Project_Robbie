"""Offline document-to-passage scoring tests."""

from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from robbie.patent import (
    InventionDecomposer,
    NoveltyScorer,
    PatentDossierStore,
    PatentResearchEngine,
)
from robbie.research.patent_search import (
    ArxivSearchEngine,
    GooglePatentsSearchEngine,
    PriorArtDocument,
)

MECHANISM = "Differential optical encoder compensates torsional shaft drift"
OTHER = "Hydraulic valve regulates pressure using spring feedback"


def pdf(path, texts):
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=620, height=780)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 11 Tf 10 730 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


def test_pdf_and_word_full_pipeline(tmp_path):
    path = tmp_path / "design.pdf"
    pdf(path, [OTHER, "", MECHANISM])
    word = tmp_path / "claims.docx"
    with ZipFile(word, "w") as z:
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="urn:test"><w:tbl><w:tr><w:tc>'
            "<w:p><w:r><w:t>Piezoelectric clamp isolates transverse vibration</w:t></w:r></w:p>"
            "</w:tc></w:tr></w:tbl></w:document>",
        )
    search = MagicMock()
    docs = [
        PriorArtDocument(
            "A", "patent", "", "https://example.org/a", OTHER, body=["Background detail", MECHANISM]
        ),
        PriorArtDocument("B", "patent", "", "https://example.org/b", "", claims=[OTHER]),
        PriorArtDocument(
            "C",
            "paper",
            "",
            "https://example.org/c",
            "Piezoelectric clamp isolates transverse vibration",
        ),
    ]
    search.search_multi_pass.return_value = (docs, {})
    engine = PatentResearchEngine(search, PatentDossierStore(tmp_path / "reports.db"))
    report = engine.evaluate_project(
        workspace_path=f"{path}|{word}", description="A short general summary", auto_boost=False
    )
    assert report.score.evidence_status == "screened"
    assert report.search_stats["scored_documents"] == 2
    assert report.search_stats["discovery_only"] == 1
    assert "design.pdf, page 2" in report.profile.document_warnings[0]
    rows = report.claim_chart
    assert rows[1].origin == "design.pdf, page 3"
    assert rows[1].matched_section == "description paragraph 2"
    assert rows[1].matched_excerpt == MECHANISM
    assert rows[2].origin == "claims.docx, paragraph 1"
    assert not rows[2].best_doc_id
    assert "design.pdf, page 3" in report.to_markdown()
    assert "description paragraph 2" in report.to_html()
    saved = engine.boost_existing_dossier(report.dossier_id, verify_online=False)
    assert saved["claim_chart"][1] == rows[1].to_dict()
    assert saved["score"] == report.score.to_dict()


def test_late_claim_and_nested_description(tmp_path):
    path = tmp_path / "technical.md"
    path.write_text(
        "\n".join(f"Pressure transducer assembly variant {i} with housing" for i in range(64))
        + "\n"
        + MECHANISM,
        encoding="utf-8",
    )
    profile = InventionDecomposer.from_workspace(path)
    html = (
        '<section class="main" itemprop="claims">'
        + "".join(
            f'<div class="claim"><div class="claim-text">{i}. {OTHER}</div></div>'
            for i in range(1, 21)
        )
        + f'<div class="claim"><div class="claim-text">21. <span>{MECHANISM}</span></div></div></section>'
    )
    html += '<section itemprop="description"><div>First detailed paragraph.</div><div>Second <b>technical</b> paragraph.</div></section>'
    doc = PriorArtDocument("PT", "patent", "Patent", "https://patents.google.com/patent/PT/en", "")
    with patch("urllib.request.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = html.encode()
        GooglePatentsSearchEngine().fetch_patent_details(doc)
    assert doc.body[-1] == "Second technical paragraph."
    assert len(doc.claims) == 21
    _, rows, _ = NoveltyScorer.evaluate(profile, [doc])
    assert rows[-1].matched_section == "claim 21"
    assert rows[-1].origin == "technical.md, line 65"


def test_abstract_cannot_influence_score():
    profile = InventionDecomposer.from_description(MECHANISM)
    docs = [PriorArtDocument(k, "patent", MECHANISM, "", MECHANISM) for k in ("A", "B")]
    score, rows, _ = NoveltyScorer.evaluate(profile, docs)
    assert score.evidence_status == "insufficient"
    assert rows[0].status == "unassessed"
    docs[0].body = [OTHER]
    _, rows, _ = NoveltyScorer.evaluate(profile, docs)
    assert not rows[0].best_doc_id


def test_article_body_only():
    paper = PriorArtDocument("arxiv:2501.00001", "preprint", "", "", OTHER)
    with patch("urllib.request.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = (
            f"<article><p>{OTHER}</p><section><p>{MECHANISM}</p></section></article>".encode()
        )
        ArxivSearchEngine.fetch_article(paper, 1)
    assert paper.body == [MECHANISM]


def test_unreadable_document_stops_evaluation(tmp_path):
    path = tmp_path / "scan.pdf"
    pdf(path, [""])
    with pytest.raises(ValueError, match="OCR"):
        InventionDecomposer.from_workspace(path)


def test_openalex_fulltext_excludes_abstract_and_references():
    from robbie.research.patent_search import OpenAlexSearchEngine

    docs, _ = OpenAlexSearchEngine.parse_response(
        {"results": [{"title": "Example", "ids": {"pmcid": "https://example.org/PMC1234/"}}]}
    )
    with patch("urllib.request.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = (
            f"<article><front><abstract><p>{OTHER}</p></abstract></front>"
            f"<body><sec><p>{MECHANISM}</p></sec></body><back><p>{OTHER}</p></back></article>".encode()
        )
        OpenAlexSearchEngine.fetch_article(docs[0], 1)
    assert docs[0].body == [MECHANISM]


def test_prior_art_table_is_not_a_feature(tmp_path):
    path = tmp_path / "disclosure.md"
    path.write_text(f"## Prior Art\n{OTHER}\n## Detailed Description\n{MECHANISM}", encoding="utf8")
    profile = InventionDecomposer.from_workspace(path)
    assert [f.text for f in profile.features] == [MECHANISM]
