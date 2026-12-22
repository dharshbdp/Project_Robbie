"""Regression tests for Chat & Research stability fixes."""

from unittest.mock import MagicMock

from robbie.core.conversation.engine import ChatEngine
from robbie.core.tokenizer.char_tokenizer import CharTokenizer
from robbie.research.assistant import ResearchAssistant
from robbie.research.search import SearchResult, UnifiedSearchEngine, parse_result_date


def _make_chat():
    tok = CharTokenizer()
    tok.train(["User: Robbie: \nabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789?.,!/-"])
    model = MagicMock()
    model.config.block_size = 256
    return ChatEngine(model, tok, device="cpu")


def test_decline_pending_search_with_new_instruction_executes_followup():
    chat = _make_chat()
    chat.pending_search_query = "something unknown"

    reply = chat.respond("No, just tell me what can you do")
    assert chat.pending_search_query is None
    assert "Understood!" not in reply
    assert "Patentability" in reply or "/patent" in reply
    assert "Python is a high-level" not in reply


def test_robbie_ping_never_offers_internet_search():
    chat = _make_chat()
    chat.model.generate.return_value = MagicMock()
    chat.tokenizer.decode = MagicMock(return_value="")

    reply = chat.respond("robbie")
    assert chat.pending_search_query is None
    assert "Should I look it up on the internet" not in reply
    assert "Robbie" in reply


def test_capability_query_never_leaks_python_definition():
    chat = _make_chat()
    chat.respond("Hello Robbie")
    reply = chat.respond("what can you do")
    assert "/patent" in reply
    assert "Web Research" in reply
    assert "Python is a high-level" not in reply


def test_patent_conceptual_questions_stay_on_local_model_without_history():
    chat = _make_chat()
    chat.context.add_user_message("Hello Robbie")
    chat.context.add_assistant_message("Python is high-level.")
    chat.generate_reply = MagicMock(return_value="Section 102 covers anticipation; Section 103 covers obviousness.")

    reply = chat.respond("What is the difference between 35 U.S.C. 102 and 103?")
    assert "Section 102" in reply
    chat.generate_reply.assert_called_once_with(
        "What is the difference between 35 U.S.C. 102 and 103?",
        use_history=False,
    )

    assert chat.is_web_knowledge_query("How can I boost a low patent novelty score?") is False
    assert chat.is_web_knowledge_query("who's the current CEO of NVIDIA") is True


def test_exact_date_recency_outranks_older_same_month_headlines():
    engine = UnifiedSearchEngine()
    stale = SearchResult(
        title="Who is Colette Kress, Nvidia's interim CEO after Jensen Huang exit?",
        url="https://news.google.com/rss/articles/old-18",
        snippet="Who is Colette Kress, Nvidia's interim CEO after Jensen Huang exit?",
        source="googlenews",
        published_date="18 Nov 2026",
        authority_score=1.4,
    )
    newer = SearchResult(
        title="NVIDIA Board Reinstates Jensen Huang as President, CEO and Board Director",
        url="https://nvidianews.nvidia.com/news/nvidia-board-reinstates-jensen-huang",
        snippet="NVIDIA today announced that Jensen Huang has been reinstated as President and Chief Executive Officer.",
        source="duckduckgo",
        published_date="23 Nov 2026",
        authority_score=1.5,
    )
    ranked = engine.rank_sources([stale, newer], "current ceo nvidia")
    assert ranked[0].url == newer.url
    assert ranked[0].score > ranked[1].score
    d_old, _ = parse_result_date(stale.published_date)
    d_new, _ = parse_result_date(newer.published_date)
    assert d_new > d_old


def test_temporal_search_does_not_skip_ddg_when_news_rss_fills_slots():
    engine = UnifiedSearchEngine()
    rss_only = [
        SearchResult(
            title=f"News Item {i}",
            url=f"https://news.google.com/rss/articles/item-{i}",
            snippet="Headline snippet.",
            source="googlenews",
            published_date="20 Nov 2026",
            authority_score=1.0,
        )
        for i in range(6)
    ]
    ddg_hit = SearchResult(
        title="NVIDIA Official Board Announcement",
        url="https://nvidianews.nvidia.com/news/official",
        snippet="Jensen Huang reinstated as President and CEO.",
        source="duckduckgo",
        published_date="23 Nov 2026",
        authority_score=1.5,
    )
    engine.news_engine.search = MagicMock(return_value=rss_only)
    engine.instant_engine.search = MagicMock(return_value=[])
    engine.wiki_engine.search = MagicMock(return_value=[])
    engine.web_engine.search = MagicMock(return_value=[ddg_hit])

    results = engine.search("current ceo nvidia", max_results=5)
    engine.web_engine.search.assert_called_once()
    assert any(r.url == ddg_hit.url for r in results)


def test_answer_query_filters_question_clickbait_when_facts_exist():
    ra = ResearchAssistant()
    ra.search_engine = MagicMock()
    ra.scraper = MagicMock()
    ra.search_engine.search.return_value = [
        SearchResult(
            title="Who Could Replace Jensen Huang as Nvidia CEO?",
            url="https://news.google.com/rss/articles/clickbait",
            snippet="Who Could Replace Jensen Huang as Nvidia CEO?",
            source="googlenews",
            published_date="14 Nov 2026",
            authority_score=1.0,
        ),
        SearchResult(
            title="Jensen Huang reinstated as Nvidia CEO",
            url="https://example.com/nvidia-reinstated",
            snippet="Nvidia has reinstated Jensen Huang as chief executive officer following board approval.",
            source="duckduckgo",
            published_date="23 Nov 2026",
            authority_score=1.5,
        ),
    ]
    ra.scraper.fetch.return_value = MagicMock(
        url="https://example.com/nvidia-reinstated",
        title="Jensen Huang reinstated as Nvidia CEO",
        text="Nvidia has reinstated Jensen Huang as chief executive officer after board action on November 23, 2026.",
        error=None,
    )
    ans = ra.answer_query("who's the current CEO of NVIDIA")
    body = ans.split("**Sources:**")[0]
    assert "Jensen Huang" in body
    assert "Who Could Replace" not in body
    assert "**Sources:**" in ans


def test_abbreviation_safe_sentence_split_preserves_titles_and_dates():
    from robbie.research.synthesizer import ResearchSynthesizer

    sents = ResearchSynthesizer.split_sentences(
        "On Nov. 23, 2026, the board voted to reinstate Mr. Huang as CEO. NVIDIA operations and shipments continue normally."
    )
    assert len(sents) == 2
    assert "Nov. 23, 2026" in sents[0]
    assert "Mr. Huang as CEO." in sents[0]


def test_generate_reply_trims_clean_mid_sentence_token_cutoff():
    import torch

    chat = _make_chat()
    chat.max_tokens = 12
    full = (
        "Isolate the closest blocking patent. "
        "Then add a distinct constraint and place it in"
    )
    tok = chat.tokenizer
    tok.train([full + " User: Robbie: \n"])
    encoded = tok.encode(full)
    chat.model.generate.return_value = torch.tensor([[0] * 5 + encoded[:12]])
    chat.tokenizer.decode = MagicMock(return_value=full)
    # Match len(gen_ids) >= max_tokens where gen_ids is length 12
    chat.context.get_context_prompt = MagicMock(return_value=("User: q\nRobbie:", [0] * 5))
    chat.model.generate.return_value = torch.tensor([[0] * 5 + encoded[:12]])

    reply = chat.generate_reply("How can I boost novelty?", use_history=True)
    assert reply == "Isolate the closest blocking patent."
    assert chat.pending_search_query is None
