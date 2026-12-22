"""Web search, content retrieval, multi-source synthesis, and citations (Phase 8)."""

from robbie.research.search import (
    SearchResult,
    DuckDuckGoSearchEngine,
    WikipediaSearchEngine,
    UnifiedSearchEngine,
)
from robbie.research.scraper import (
    WebpageDocument,
    HTMLContentExtractor,
    WebpageScraper,
)
from robbie.research.synthesizer import (
    ScoredEvidence,
    ResearchSynthesizer,
    CitationValidator,
    CitationValidationResult,
)
from robbie.research.assistant import (
    ResearchReport,
    ResearchAssistant,
)
from robbie.research.patent_search import (
    PriorArtDocument,
    GooglePatentsSearchEngine,
    PatentsViewSearchEngine,
    OpenAlexSearchEngine,
    ArxivSearchEngine,
    GitHubPriorArtEngine,
    UnifiedPatentSearchEngine,
)

__all__ = [
    "SearchResult",
    "DuckDuckGoSearchEngine",
    "WikipediaSearchEngine",
    "UnifiedSearchEngine",
    "WebpageDocument",
    "HTMLContentExtractor",
    "WebpageScraper",
    "ScoredEvidence",
    "ResearchSynthesizer",
    "CitationValidator",
    "CitationValidationResult",
    "ResearchReport",
    "ResearchAssistant",
    "PriorArtDocument",
    "GooglePatentsSearchEngine",
    "PatentsViewSearchEngine",
    "OpenAlexSearchEngine",
    "ArxivSearchEngine",
    "GitHubPriorArtEngine",
    "UnifiedPatentSearchEngine",
]

