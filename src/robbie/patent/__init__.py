"""Patentability research, cross-domain novelty scoring, and score-boosting subsystem."""

from robbie.patent.analyzer import AtomicFeature, InventionDecomposer, InventionProfile
from robbie.patent.booster import BoosterPivot, NoveltyBooster
from robbie.patent.engine import PatentEvaluationReport, PatentResearchEngine
from robbie.patent.scorer import FeatureMatch, NoveltyScoreBreakdown, NoveltyScorer
from robbie.patent.store import PatentDossierStore
from robbie.patent.taxonomy import classify_domain_and_cpc, expand_patent_terms

__all__ = [
    "AtomicFeature",
    "InventionDecomposer",
    "InventionProfile",
    "BoosterPivot",
    "NoveltyBooster",
    "PatentEvaluationReport",
    "PatentResearchEngine",
    "FeatureMatch",
    "NoveltyScoreBreakdown",
    "NoveltyScorer",
    "PatentDossierStore",
    "classify_domain_and_cpc",
    "expand_patent_terms",
]
