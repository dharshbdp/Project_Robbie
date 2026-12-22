"""Evidence-linked design hypotheses and collision screening."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from robbie.utils.progress import progress, tracked
from robbie.patent.analyzer import AtomicFeature, InventionProfile, _extract_keywords
from robbie.patent.scorer import (
    FeatureMatch,
    NoveltyScoreBreakdown,
    NoveltyScorer,
    PassageIndex,
)
from robbie.research.patent_search import PriorArtDocument, UnifiedPatentSearchEngine


@dataclass
class BoosterPivot:
    """A concrete technical differentiation proposal for human review."""

    pivot_id: str
    title: str
    target_features: List[str]
    prior_art_limitation: str
    source_citation: str
    proposed_modification: str
    draft_claim_limitation: str
    verification_query: str
    collision_docs_found: int = 0
    max_collision_sim: float = 0.0
    verification_status: str = "unchecked"
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    verified_safe: bool = False
    projected_score_gain: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pivot_id": self.pivot_id,
            "title": self.title,
            "target_features": list(self.target_features),
            "prior_art_limitation": self.prior_art_limitation,
            "source_citation": self.source_citation,
            "proposed_modification": self.proposed_modification,
            "draft_claim_limitation": self.draft_claim_limitation,
            "verification_query": self.verification_query,
            "collision_docs_found": self.collision_docs_found,
            "max_collision_sim": round(self.max_collision_sim, 3),
            "verified_safe": False,
            "verification_status": self.verification_status,
            "evidence": self.evidence,
            "projected_score_gain": round(self.projected_score_gain, 1),
        }


# Cross-domain inventive differentiation blueprints inspired by TRIZ & patent claim-narrowing patterns
DIFFERENTIATION_STRATEGIES: List[Dict[str, Any]] = [
    {
        "key": "compliant_preload_modulation",
        "cues": (
            "cam",
            "follower",
            "roller",
            "suspension",
            "rail",
            "guide",
            "rover",
            "load",
            "spring",
            "wheel",
            "track",
            "cartridge",
        ),
        "title": "Compliant Preload & Backlash Compensation Element",
        "search_phrase": "compliant preload cam follower suspension",
        "modification_tpl": (
            "Integrate a calibrated elastic or pneumatic preload element biasing the rollers against the cam tracks "
            "of {subject}, maintaining zero-backlash contact despite machining tolerances, wear, or off-axis shock."
        ),
        "claim_tpl": (
            "a compliant preloading element arranged to bias the roller followers continuously against the opposed cam "
            "tracks with a calibrated normal force to suppress backlash and transient impact spikes"
        ),
    },
    {
        "key": "differential_reaction_cancellation",
        "cues": (
            "pin",
            "force",
            "reaction",
            "load",
            "sensor",
            "senses",
            "rail",
            "guide",
            "opposed",
            "diagonal",
            "torque",
            "strain",
        ),
        "title": "Differential Paired Reaction-Force Common-Mode Cancellation",
        "search_phrase": "differential reaction force guide pin suspension",
        "modification_tpl": (
            "Pair the instrumented guide pins in {subject} as a differential bridge that subtracts common-mode "
            "friction, thermal expansion, and longitudinal braking loads before isolating alignment error."
        ),
        "claim_tpl": (
            "wherein paired instrumented guide pins output differential reaction-force signals configured to cancel "
            "common-mode friction and thermal expansion disturbances prior to estimating alignment"
        ),
    },
    {
        "key": "multi_harmonic_phase_contour",
        "cues": (
            "sinusoidal",
            "quadratic",
            "profile",
            "contour",
            "pitch",
            "cam",
            "track",
            "pattern",
            "amplitude",
            "wavelength",
            "force response",
        ),
        "title": "Phase-Shifted Multi-Harmonic / Variable-Pitch Track Contouring",
        "search_phrase": "phase-shifted harmonic cam track profile",
        "modification_tpl": (
            "Superpose a half-period phase offset or spatially chirped variable pitch between the upper and lower "
            "cam patterns in {subject} so residual ripple harmonics destructively interfere across guide steps."
        ),
        "claim_tpl": (
            "wherein the first and second opposed cam tracks exhibit mutually phase-shifted periodic surface "
            "modulations tailored to destructively cancel higher-order reaction-force ripple during opposite translation"
        ),
    },
    {
        "key": "adaptive_force_spacing_control",
        "cues": (
            "drive",
            "spacing",
            "suspension",
            "rover",
            "wheel",
            "actuator",
            "control",
            "load",
            "alignment",
            "diagonal",
            "step",
        ),
        "title": "Force-Derivative Gated Spacing & Stiction Damping Control",
        "search_phrase": "force feedback spacing actuator rover suspension",
        "modification_tpl": (
            "Schedule spacing-drive step rate in {subject} dynamically from the real-time horizontal reaction-force "
            "slope sensed at the guide pins, slowing across peak curvature gradients to suppress dynamic overshoot."
        ),
        "claim_tpl": (
            "a closed-loop drive controller configured to modulate opposite translation rate of the spacing drive in "
            "inverse proportion to real-time reaction-force gradient measured at the instrumented guide pins"
        ),
    },
    {
        "key": "closed_loop_telemetry",
        "cues": (
            "software",
            "computing",
            "ai",
            "robot",
            "electronic",
            "thermal",
            "power",
            "battery",
            "control",
            "vram",
            "gpu",
            "cpu",
            "motor",
        ),
        "title": "Closed-Loop Telemetry-Gated Constraint Enforcement",
        "search_phrase": "closed-loop telemetry adaptive ceiling threshold",
        "modification_tpl": (
            "Introduce a real-time closed-loop feedback controller that samples physical/runtime telemetry "
            "(temperature, memory ceiling, load variance, or torque feedback) and dynamically enforces hard operating "
            "bounds before bottleneck or saturation states occur in {subject}."
        ),
        "claim_tpl": (
            "wherein a closed-loop feedback monitor samples physical telemetry metrics during operation and "
            "dynamically clamps resource allocation below a deterministic safety threshold prior to saturation"
        ),
    },
    {
        "key": "multi_stage_cross_verification",
        "cues": (
            "search",
            "citation",
            "data",
            "sensor",
            "diagnostic",
            "medical",
            "detection",
            "verification",
            "network",
            "security",
            "ai",
            "model",
        ),
        "title": "Dual-Stage Cross-Source Grounding & Abstention Interlock",
        "search_phrase": "multi-stage cross-source verification abstention interlock",
        "modification_tpl": (
            "Add a deterministic cross-source verification gate that validates outputs against independent empirical "
            "measurements or orthogonal reference sensors and automatically triggers a safe abstention/fallback "
            "branch whenever confidence falls below a calibrated boundary in {subject}."
        ),
        "claim_tpl": (
            "wherein an evidence-validation gate compares candidate outputs against orthogonal reference signals "
            "and diverts execution to a deterministic fallback pathway when cross-verification falls below threshold"
        ),
    },
    {
        "key": "hybrid_hierarchical_switching",
        "cues": (
            "mechanical",
            "gear",
            "valve",
            "fluid",
            "energy",
            "battery",
            "solar",
            "material",
            "polymer",
            "chemical",
            "routing",
            "cache",
            "scheduler",
        ),
        "title": "Asymmetric Hybrid Switching & State-Transition Mechanism",
        "search_phrase": "asymmetric hybrid two-stage mode switching hysteretic threshold",
        "modification_tpl": (
            "Couple a fast primary path with a high-precision secondary path using asymmetric hysteretic switching "
            "thresholds tailored to {subject}, eliminating oscillation while reducing peak energy/compute overhead."
        ),
        "claim_tpl": (
            "a hybrid switching controller configured to transition between a low-overhead primary mode and a "
            "high-precision secondary mode across asymmetric hysteresis thresholds"
        ),
    },
    {
        "key": "in_situ_self_calibration",
        "cues": (
            "sensor",
            "optical",
            "medical",
            "manufacturing",
            "3d print",
            "cnc",
            "drone",
            "uav",
            "alloy",
            "catalyst",
            "structural",
            "civil",
            "textile",
        ),
        "title": "In-Situ Self-Calibrating Drift Compensation",
        "search_phrase": "in-situ self-calibration baseline drift compensation",
        "modification_tpl": (
            "Embed an automated in-situ baseline calibration step into {subject} that isolates environmental "
            "drift, wear, or thermal expansion from true signal measurements without interrupting active operation."
        ),
        "claim_tpl": (
            "an in-situ calibration module configured to sample baseline drift differentials during idle windows "
            "and apply real-time compensation coefficients without halting primary operation"
        ),
    },
    {
        "key": "cryptographic_provenance_audit",
        "cues": (
            "file",
            "command",
            "permission",
            "security",
            "policy",
            "tool",
            "agent",
            "memory",
            "ledger",
            "iot",
            "cloud",
            "access",
        ),
        "title": "Capability-Scoped Read-Only Sandbox with Cryptographic Audit Trail",
        "search_phrase": "capability-scoped sandbox immutable audit hash chain execution guard",
        "modification_tpl": (
            "Enforce hardware/OS-level capability tokens separating read-only observation from state-mutating actions "
            "in {subject}, binding every permission escalation to an immutable hash-chained audit record."
        ),
        "claim_tpl": (
            "wherein a capability policy engine isolates read-only sensing operations from state-mutating actions "
            "and appends each verified authorization event to a tamper-evident audit chain"
        ),
    },
]


class NoveltyBooster:
    """Mines prior-art drawbacks, proposes concrete technical pivots, and verifies low collision."""

    def __init__(self, search_engine: Optional[UnifiedPatentSearchEngine] = None):
        self.search_engine = search_engine or UnifiedPatentSearchEngine()

    def generate_and_verify_boosters(
        self,
        profile: InventionProfile,
        score: NoveltyScoreBreakdown,
        claim_chart: List[FeatureMatch],
        prior_art: List[PriorArtDocument],
        max_boosters: int = 4,
        verify_online: bool = True,
        timeout: float = 6.0,
    ) -> Tuple[List[BoosterPivot], List[str]]:
        """Identify vulnerable elements, mine limitations, propose pivots, and verify against databases."""
        progress("Identifying design alternatives")
        suggestions = []
        for strategy in DIFFERENTIATION_STRATEGIES:

            def fit(row):
                return sum(
                    bool(re.search(r"\b" + re.escape(cue) + r"\b", row.feature_text, re.I))
                    for cue in strategy["cues"]
                )

            targets = [row for row in claim_chart if row.best_doc_id and fit(row)]
            if not targets:
                continue
            target = max(targets, key=lambda row: (fit(row), row.similarity))
            claim = strategy["claim_tpl"]
            candidate = AtomicFeature("pivot", claim, "mechanism", _extract_keywords(claim))
            if any(
                NoveltyScorer._feature_doc_similarity(
                    candidate,
                    PriorArtDocument("input", "input", "", "", "", body=[row.feature_text]),
                    [row.feature_text],
                    {},
                )[0]
                >= 0.72
                for row in claim_chart
            ):
                continue
            suggestions.append((fit(target), target, strategy, candidate))

        boosters = []
        suggestions.sort(key=lambda item: (item[0], item[1].similarity), reverse=True)
        for _, target, strategy, candidate in tracked(suggestions[:max_boosters], lambda item: f"Checking design alternative for {item[1].feature_id}"):
            query = strategy["search_phrase"]
            docs = list(prior_art)
            status = "Offline - cached references only"
            if verify_online:
                patents, _ = self.search_engine.patents_engine.search(
                    query, max_results=5, timeout=timeout
                )
                papers, _ = self.search_engine.openalex_engine.search(
                    query, max_results=4, timeout=timeout
                )
                for patent in patents[:2]:
                    if not patent.full_text():
                        self.search_engine.patents_engine.fetch_patent_details(
                            patent, timeout=timeout
                        )
                docs.extend(patents + papers)
                status = (
                    "Limited search - review required"
                    if patents
                    else "No patent results - unverified"
                )
            evidence = []
            for doc in docs:
                sim, excerpt, section = PassageIndex(doc).match(candidate, {})
                if sim >= 0.30:
                    evidence.append(
                        dict(
                            doc_id=doc.doc_id,
                            url=doc.url,
                            excerpt=excerpt,
                            similarity=sim,
                            section=section,
                        )
                    )
            evidence.sort(key=lambda item: item["similarity"], reverse=True)
            collisions = {item["doc_id"] for item in evidence if item["similarity"] >= 0.72}
            if collisions:
                status = "Potential collision"
            elif evidence:
                status = "Partial overlap - review required"
            boosters.append(
                BoosterPivot(
                    pivot_id=f"P{len(boosters) + 1}",
                    title=strategy["title"],
                    target_features=[target.feature_id],
                    prior_art_limitation=target.matched_excerpt,
                    source_citation=target.best_doc_id,
                    proposed_modification=strategy["modification_tpl"].format(
                        subject=profile.title
                    ),
                    draft_claim_limitation=candidate.text,
                    verification_query=query,
                    collision_docs_found=len(collisions),
                    max_collision_sim=evidence[0]["similarity"] if evidence else 0.0,
                    verification_status=status,
                    evidence=evidence[:3],
                )
            )
        # Do not silently insert a proposal into the inventor's description.
        claims = [f"{row.feature_id}: {row.feature_text}" for row in claim_chart]
        return boosters, claims
