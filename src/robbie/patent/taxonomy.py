"""Cross-domain Cooperative Patent Classification (CPC) taxonomy and synonym expansion."""

import re
from typing import Dict, List, Set, Tuple


# Covers all 9 CPC top-level sections ("everything") plus granular technical subclasses.
CPC_SECTION_DEFINITIONS: Dict[str, Tuple[str, List[str], Tuple[str, ...]]] = {
    "G_COMPUTING_AI": (
        "Computing, AI & Software Systems",
        ["G06F", "G06N", "G06T", "G06V"],
        (
            "transformer", "neural", "llm", "machine learning", "deep learning", "inference",
            "embedding", "attention", "tokenizer", "software", "algorithm", "compiler",
            "database", "sqlite", "index", "cache", "vram", "gpu", "cpu", "vision",
            "quantum", "simulation",
        ),
    ),
    "H_ELECTRONICS_POWER": (
        "Electricity, Electronics, Semiconductors & Telecom",
        ["H04L", "H01M", "H02J", "H01L", "H03K", "H04W"],
        (
            "circuit", "pcb", "microcontroller", "esp32", "fpga", "asic", "semiconductor",
            "transistor", "battery", "cathode", "anode", "electrolyte", "charging", "inverter",
            "power", "voltage", "current", "antenna", "rf", "wireless", "5g", "bluetooth",
            "network", "packet", "encryption", "cryptographic", "authentication", "amplifier",
        ),
    ),
    "B_MANUFACTURING_ROBOTICS": (
        "Vehicle Suspension, Robotics & Transport Systems",
        ["B60G", "B62D", "B25J", "B60W", "B29C", "B33Y"],
        (
            "rover", "robot", "robotic", "actuator", "manipulator", "gripper", "drone", "uav",
            "autonomous vehicle", "wheeled vehicle", "chassis", "wheel load", "diagonal load",
            "rocker", "bogie", "lidar", "navigation", "3d print", "additive manufacturing",
            "extruder", "cnc", "milling", "conveyor", "logistics", "packaging", "kinematic",
        ),
    ),
    "F_MECHANICAL_THERMAL": (
        "Mechanical Engineering, Cams, Linkages & Drives",
        ["F16H", "F16C", "F16K", "F04B", "F28D", "F02B"],
        (
            "cam", "cam track", "follower", "roller", "guide pin", "spacing drive", "rail",
            "linear guide", "cartridge", "gear", "gearbox", "valve", "pump", "turbine",
            "compressor", "bearing", "piston", "hydraulic", "pneumatic", "heat exchanger",
            "cooling", "thermal", "heatsink", "hvac", "refrigeration", "suspension", "shaft",
            "torque", "motor", "engine", "pitch", "sinusoidal", "quadratic", "reaction force",
        ),
    ),
    "G_INSTRUMENTATION_METROLOGY": (
        "Physics, Force Sensing & Precision Metrology",
        ["G01L", "G01B", "G01N", "G02B", "G01D"],
        (
            "force", "reaction force", "load cell", "strain", "alignment", "displacement",
            "amplitude", "pitch", "instrumented", "transducer", "sensor", "sensing",
            "telemetry", "metrology", "optical", "laser", "profile", "contour",
        ),
    ),
    "A_MEDICAL_BIOTECH_AGRI": (
        "Healthcare, Medical Devices, Pharma & Agriculture",
        ["A61B", "A61K", "A61M", "A61P", "A01G", "A01C"],
        (
            "medical", "diagnostic", "wearable", "ecg", "eeg", "prosthetic", "implant",
            "catheter", "syringe", "therapeutic", "drug", "dosage", "biomarker", "patient",
            "surgical", "agriculture", "irrigation", "hydroponic", "soil", "crop", "food",
        ),
    ),
    "C_CHEMISTRY_MATERIALS": (
        "Chemistry, Materials, Polymers & Biotechnology",
        ["C07K", "C08L", "C01B", "C12N", "C22C", "C25B"],
        (
            "chemical", "polymer", "resin", "composite", "alloy", "nanoparticle", "graphene",
            "catalyst", "synthesis", "solvent", "membrane", "coating", "protein", "peptide",
            "dna", "rna", "crispr", "enzyme", "fermentation", "electrolysis", "hydrogen",
        ),
    ),
    "E_CIVIL_CONSTRUCTION": (
        "Civil Engineering, Construction & Mining",
        ["E04B", "E02D", "E03B", "E21B"],
        (
            "concrete", "structural", "beam", "bridge", "foundation", "waterproofing",
            "solar roof", "smart building", "pipeline", "filtration", "drilling", "tunnel",
        ),
    ),
    "D_TEXTILES_PAPER": (
        "Textiles, Flexible Fabrics & Paper",
        ["D01F", "D03D", "D06M", "D21H"],
        (
            "textile", "fabric", "fiber", "yarn", "weaving", "knitted", "wearable fabric",
            "smart garment", "cellulose", "membrane fiber", "laminate",
        ),
    ),
    "Y_EMERGING_GREENTECH": (
        "Climate, Renewable Energy & Cross-Sectional Tech",
        ["Y02E", "Y02P", "Y02T", "Y04S"],
        (
            "solar", "photovoltaic", "wind turbine", "carbon capture", "recycling", "sustainable",
            "smart grid", "microgrid", "emissions", "zero carbon", "geothermal",
        ),
    ),
}


# Granular CPC subclass scorers prevent computing buzzwords (e.g. "simulation") from mislabeling physical hardware
CPC_SUBCLASS_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("B60G", ("suspension", "wheel load", "diagonal load", "rocker", "bogie", "damping", "spring", "load-bearing")),
    ("B62D", ("rover", "wheeled vehicle", "chassis", "steering", "locomotion", "ground vehicle")),
    ("F16H", ("cam", "cam track", "follower", "roller follower", "guide pin", "spacing drive", "gear", "gearbox", "transmission", "kinematic")),
    ("F16C", ("rail", "linear guide", "roller", "bearing", "shaft", "cartridge", "slide")),
    ("G01L", ("reaction force", "force sensor", "load cell", "strain", "torque", "instrumented", "senses")),
    ("G01B", ("alignment", "profile", "contour", "amplitude", "displacement", "sinusoidal", "quadratic", "pitch")),
    ("G06N", ("neural", "llm", "transformer", "machine learning", "deep learning", "embedding", "attention", "tokenizer")),
    ("G06F", ("software", "compiler", "database", "sqlite", "index", "cache", "vram", "gpu", "cpu", "algorithm")),
    ("G06T", ("image", "vision", "rendering", "shader", "mesh", "pixel", "video")),
    ("H04L", ("network", "packet", "encryption", "cryptographic", "authentication", "protocol")),
    ("H01M", ("battery", "cathode", "anode", "electrolyte", "charging", "fuel cell")),
    ("B25J", ("robot", "robotic", "manipulator", "gripper", "actuator")),
    ("A61B", ("medical", "diagnostic", "ecg", "eeg", "surgical", "wearable")),
    ("C07K", ("protein", "peptide", "antibody", "immunotherapy")),
]


# Cross-terminology dictionary bridging developer/engineering jargon to patent examiner language
PATENT_SYNONYM_MAP: Dict[str, List[str]] = {
    "ai": ["artificial intelligence", "machine learning", "neural network"],
    "llm": ["language model", "transformer model", "autoregressive model"],
    "transformer": ["self-attention", "neural network", "sequence model"],
    "model": ["predictive model", "trained network", "computational model"],
    "cache": ["buffer", "memory tier", "cached storage"],
    "vram": ["video memory", "accelerator memory", "gpu memory"],
    "gpu": ["graphics processor", "parallel accelerator", "tensor processor"],
    "memory": ["storage medium", "volatile memory", "addressable memory"],
    "search": ["information retrieval", "query execution", "database lookup"],
    "citation": ["bibliographic reference", "grounded attribution", "source link"],
    "sensor": ["transducer", "sensing element", "detector"],
    "battery": ["electrochemical cell", "energy storage device", "secondary cell"],
    "drone": ["unmanned aerial vehicle", "uav", "autonomous aircraft"],
    "robot": ["robotic manipulator", "autonomous actuator", "articulated arm"],
    "rover": ["wheeled vehicle", "mobile chassis", "autonomous rover"],
    "suspension": ["compliant linkage", "wheel suspension", "load-equalizing suspension"],
    "cam": ["profiled cam", "cam surface", "camming track"],
    "follower": ["cam follower", "rolling contact member", "track follower"],
    "roller": ["rolling element", "cylindrical roller", "bearing roller"],
    "rail": ["guide rail", "linear track", "load-bearing rail"],
    "rails": ["guide rails", "linear tracks", "load-bearing rails"],
    "guide": ["guide member", "guide pin", "linear carriage"],
    "pin": ["instrumented pin", "force-sensing pin", "dowel member"],
    "cartridge": ["modular housing", "suspension module", "actuator unit"],
    "load": ["reaction force", "wheel load", "applied force"],
    "alignment": ["geometric registration", "relative displacement", "positional alignment"],
    "sinusoidal": ["periodic wave", "harmonic undulation", "sinusoidal contour"],
    "quadratic": ["parabolic contour", "nonlinear profile", "second-order curve"],
    "pitch": ["spatial period", "periodic spacing", "waveform pitch"],
    "gear": ["toothed wheel", "rotary transmission", "mechanical coupling"],
    "valve": ["flow control member", "fluidic gate", "actuated orifice"],
    "pump": ["fluid displacement device", "impeller", "pressurizing unit"],
    "cooling": ["thermal dissipation", "heat transfer", "temperature regulation"],
    "encrypt": ["cryptographic", "cipher", "encrypted channel"],
    "blockchain": ["distributed ledger", "cryptographic hash chain", "consensus log"],
    "iot": ["edge device", "networked sensor node", "embedded telemetry"],
    "wearable": ["body-worn device", "biometric monitor", "portable sensor"],
    "polymer": ["macromolecular matrix", "elastomer", "thermoplastic resin"],
    "catalyst": ["catalytic agent", "reaction promoter", "surface catalyst"],
    "solar": ["photovoltaic", "light harvesting", "solar collector"],
    "patent": ["prior art", "claim element", "intellectual property"],
}


def classify_domain_and_cpc(text: str) -> Tuple[List[str], List[str]]:
    """Classify project text across all 9 CPC sections and return (domain_tags, cpc_codes)."""
    if not text:
        return ["General Technology"], ["G06F"]

    lower = text.lower()
    scored: List[Tuple[int, str, List[str]]] = []

    for _key, (label, cpcs, keywords) in CPC_SECTION_DEFINITIONS.items():
        hits = 0
        for kw in keywords:
            if " " in kw:
                if kw in lower:
                    hits += 2
            elif re.search(rf"\b{re.escape(kw)}s?\b", lower):
                hits += 1
        if hits > 0:
            scored.append((hits, label, cpcs))

    # Score specific CPC subclasses directly from lexical signals
    subclass_scores: List[Tuple[int, str]] = []
    for cpc, cues in CPC_SUBCLASS_RULES:
        shits = 0
        for cue in cues:
            if " " in cue:
                if cue in lower:
                    shits += 2
            elif re.search(rf"\b{re.escape(cue)}(?:s|es|ed|ing)?\b", lower):
                shits += 1
        if shits > 0:
            subclass_scores.append((shits, cpc))
    subclass_scores.sort(key=lambda x: x[0], reverse=True)

    if not scored:
        return ["General Engineering & Applied Science"], ["G06F", "B25J", "H04L"]

    scored.sort(key=lambda x: x[0], reverse=True)
    domain_tags: List[str] = [label for _hits, label, _cpcs in scored[:3]]
    cpc_codes: List[str] = []
    for _shits, code in subclass_scores:
        if code not in cpc_codes:
            cpc_codes.append(code)
        if len(cpc_codes) >= 6:
            break
    if len(cpc_codes) < 6:
        for _hits, _label, cpcs in scored[:3]:
            for code in cpcs[:3]:
                if code not in cpc_codes:
                    cpc_codes.append(code)
                    if len(cpc_codes) >= 6:
                        break
            if len(cpc_codes) >= 6:
                break
    return domain_tags, cpc_codes[:6]


def expand_patent_terms(tokens: Set[str]) -> Set[str]:
    """Expand technical tokens into common patent examiner equivalents and morphological forms."""
    expanded: Set[str] = set()
    split_tokens: Set[str] = set()
    for tok in tokens:
        low = tok.lower()
        split_tokens.add(low)
        if "-" in low:
            for part in low.split("-"):
                if len(part) >= 2:
                    split_tokens.add(part)

    for low in split_tokens:
        expanded.add(low)
        if low.endswith("ing") and len(low) > 5:
            stem = low[:-3]
            expanded.add(stem)
            expanded.add(stem + "e")
        if low.endswith("ed") and len(low) > 4:
            expanded.add(low[:-2])
            expanded.add(low[:-1])
        if low.endswith("ies") and len(low) > 4:
            expanded.add(low[:-3] + "y")
        elif low.endswith("es") and len(low) > 4:
            expanded.add(low[:-2])
            expanded.add(low[:-1])
        elif low.endswith("s") and len(low) > 3:
            expanded.add(low[:-1])

        if low in PATENT_SYNONYM_MAP:
            for syn in PATENT_SYNONYM_MAP[low]:
                for part in re.findall(r"\b[a-z0-9]{2,}\b", syn.lower()):
                    expanded.add(part)
    return expanded
