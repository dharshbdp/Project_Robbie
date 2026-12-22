"""Prepare the all-domain Patentability & Novelty Research SFT curriculum for Robbie-300M.

Combines:
1. Hand-curated patent research, CPC A-Y, §101/§102/§103/§112, and novelty-boosting dialogues.
2. Cross-domain patentability scenarios across all 9 CPC sections (A through Y), covering
   CPC classification, prior-art decomposition, novelty scoring, score boosting, claim framing,
   and filing/FTO strategy, holding out entire scenarios for leak-free validation.
3. Core Robbie persona, computer engineering, and general instruction replay so conversational fluency
   and non-patent reasoning remain sharp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from robbie.core.data.chat_data import FORMAT_VERSION, digest_file, encode_conversation
from robbie.core.tokenizer.bpe_tokenizer import BPETokenizer

# ---------------------------------------------------------------------------
# All-domain invention knowledge base spanning CPC Sections A through Y
# ---------------------------------------------------------------------------
ALL_DOMAIN_SCENARIOS = [
    # --- Section A: Human Necessities ---
    {
        "section": "A", "cpc": "A61B5/02", "domain": "Medical Diagnostics",
        "title": "Motion-Compensated Optical ECG Ring",
        "concept": "a wearable biosensor ring fusing photoplethysmography with skin-impedance motion cancellation",
        "feature": "sub-millisecond phase subtraction of tri-axial accelerometer skin-shear noise",
        "prior_limitation": "wrist motion artifacts corrupting atrial fibrillation alerts",
        "novel_pivot": "adaptive micro-strain piezoelectric ring liner calibrating capillary pressure baseline in real time",
        "metric": "68% fewer false arrhythmia alarms", "base_score": 49, "boost": 18,
        "keywords": "wearable ECG ring, PPG motion cancellation, skin impedance biosensor",
    },
    {
        "section": "A", "cpc": "A61K9/51", "domain": "Targeted Pharmaceutics",
        "title": "pH-Triggered Peptide Nanoparticle Carrier",
        "concept": "an ionizable lipid nanoparticle shell releasing payload strictly below pH 6.2",
        "feature": "ester-cleavable zwitterionic corona stripping inside hypoxic tumor endosomes",
        "prior_limitation": "premature hepatic clearance in systemic bloodstream circulation",
        "novel_pivot": "dual-stage disulfide crosslinker gated by intracellular glutathione concentration above 5 mM",
        "metric": "4.2x tumor-to-liver selectivity ratio", "base_score": 56, "boost": 17,
        "keywords": "lipid nanoparticle, pH triggered release, zwitterionic drug carrier",
    },
    {
        "section": "A", "cpc": "A01G31/02", "domain": "Precision Agriculture",
        "title": "Ion-Selective Closed-Loop Hydroponic Doser",
        "concept": "an automated vertical-farm nutrient manifold balancing nitrate and potassium uptake",
        "feature": "inline solid-state ion-selective FET probes refreshing biofilm baselines every 4 hours",
        "prior_limitation": "single EC conductivity sensors misreading salt accumulation as nutrients",
        "novel_pivot": "diurnal transpiration-coupled dosing schedule predicting root calcium lockup via leaf thermal differential",
        "metric": "31% lower fertilizer runoff", "base_score": 52, "boost": 16,
        "keywords": "hydroponic ion selective, closed loop fertigation, nitrate sensor",
    },
    {
        "section": "A", "cpc": "A23L33/18", "domain": "Food Biotechnology",
        "title": "Shear-Aligned Plant Protein Fiber Extruder",
        "concept": "a high-moisture twin-screw die forming anisotropic muscle-like plant protein textures",
        "feature": "staged ultrasonic cavitation nozzles disrupting disulfide aggregates before cooling",
        "prior_limitation": "mushy isotropic crumbs and burnt edges inside high-pressure cooling dies",
        "novel_pivot": "spatially graded micro-porous steam venting along the die exit cone at 118 C",
        "metric": "42% higher tensile anisotropy", "base_score": 58, "boost": 15,
        "keywords": "high moisture extrusion, ultrasonic plant protein, fibrous meat analog",
    },
    # --- Section B: Performing Operations; Transporting ---
    {
        "section": "B", "cpc": "B25J13/08", "domain": "Robotics & Mechatronics",
        "title": "Optical-Tactile Slip-Predictive Robotic Gripper",
        "concept": "a soft silicone gripper finger tracking elastomeric marker deformation under load",
        "feature": "event-driven 500 Hz tangential micro-slip estimator throttling tendon tension before drop",
        "prior_limitation": "slow tactile polling dropping fragile glass objects during acceleration",
        "novel_pivot": "variable-stiffness pneumatic jammer stiffened within 12 ms upon incipient perimeter shear",
        "metric": "99.4% fragile grasp retention", "base_score": 54, "boost": 17,
        "keywords": "tactile robotic gripper, incipient slip detection, soft finger sensor",
    },
    {
        "section": "B", "cpc": "B33Y30/00", "domain": "Additive Manufacturing",
        "title": "Acoustic-Feedback Laser Powder-Bed Fusion Head",
        "concept": "a metal 3D printer monitoring keyhole porosity in molten titanium pools",
        "feature": "coaxial photodiode and ultrasonic plume sensor modulating laser pulse duty cycle per voxel",
        "prior_limitation": "post-build CT scans discovering internal voids too late to repair",
        "novel_pivot": "in-situ hatch re-melting triggered on the immediately next scan pass when plume harmonics spike",
        "metric": "89% reduction in sub-surface pores", "base_score": 61, "boost": 16,
        "keywords": "laser powder bed fusion, closed loop melt pool, porosity control",
    },
    {
        "section": "B", "cpc": "B64U10/14", "domain": "Autonomous Aerospace",
        "title": "Vortex-Tolerant Tethered Inspection Drone",
        "concept": "a multi-rotor UAV stabilizing near offshore wind turbine nacelles under gusts",
        "feature": "differential blade-pitch feedforward informed by ultrasonic anemometer ring 30 ms ahead",
        "prior_limitation": "reactive PID loops saturating in turbulent boundary-layer shear",
        "novel_pivot": "active gimbaled ducted thruster decoupling attitude torque from lateral station-keeping",
        "metric": "55% tighter hover accuracy in 18 m/s gusts", "base_score": 55, "boost": 18,
        "keywords": "autonomous inspection drone, gust rejection UAV, active ducted thrust",
    },
    {
        "section": "B", "cpc": "B01L3/50", "domain": "Microfluidics & Separation",
        "title": "Acoustic Standing-Wave Cell Separator Chip",
        "concept": "a microfluidic cartridge isolating circulating rare cells from whole blood without labels",
        "feature": "stepped-impedance PDMS channel trapping cells via deterministic lateral acoustic nodes",
        "prior_limitation": "wall clogging and red-cell hemolysis at high sheath flow rates",
        "novel_pivot": "pulsatile asymmetric peristaltic reversal pulsing at 8 Hz to clear micropillar traps",
        "metric": "93% recovery with zero antibody tags", "base_score": 60, "boost": 15,
        "keywords": "acoustophoresis microfluidic, label free cell sorting, blood chip",
    },
    # --- Section C: Chemistry; Metallurgy ---
    {
        "section": "C", "cpc": "C01B25/45", "domain": "Solid-State Electrochemistry",
        "title": "Doped Sulfide-Halide Solid Electrolyte Interface",
        "concept": "an argyrodite-halide bilayer separator blocking lithium dendrite propagation",
        "feature": "lithium-indium graded buffer sintered at low pressure to passivate grain boundaries",
        "prior_limitation": "interfacial void formation and rapid short-circuiting above 2 mA/cm2",
        "novel_pivot": "self-healing fluorine-rich polymeric binder phase infiltrating grain triple junctions under cycling",
        "metric": "1,200 cycles at 4 mA/cm2", "base_score": 62, "boost": 17,
        "keywords": "solid state electrolyte, dendrite suppression, argyrodite cathode interface",
    },
    {
        "section": "C", "cpc": "B01J23/89", "domain": "Catalysis & Chemical Engineering",
        "title": "Photothermal Dry Methane Reforming Catalyst",
        "concept": "a nickel-ruthenium core-shell catalyst turning biogas CO2 into syngas using concentrated light",
        "feature": "mesoporous ceria support cycling lattice oxygen to gasify surface carbon deposits continuously",
        "prior_limitation": "rapid coking deactivation within 20 hours below 750 C",
        "novel_pivot": "pulsed plasma-assisted plasmonic heating holding localized site bursts at 620 C",
        "metric": "450-hour zero-coking stability", "base_score": 63, "boost": 16,
        "keywords": "dry methane reforming, coke resistant catalyst, photothermal syngas",
    },
    {
        "section": "C", "cpc": "C08L67/04", "domain": "Sustainable Polymers",
        "title": "Crystallization-Tuned PHA Oxygen Barrier Film",
        "concept": "a marine-biodegradable polyhydroxyalkanoate packaging laminate replacing foil",
        "feature": "nucleated cellulose nanocrystal percolation network folded via biaxial orientation",
        "prior_limitation": "brittle aging embrittlement and poor moisture barrier over 60 days",
        "novel_pivot": "grafted rosin-ester plasticizer locked to amorphous domains via reactive extrusion",
        "metric": "78% lower oxygen permeability", "base_score": 53, "boost": 17,
        "keywords": "PHA biodegradable barrier, cellulose nanocrystal film, reactive extrusion",
    },
    {
        "section": "C", "cpc": "C12N15/11", "domain": "Biotech & Synthetic Biology",
        "title": "Split-Intein Logic-Gated Prime Editor",
        "concept": "a CRISPR nickase-reverse transcriptase complex active only when two cell-state RNAs co-occur",
        "feature": "toehold-switch aptamer uncaging split intein reconstitution post-transcriptionally",
        "prior_limitation": "off-target genomic edits in healthy bystander tissues",
        "novel_pivot": "timed anti-CRISPR peptide degron capping editing window to 6 hours post-trigger",
        "metric": "14x lower off-target indels", "base_score": 64, "boost": 18,
        "keywords": "conditional CRISPR prime editing, split intein logic gate, off target control",
    },
    # --- Section D: Textiles; Paper ---
    {
        "section": "D", "cpc": "D01D5/00", "domain": "Technical Nanofibers",
        "title": "Directional Sweat-Pumping Electrospun Membrane",
        "concept": "a bilayer asymmetric hydrophobic-hydrophilic textile membrane for protective suits",
        "feature": "tapered conical electrospun pores pulling liquid droplets one-way via Laplace gradient",
        "prior_limitation": "pore saturation reversing wet skin clamminess during heavy exertion",
        "novel_pivot": "phase-separated PVDF/chitosan gradient welded by cold plasma without fluorinated PFAS",
        "metric": "3.1x faster directional moisture flux", "base_score": 55, "boost": 18,
        "keywords": "Janus electrospun textile, PFAS free waterproof breathable, Laplace pore gradient",
    },
    {
        "section": "D", "cpc": "D06M11/74", "domain": "Smart E-Textiles",
        "title": "Wash-Durable MXene Strain Sensor Yarn",
        "concept": "a twisted core-spun elastic yarn sensing joint flexion across smart rehab garments",
        "feature": "catechol-silane primer bonding MXene nanosheets inside polyurethane micro-grooves",
        "prior_limitation": "conductive coating flaking off and oxidizing after 10 laundry cycles",
        "novel_pivot": "helical braided TPU sheath shielding inner piezoresistive seam against detergent hydrolysis",
        "metric": "50+ wash cycles under 4% drift", "base_score": 57, "boost": 16,
        "keywords": "washable wearable sensor yarn, MXene textile strain, smart garment",
    },
    {
        "section": "D", "cpc": "D03D15/53", "domain": "Thermal Composite Weaves",
        "title": "Radiative-Cooling Aerogel Loom Weave",
        "concept": "a mid-infrared emissive outdoor canopy textile rejecting solar heat passively",
        "feature": "core-sheath silica aerogel filaments woven with barium-sulfate scattering warp",
        "prior_limitation": "fragile aerogel powder dusting out under mechanical creasing",
        "novel_pivot": "interlocked 3D spacer-weave trapping flexible polyimide-crosslinked aerogel capsules",
        "metric": "6.5 C sub-ambient daytime cooling", "base_score": 59, "boost": 16,
        "keywords": "passive radiative cooling fabric, flexible aerogel yarn, 3D spacer weave",
    },
    {
        "section": "D", "cpc": "D21H17/25", "domain": "Fiber & Barrier Packaging",
        "title": "Grease-Proof Lignin Molded Pulp Tray",
        "concept": "a thermoformed agricultural-straw tray replacing fluoro-coated food clamshells",
        "feature": "crosslinked kraft-lignin and suberin emulsion cured in-mold at 165 C",
        "prior_limitation": "oil soak-through above 80 C and slow industrial repulping",
        "novel_pivot": "alkali-reversible ester crosslinks enabling full fiber recovery in standard paper mills",
        "metric": "Zero oil bleed at 120 C for 2 hours", "base_score": 51, "boost": 17,
        "keywords": "PFAS free molded pulp, lignin grease barrier, repulpable fiber tray",
    },
    # --- Section E: Fixed Constructions ---
    {
        "section": "E", "cpc": "E01D19/06", "domain": "Smart Civil Infrastructure",
        "title": "Self-Powered Piezo Bridge Expansion Joint",
        "concept": "a highway bridge bearing harvesting axle impact to monitor micro-crack acoustic emissions",
        "feature": "encapsulated piezoelectric stack powering ultra-wideband LoRaWAN strain telemetry",
        "prior_limitation": "dead sensor batteries requiring lane closures every 3 years",
        "novel_pivot": "mechanical frequency-up-converting cam tuning variable-speed traffic pulses to 180 Hz resonance",
        "metric": "Zero-battery 15-year structural log", "base_score": 57, "boost": 17,
        "keywords": "piezoelectric bridge monitoring, structural health LoRaWAN, energy harvesting bearing",
    },
    {
        "section": "E", "cpc": "E04C2/29", "domain": "Low-Carbon Building Materials",
        "title": "Phase-Change Geopolymer Precast Wall Panel",
        "concept": "a fly-ash geopolymer wall block embedding encapsulated salt-hydrate thermal storage",
        "feature": "micro-porous lightweight expanded clay aggregate isolating PCM volume swings",
        "prior_limitation": "spalling cracks during freeze-thaw cycles and high HVAC peak load",
        "novel_pivot": "basalt-fiber mesh skin keyed into graded acoustic honeycomb channels",
        "metric": "38% HVAC peak shaving, 65% less CO2", "base_score": 54, "boost": 16,
        "keywords": "geopolymer PCM wall, thermal mass concrete block, low carbon precast",
    },
    {
        "section": "E", "cpc": "E03B7/07", "domain": "Water Distribution Systems",
        "title": "Inline Hydro-Acoustic Leak-Locating Valve",
        "concept": "a municipal water main isolation valve triangulating pinhole leaks via transient pressure waves",
        "feature": "dual differential hydrophones correlated against ambient pump-noise adaptive filters",
        "prior_limitation": "false leak alerts caused by residential water-hammer valves closing",
        "novel_pivot": "edge wavelet signature classifier distinguishing continuous turbulent hiss within 1.5 m",
        "metric": "Sub-2-meter burst localization", "base_score": 52, "boost": 17,
        "keywords": "acoustic water leak detection, smart municipal valve, pressure transient",
    },
    {
        "section": "E", "cpc": "E21B36/00", "domain": "Geothermal Engineering",
        "title": "Closed-Loop Supercritical CO2 Borehole Exchanger",
        "concept": "a coaxial deep-well thermosyphon extracting baseload heat without fracking permeability",
        "feature": "vacuum-insulated inner riser sustaining natural density-driven thermosyphon circulation",
        "prior_limitation": "parasitic pump losses consuming 25% of net geothermal power",
        "novel_pivot": "helical phase-change fins along annulus bottom boosting convective film coefficient",
        "metric": "22% higher net thermal output", "base_score": 60, "boost": 15,
        "keywords": "closed loop geothermal, coaxial CO2 thermosyphon, wellbore heat exchanger",
    },
    # --- Section F: Mechanical Engineering & Thermal ---
    {
        "section": "F", "cpc": "F03D7/02", "domain": "Wind Turbine Mechanics",
        "title": "Individual Blade-Root Piezo Flap Damper",
        "concept": "an active trailing-edge micro-tab counteracting asymmetric rotor wind-shear loads",
        "feature": "blade-root fiber-Bragg strain sensor driving closed-loop micro-flap phase lead",
        "prior_limitation": "hydraulic pitch bearings wearing prematurely under turbulent yaw swings",
        "novel_pivot": "compliant bistable flexure hinge requiring zero lubricated sliding seals inside blade tip",
        "metric": "29% lower root bending fatigue", "base_score": 58, "boost": 16,
        "keywords": "active blade load damping, trailing edge microflap, wind fatigue reduction",
    },
    {
        "section": "F", "cpc": "F28D15/02", "domain": "Two-Phase Thermal Cooling",
        "title": "Manifold-Fed Vapor-Chamber GPU Cold Plate",
        "concept": "a direct-to-chip two-phase cooling block eliminating hotspot thermal runaway above 800 W",
        "feature": "laser-sintered hierarchical copper wicks paired with distributed liquid jet headers",
        "prior_limitation": "dry-out film boiling spiking silicon junction temperature above 95 C",
        "novel_pivot": "tapered capillary arterial return grooves segregated from cross-flow vapor exhaust slots",
        "metric": "0.04 C/W thermal resistance at 1 kW", "base_score": 60, "boost": 17,
        "keywords": "two phase GPU cold plate, manifold microchannel, vapor dryout prevention",
    },
    {
        "section": "F", "cpc": "F16K31/02", "domain": "Precision Fluid Control",
        "title": "Zero-Leak Piezo Proportional Servo Valve",
        "concept": "a flexure-suspended poppet valve regulating aerospace hydraulic pressure silently",
        "feature": "amplified piezo stack with closed-loop eddy-current position feedback at 2 kHz",
        "prior_limitation": "spool-valve internal bypass leakage and thermal viscosity hysteresis",
        "novel_pivot": "differential temperature-compensating invar bridge zeroing piezo drift across -40 to 125 C",
        "metric": "1.2 ms step response, zero static leak", "base_score": 56, "boost": 16,
        "keywords": "piezo hydraulic servo valve, flexure poppet, zero leakage valve",
    },
    {
        "section": "F", "cpc": "F16H49/00", "domain": "Mechanical Transmission",
        "title": "Composite-Flexspline Zero-Backlash Harmonic Drive",
        "concept": "a lightweight strain-wave gearbox for cobots eliminating metallic tooth fretting",
        "feature": "carbon-PEEK flexspline cup co-molded with hard-anodized involute conjugate crown",
        "prior_limitation": "torsional windup and flexspline fatigue cracks under impact stalls",
        "novel_pivot": "elliptical compliant-roller wave generator equalizing tooth root shear stress circumferentially",
        "metric": "41% lower inertia at 90 Nm peak torque", "base_score": 57, "boost": 17,
        "keywords": "strain wave harmonic drive, zero backlash actuator, composite flexspline",
    },
    # --- Section G: Physics, Computing & Optics ---
    {
        "section": "G", "cpc": "G06F9/50", "domain": "GPU Systems & AI Training",
        "title": "Headroom-Aware VRAM Safety Guard",
        "concept": "a closed-loop GPU allocator ceiling protecting desktop display compositors during training",
        "feature": "NVML free-VRAM telemetry coupled with factored 8-bit optimizer states and thermal pauses",
        "prior_limitation": "hard OOM crashes freezing host displays on 6 GB workstation GPUs",
        "novel_pivot": "proactive micro-batch accumulation halving before hitting a hard driver threshold",
        "metric": "Zero display-driver resets below 4.8 GB", "base_score": 53, "boost": 19,
        "keywords": "VRAM memory ceiling, mixed precision desktop guard, thermal cooldown training",
    },
    {
        "section": "G", "cpc": "G06N3/04", "domain": "AI Patent Verification",
        "title": "Multi-Pass Prior-Art Collision Verifier",
        "concept": "an invention evaluation architecture generating non-redundant patent novelty boosters",
        "feature": "mining explicit negative limitations in cited documents then querying live art before scoring",
        "prior_limitation": "LLMs hallucinating fake patent numbers or generic improvements already patented",
        "novel_pivot": "dual Patent-and-NPL verification gate stripping any pivot matching retrieved abstracts",
        "metric": "82% verified collision-free pivots", "base_score": 66, "boost": 17,
        "keywords": "patent novelty booster, prior art collision check, limitation mining AI",
    },
    {
        "section": "G", "cpc": "G06T7/20", "domain": "Neuromorphic Vision",
        "title": "Event-Camera High-Speed Micro-Drone SLAM",
        "concept": "a sparse asynchronous event-stream odometry pipeline avoiding motion blur in low light",
        "feature": "spiking voxel-grid time-surface fused with IMU pre-integration inside integer SRAM",
        "prior_limitation": "frame-based RGB cameras blurring above 12 m/s indoors",
        "novel_pivot": "adaptive refractory event-rate throttler preserving edge contrast under strobing LEDs",
        "metric": "0.8 cm drift per 10 m at 3.2 mW", "base_score": 61, "boost": 16,
        "keywords": "event camera SLAM, neuromorphic odometry, blur free drone navigation",
    },
    {
        "section": "G", "cpc": "G01S17/34", "domain": "Silicon Photonics & LiDAR",
        "title": "Chip-Scale FMCW Solid-State LiDAR Array",
        "concept": "an optical phased-array coherent transceiver measuring range and velocity per pixel",
        "feature": "thermo-optic phase shifters fed by narrow-linewidth external cavity laser on silicon nitride",
        "prior_limitation": "crosstalk interference from sunlight and neighboring LiDAR vehicles",
        "novel_pivot": "pseudo-random chirped phase modulation isolating adjacent vehicle beats in baseband DSP",
        "metric": "220 m range with sun-glare immunity", "base_score": 63, "boost": 16,
        "keywords": "FMCW silicon photonics LiDAR, optical phased array, chirp anti jamming",
    },
    {
        "section": "G", "cpc": "H04L9/00", "domain": "Post-Quantum Hardware Security",
        "title": "Side-Channel Masked ML-KEM Enclave Core",
        "concept": "a constant-time lattice post-quantum key encapsulation accelerator for IoT silicon",
        "feature": "first-order Boolean-to-arithmetic NTT masking reusing multiplier registers",
        "prior_limitation": "power-analysis template attacks leaking polynomial coefficients in 500 traces",
        "novel_pivot": "randomized dual-rail butterfly permutation shuffling NTT butterflies per session",
        "metric": "Over 10M traces side-channel resistance", "base_score": 62, "boost": 16,
        "keywords": "post quantum ML-KEM hardware, masked NTT side channel, lattice crypto enclave",
    },
    # --- Section H: Electricity & Semiconductors ---
    {
        "section": "H", "cpc": "H02M3/33", "domain": "Power Electronics",
        "title": "Bi-Directional GaN ZVS Solar Micro-Inverter",
        "concept": "a high-frequency gallium-nitride grid inverter eliminating bulky electrolytic capacitors",
        "feature": "active power decoupling across film capacitors via third-harmonic ripple port modulation",
        "prior_limitation": "electrolytic capacitor dry-out causing rooftop inverter failures after 7 years",
        "novel_pivot": "zero-voltage-switching boundary-mode valley tracker cutting switching loss at light load",
        "metric": "98.3% CEC efficiency, 25-year life", "base_score": 56, "boost": 17,
        "keywords": "GaN solar microinverter, electrolytic free power decoupling, ZVS switching",
    },
    {
        "section": "H", "cpc": "H01M10/48", "domain": "Battery Management Systems",
        "title": "Impedance-Pulse Lithium Plating Sentinel",
        "concept": "a BMS controller detecting metallic lithium dendrite onset during fast EV charging",
        "feature": "injecting multi-sine current perturbations via onboard active balancing MOSFETs",
        "prior_limitation": "voltage-and-temperature BMS reacting minutes after irreversible plating damage",
        "novel_pivot": "real-time imaginary-impedance slope tracker modulating charge pulse duty within 250 ms",
        "metric": "35% faster cold-weather safe charge", "base_score": 59, "boost": 18,
        "keywords": "EIS battery management, lithium plating detection, fast charge pulse BMS",
    },
    {
        "section": "H", "cpc": "H01Q3/26", "domain": "RF & Phased Arrays",
        "title": "Metasurface Liquid-Crystal 6G Beam-Steerer",
        "concept": "a planar flat-panel antenna steering millimeter-wave beams without lossy phase-shifter ICs",
        "feature": "anisotropic nematic liquid-crystal cavity biased across printed unit-cell varactors",
        "prior_limitation": "28 GHz phased arrays overheating and costing $800+ in active silicon RFICs",
        "novel_pivot": "overdrive-pulse bias shaping cutting beam-switching latency below 1.8 ms",
        "metric": "72% lower RF array DC power", "base_score": 61, "boost": 16,
        "keywords": "reconfigurable metasurface antenna, liquid crystal beam steerer, 6G phased array",
    },
    {
        "section": "H", "cpc": "H01L23/52", "domain": "Semiconductor Interconnects",
        "title": "Backside Ru-Airgap Power Delivery Network",
        "concept": "a buried power rail architecture routing current beneath active FinFET/GAA transistors",
        "feature": "ruthenium nano-via TSVs bounded by conformal SiCO low-k airgap spacers",
        "prior_limitation": "frontside IR voltage drop starving AI tensor cores at high clock density",
        "novel_pivot": "hybrid wafer-bonded thermal micro-vias venting junction heat directly to backside carrier",
        "metric": "31% lower IR drop & 14% routing area", "base_score": 64, "boost": 15,
        "keywords": "backside power delivery BSPDN, buried power rail ruthenium, IR drop semiconductor",
    },
    # --- Section Y: Emerging Cross-Sectional Climate & Sustainability ---
    {
        "section": "Y", "cpc": "Y02C20/40", "domain": "Carbon Capture",
        "title": "pH-Swing Electro-Membrane Air Contactor",
        "concept": "an ambient CO2 direct-air-capture stack regenerating amine sorbent electrically",
        "feature": "bipolar electrodialysis membrane stack shifting carbonate equilibria at room temperature",
        "prior_limitation": "thermal calcination swings wasting 2.1 GJ/ton CO2 in steam",
        "novel_pivot": "proton-coupled redox shuttle electrolyte eliminating oxygen evolution parasitic overpotential",
        "metric": "1.1 GJ/ton CO2 electrical energy", "base_score": 65, "boost": 17,
        "keywords": "electrochemical direct air capture, bipolar membrane pH swing, low energy DAC",
    },
    {
        "section": "Y", "cpc": "Y02E60/36", "domain": "Green Hydrogen",
        "title": "Zero-Iridium Hydrocarbon PEM Electrolyzer",
        "concept": "an acidic proton-exchange water electrolyzer operating dynamically on intermittent wind power",
        "feature": "cobalt-doped manganese oxide anode nanostructure embedded inside sulfonated polyarylene membrane",
        "prior_limitation": "scarce iridium catalyst loadings choking gigawatt electrolyzer manufacturing",
        "novel_pivot": "pulsed reverse-bias regeneration sweep dissolving transient cobalt passivation films",
        "metric": "95% less precious metal loading", "base_score": 63, "boost": 17,
        "keywords": "PGM free PEM electrolyzer, iridium reduction, green hydrogen membrane",
    },
    {
        "section": "Y", "cpc": "Y02E10/76", "domain": "Grid-Forming Clean Energy",
        "title": "Synthetic-Inertia Battery-Solar Grid Controller",
        "concept": "a decentralized inverter fleet stabilizing black-start microgrid frequency without spinning turbines",
        "feature": "virtual synchronous machine droop coupled with sub-cycle DC-bus supercapacitor buffer",
        "prior_limitation": "grid-following inverters tripping offline during sudden transmission fault dips",
        "novel_pivot": "fault-current-limiting virtual impedance switching cleanly within 0.4 ms of voltage sag",
        "metric": "Ride-through down to 5% grid voltage", "base_score": 57, "boost": 16,
        "keywords": "grid forming inverter, virtual synchronous machine, microgrid fault ride through",
    },
    {
        "section": "Y", "cpc": "Y02W30/84", "domain": "Circular Battery Recycling",
        "title": "Ultrasonic Organic-Acid Black-Mass Leacher",
        "concept": "a closed-loop hydrometallurgical battery recycling reactor recovering cathode salts directly",
        "feature": "citric-ascorbic acid leach assisted by dual-frequency cavitation horns at 55 C",
        "prior_limitation": "corrosive sulfuric acid streams generating toxic sulfate wastewater",
        "novel_pivot": "selective oxalate precipitation staged by real-time UV-Vis chelation spectroscopy",
        "metric": "97% Li/Co/Ni purity without mineral acid", "base_score": 60, "boost": 17,
        "keywords": "direct black mass recycling, organic acid battery leaching, closed loop cathode",
    },
]


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text).replace("\x00", " ")).strip()


def _scenario_group_id(scenario: dict) -> str:
    raw = f"{scenario['section']}::{scenario['cpc']}::{scenario['title']}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_scenario_conversations(scenario: dict, seed: int) -> list[dict]:
    """Build diverse, concise (<= 512 BPE token) single- and multi-turn conversations per domain scenario."""
    rng = random.Random(seed)
    sec = scenario["section"]
    cpc = scenario["cpc"]
    dom = scenario["domain"]
    title = scenario["title"]
    concept = scenario["concept"]
    feature = scenario["feature"]
    lim = scenario["prior_limitation"]
    pivot = scenario["novel_pivot"]
    metric = scenario["metric"]
    base = scenario["base_score"]
    boost = scenario["boost"]
    boosted = min(96, base + boost)
    kw = scenario["keywords"]

    tier = "Strong" if base >= 65 else "Moderate" if base >= 48 else "Crowded"

    pairs = [
        # 1. CPC & Domain classification + search query formulation
        (
            [
                f"Classify this invention by CPC and design a prior-art search plan: {title} — {concept} with {feature}.",
                f"What CPC codes and prior-art search terms fit a {title.lower()} using {feature}?",
                f"Map CPC classes and search queries for {concept} ({feature}).",
            ][rng.randrange(3)],
            [
                (
                    f"Domain: {dom} (CPC Section {sec}, Primary Subclass {cpc}). "
                    f"Core mechanism: {feature}. "
                    f"Run multi-pass patent and paper queries on: {kw}; pair functional synonyms to expose hidden prior art targeting {lim}."
                ),
                (
                    f"For {title} in {dom}, file search under CPC {cpc} (Section {sec}). "
                    f"Decompose searches around {feature}, querying {kw} alongside prior-art failure modes like {lim}."
                ),
                (
                    f"Primary CPC class: {cpc} ({dom}, Section {sec}). "
                    f"Focus prior-art searches on {kw} combined with terms describing {feature} overcoming {lim}."
                ),
            ][rng.randrange(3)],
            "patent_classify",
        ),
        # 2. Novelty evaluation & 102/103 diagnosis
        (
            [
                f"Evaluate the patentability and novelty score of my {title}: {concept} featuring {feature}. Prior devices suffer from {lim}.",
                f"/novelty {title}: {concept} with {feature} solving {lim}.",
                f"How novel is {concept} with {feature} if prior references already discuss the basic setup but suffer from {lim}?",
            ][rng.randrange(3)],
            [
                (
                    f"CPC {cpc} ({dom}) — Estimated Baseline Score: {base}/100 ({tier}). "
                    f"Under Section 102, basic motifs around {title.lower()} are crowded, but {feature} directly addresses {lim}. "
                    f"Under Section 103, lock down concrete parameters achieving {metric} so an examiner cannot treat it as obvious tuning."
                ),
                (
                    f"Patentability Assessment ({dom}, CPC {cpc}): Baseline Novelty {base}/100 ({tier}). "
                    f"Your distinguishing element ({feature}) avoids direct Section 102 anticipation where prior systems suffer {lim}, "
                    f"provided empirical results substantiate {metric} against Section 103 obviousness."
                ),
                (
                    f"Baseline Novelty Score: {base}/100 ({tier}) in {dom} ({cpc}). "
                    f"While general architectures exist, pairing {feature} to overcome {lim} with measurable {metric} forms a concrete inventive technical step."
                ),
            ][rng.randrange(3)],
            "patent_evaluate",
        ),
        # 3. Score boosting & engineering design-around
        (
            [
                f"My {title} scored {base}/100 because prior art overlaps with {concept}. How do I boost the novelty score?",
                f"Boost the patentability of {title}: prior references already try basic control yet fail on {lim}.",
                f"What verified differentiator raises a {base}/100 novelty score for {concept}?",
            ][rng.randrange(3)],
            [
                (
                    f"Projected Boost: {base} -> {boosted}/100 (+{boost} pts, CPC {cpc}). "
                    f"Integrate {pivot} anchored to {metric}. "
                    f"That exploits the prior-art gap around {lim}, defeats single-reference Section 102 overlap, and supports non-obvious synergistic claims under Section 103."
                ),
                (
                    f"To lift {title} from {base}/100 to ~{boosted}/100 (+{boost} pts), anchor the design on {pivot}. "
                    f"Solving {lim} with verified {metric} turns a predictable combination into a protectable technical improvement under CPC {cpc}."
                ),
                (
                    f"Target Novelty Boost (+{boost} pts -> {boosted}/100 in {cpc}): add {pivot} delivering {metric}. "
                    f"Because prior references leave {lim} unresolved, verify zero abstract collision on this closed-loop constraint before filing."
                ),
            ][rng.randrange(3)],
            "patent_boost",
        ),
        # 4. Claim framing & 101/112 readiness
        (
            [
                f"Draft an independent claim core for a {title} solving {lim} via {pivot}.",
                f"How do I frame patent claims for {concept} so they satisfy Section 101 and 112?",
            ][rng.randrange(2)],
            [
                (
                    f"Claim Structure (CPC {cpc}): A system for {dom.lower()} comprising: (1) {feature}; and "
                    f"(2) {pivot} configured to mitigate {lim}, achieving {metric}. "
                    f"Support exact materials, tolerances, and control loops in dependent claims to satisfy Section 112 enablement."
                ),
                (
                    f"Independent Claim Core ({cpc}): Apparatus comprising {concept}, coupled to {feature} and {pivot} so as to suppress {lim} and achieve {metric}. "
                    f"Tying the limitation directly to measurable physical improvement strengthens Section 101 eligibility and Section 112 clarity."
                ),
            ][rng.randrange(2)],
            "patent_claims",
        ),
        # 5. Strategic filing / FTO / NPL check
        (
            [
                f"Besides patents, what non-patent prior art and filing risks matter for {title} ({cpc})?",
                f"Compare patenting vs trade secret and prior-art risks for {title} solving {lim}.",
            ][rng.randrange(2)],
            [
                (
                    f"For {dom} ({cpc}), screen OpenAlex peer-reviewed literature, arXiv preprints, and open-source code on {kw} alongside Google Patents. "
                    f"If competitors can inspect {pivot} in shipped products, file a provisional before public demos rather than keeping it as a trade secret."
                ),
                (
                    f"In {dom} ({cpc}), run an FTO screen on unexpired patents around {kw} plus non-patent papers in OpenAlex and arXiv. "
                    f"Protect hidden internal parameters as trade secrets, while patenting the verifiable outward mechanism achieving {metric}."
                ),
            ][rng.randrange(2)],
            "patent_strategy",
        ),
    ]

    # 6. Multi-turn evaluate -> boost coaching dialogue
    multi = {
        "messages": [
            {
                "role": "user",
                "content": f"/patent {title}: {concept} with {feature}.",
            },
            {
                "role": "assistant",
                "content": (
                    f"CPC: {cpc} ({dom}). Baseline Novelty: {base}/100 ({tier}). "
                    f"Prior art overlaps the core architecture, while {lim} remains an open technical weakness."
                ),
            },
            {
                "role": "user",
                "content": "How can I push this above 70/100?",
            },
            {
                "role": "assistant",
                "content": (
                    f"Add {pivot} targeting {metric}. Verified free of direct abstract collisions, this lifts projected novelty to {boosted}/100 under Section 103."
                ),
            },
        ],
        "source": "patent_multiturn",
        "group_id": _scenario_group_id(scenario),
    }

    records = []
    gid = _scenario_group_id(scenario)
    for user_q, ans, src in pairs:
        records.append(
            {
                "messages": [{"role": "user", "content": user_q}, {"role": "assistant", "content": ans}],
                "source": src,
                "group_id": gid,
            }
        )
    records.append(multi)
    return records


def _build_variation_scenarios() -> list[dict]:
    """Generate cross-domain sub-variant combinations across all 9 CPC sections for rich coverage."""
    cross_pairs = [
        ("A", "A61N1/36", "Neurostimulation Implants", "Closed-Loop Vagus Nerve Bio-Stimulator",
         "an implantable neural stimulator adapting pulse train duty to real-time ECG heart-rate variability",
         "artifact-blanked differential front-end sampling evoked compound action potentials within 150 us",
         "battery depletion and vocal-cord side effects from continuous fixed stimulation",
         "phase-locked respiratory-gating controller firing pulses strictly during expiratory vagal peaks",
         "52% lower stimulation charge per day", 58, 17, "closed loop vagus stimulator, bioelectronic implant, evoked action potential"),
        ("A", "A01C23/04", "Smart Irrigation", "Subsurface Ultrasonic Root-Zone Irrigator",
         "a buried drip emitter pulsing water only when dielectric soil moisture drops past crop wilting threshold",
         "time-domain reflectometry probe embedded inside an anti-siphon ultrasonic unclogging nozzle",
         "mineral salt crusting and root intrusion blocking buried drip emitters",
         "dual-frequency acoustic cavitation pulse dislodging root tips before each irrigation burst",
         "zero emitter clogs over 3 seasons", 51, 18, "ultrasonic drip emitter, subsurface TDR irrigation, smart agriculture"),
        ("B", "B60W60/00", "Autonomous Vehicles", "Radar-Thermal Adverse-Weather Planner",
         "an off-road autonomous vehicle planner fusing 4D imaging radar with uncooled LWIR thermal cameras",
         "cross-modal evidential occupancy grid down-weighting LiDAR dust backscatter dynamically",
         "heavy fog, snow, and quarry dust blinding optical perception stacks",
         "doppler-chirp road-surface roughness observer scaling tire-friction braking margins continuously",
         "64% shorter stopping error in dense fog", 55, 16, "4D imaging radar thermal fusion, adverse weather AV, evidential occupancy"),
        ("B", "B01D61/02", "Desalination Membranes", "Charge-Mosaic Osmotic Brine Concentrator",
         "a zero-liquid-discharge desalination membrane stage extracting lithium alongside fresh water",
         "crown-ether functionalized graphene-oxide nanochannels passing Li+ 40x faster than Mg2+",
         "membrane gypsum scaling and high osmotic pressure energy demand",
         "polarity-reversing pulsed electro-dialysis cycle stripping divalent scale every 20 minutes",
         "91% lithium recovery from geothermal brine", 64, 17, "lithium selective membrane, zero liquid discharge, graphene nanochannel"),
        ("C", "C07D487/04", "Medicinal Chemistry", "Covalent BTK Degrader PROTAC Linker",
         "a heterobifunctional small-molecule degrader recruiting cereblon E3 ligase selectively",
         "spirocyclic rigidified linker stabilizing ternary complex cooperativity above 8.5",
         "poor oral bioavailability and hook-effect loss in flexible PEG linkers",
         "fluorinated bioisosteric exit-vector tuning reducing efflux ratio below 1.4",
         "12x oral exposure with sub-nanomolar DC50", 65, 16, "PROTAC rigidified spiro linker, cereblon degrader, oral bioavailability"),
        ("C", "C04B28/04", "Sustainable Metallurgy & Cement", "Carbonated Steel-Slag Mineral Binder",
         "a structural concrete binder curing steel-mill BOF slag with captured flue-gas CO2",
         "mechanochemical grinding activator exposing reactive dicalcium silicate surfaces in ambient mist",
         "slow early 7-day compressive strength gain compared to Portland clinker",
         "seeded nano-calcite nucleation suspension accelerating carbonate crystal bridging in 24 hours",
         "38 MPa 24-hour strength, net-negative CO2", 59, 17, "CO2 cured slag binder, carbon negative cement, mechanochemical activation"),
        ("D", "D04H1/43", "Filtration Nonwovens", "Triboelectric Virus-Trap HEPA Mask Media",
         "a reusable melt-blown polypropylene-nylon respirator web sustaining electrostatic filtration",
         "barium-titanate piezoelectric fiber core recharging dipole charge from normal breathing flexure",
         "humid exhalation neutralizing static electret charge within 4 hours",
         "hydrophobic fluorosilane-free beeswax-carnauba nano-crust shielding polarized dipole nodes",
         "99.2% viral aerosol capture after steaming", 56, 17, "triboelectric respirator filter, self charging electret nonwoven, reusable HEPA"),
        ("D", "D21C11/00", "Biorefinery & Paper", "Microwave-Eutectic Cellulose Fractionator",
         "a closed-loop paper-mill digester separating pure cellulose pulp from intact native lignin",
         "recyclable choline-chloride lactic-acid deep eutectic solvent heated volumetrically at 2.45 GHz",
         "dark condensed lignin fouling high-value carbon-fiber precursors",
         "continuous flash-vacuum acetone extraction stripping solvent for 98% cycle reuse",
         "94% uncondensed lignin yield in 15 min", 62, 16, "deep eutectic pulping, microwave lignin fractionation, green paper mill"),
        ("E", "E02D27/42", "Marine Foundations", "Suction-Bucket Offshore Wind Anchor",
         "a low-noise seabed suction caisson securing floating wind turbines in layered clay-sand soils",
         "helical internal jetting ring fluidizing dense sand lenses only during downward penetration",
         "hydraulic piping blowout stalling caisson seating halfway down",
         "distributed optical fiber pore-pressure ring throttling vent valves dynamically per quadrant",
         "78 dB quieter than pile driving", 58, 16, "suction bucket caisson, offshore wind foundation, pore pressure control"),
        ("E", "E04F15/18", "Smart Acoustic Flooring", "Metamaterial Sub-Floor Impact Isolator",
         "a modular building subfloor tile blocking low-frequency footstep thuds under 100 Hz",
         "tuned silicone-weighted steel local resonators embedded inside recycled rubber matrix",
         "thick foam underlays failing completely below 150 Hz in timber buildings",
         "graded dual-bandpass nested Helmholtz cavity absorber tuned to 45 Hz and 85 Hz",
         "19 dB impact-noise attenuation gain", 60, 16, "acoustic metamaterial floor, low frequency footstep isolation, mass timber"),
        ("F", "F25B21/00", "Solid-State Refrigeration", "Elastocaloric NiTi-Wire Cooling Bundle",
         "a refrigerant-free solid-state heat pump flexing superelastic nickel-titanium alloy wires",
         "regenerative heat-recovery water-glycol counterflow alternating between strained and relaxed beds",
         "functional fatigue fracture ruining SMA wire bundles before 1 million cycles",
         "electro-polished gradient titanium-oxide compression skin limiting crack nucleation",
         "COP 4.1 with zero F-gas refrigerants", 61, 17, "elastocaloric NiTi heat pump, solid state cooling, SMA fatigue skin"),
        ("F", "F02C7/18", "Propulsion & Turbines", "Additively Printed Transpiration Turbine Blade",
         "a nickel-superalloy gas turbine airfoil bled with micro-lattice surface cooling pores",
         "gyroid internal cooling passages graded by local leading-edge stagnation heat flux",
         "laser-drilled film cooling holes tripping boundary-layer drag and thermal-barrier spalling",
         "self-clearing acoustic purge chambers preventing volcanic ash plugging pores",
         "140 K hotter turbine inlet margin", 63, 15, "transpiration cooled turbine blade, gyroid additive cooling, thermal barrier"),
        ("G", "G06F16/33", "Hybrid Neural-Symbolic Search", "Citation-Grounded Patent Retrieval Ranker",
         "a multi-vector retrieval engine scoring patent claims separately from scientific abstracts",
         "late-interaction token alignment weighted by dependency-parsed claim limitations",
         "dense embeddings conflating broad background terminology with actual claim scope",
         "CPC-section prior boosting paired with temporal-unpenalized validity windows",
         "37% higher recall@10 on blocking claims", 62, 16, "claim aware patent retrieval, dense sparse ranking, limitation parser"),
        ("G", "G02B5/18", "Computational Optics", "Metalens Achromatic Endo-Microscope",
         "a sub-millimeter flat diffractive optical tip imaging living tissue in full RGB focus",
         "dispersive titanium-dioxide nanopillar meta-atoms engineered via adjoint topology optimization",
         "severe chromatic focal shift blurring broadband fluorescence endoscopy",
         "hybrid stacked dual-layer phase-plate canceling axial chromatic aberration from 450 to 680 nm",
         "3.2x thinner probe head than GRIN lenses", 63, 16, "achromatic metalens endoscope, TiO2 nanopillar optics, flat diffraction lens"),
        ("H", "H01L31/04", "Tandem Photovoltaics", "All-Perovskite Silicon Passivated Tandem Cell",
         "a monolithic two-terminal tandem solar cell converting blue and infrared spectra cleanly",
         "self-assembled carbazole phosphonic-acid monolayer passivating rough silicon pyramids",
         "halide phase segregation under heat and bias degrading output within 500 hours",
         "2D butylammonium-iodide grain-boundary cap fused with atomic-layer tin-oxide barrier",
         "31.4% stabilized efficiency, damp-heat pass", 62, 16, "perovskite silicon tandem, SAM passivation, halide stability solar"),
        ("H", "H04B10/11", "Optical Wireless", "Free-Space Optical Drone Relay Transceiver",
         "a mobile gimbaled 1550 nm laser link maintaining gigabit backhaul between disaster zones",
         "quad-photodiode fine-steering mirror tracking beacon spot inside 100 us loops",
         "atmospheric scintillation fading breaking link synchronization continuously",
         "hybrid RF-backup rate-adaptive LDPC interleaver buffering bursts up to 80 ms fade",
         "10 Gbps over 12 km turbulent link", 56, 17, "free space optical drone link, fast steering beacon, hybrid FSO RF"),
        ("Y", "Y02P20/58", "Green Ammonia Synthesis", "Membrane-Reactor Low-Pressure Ammonia Cell",
         "a modular distributed reactor converting renewable H2 and air N2 to fertilizer at 15 bar",
         "ruthenium-barium-hydride catalyst paired with selective molten-salt ammonia sweep",
         "Haber-Bosch plants requiring 200 bar pressure and massive centralized fossil heat",
         "in-situ electrochemical hydrogen pumping driving surface nitrogen hydrogenation past equilibrium",
         "70% smaller modular plant footprint", 64, 17, "low pressure ammonia synthesis, electrochemical Haber Bosch, green fertilizer"),
        ("Y", "Y02A40/14", "Climate-Resilient Agriculture", "Biochar-Hydrogel Drought Seed Coating",
         "a dryland crop seed pellet retaining monsoon moisture around germinating roots",
         "pyrolyzed rice-husk biochar cross-linked with alginate potassium-polyacrylate gel",
         "synthetic acrylic hydrogels leaching microplastics into topsoil",
         "calcium-pectinate enzymatic coat timing water release strictly at 18 C soil temperature",
         "44% higher germination under 14-day drought", 55, 17, "biodegradable hydrogel seed coat, biochar moisture matrix, drought resilience"),
    ]
    out = []
    for item in cross_pairs:
        out.append({
            "section": item[0], "cpc": item[1], "domain": item[2], "title": item[3],
            "concept": item[4], "feature": item[5], "prior_limitation": item[6],
            "novel_pivot": item[7], "metric": item[8], "base_score": item[9],
            "boost": item[10], "keywords": item[11],
        })
    return out


def _is_legacy_identity_prompt(text: str) -> bool:
    low = _normalize_text(text).lower().rstrip("?!. ")
    return any(
        phrase in low
        for phrase in (
            "who are you",
            "what is your name",
            "introduce yourself",
            "tell me who you are",
            "what can you help me with",
            "what should i call you",
            "hello robbie",
            "hey robbie",
            "good morning",
        )
    )


def load_curated_patent_dialogues() -> list[dict]:
    path = ROOT / "data/curated/patent_research_curated.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for item in items:
        weight = int(item.get("weight", 4))
        msgs = item.get("conversation", [])
        if msgs:
            out.append({"messages": msgs, "weight": weight, "source": "patent_curated"})
            continue
        ans = _normalize_text(item.get("answer", ""))
        for q in item.get("questions", []):
            qn = _normalize_text(q)
            if qn and ans:
                out.append({
                    "messages": [{"role": "user", "content": qn}, {"role": "assistant", "content": ans}],
                    "weight": weight,
                    "source": "patent_curated",
                })
    return out


def load_core_replay_conversations() -> list[dict]:
    """Load Robbie core everyday chat and computer knowledge replay items (excluding stale identity)."""
    out = []
    for fname, source, weight in [
        ("chat_basics.json", "chat_basics", 2),
        ("robbie_50m_curated.json", "robbie_curated", 1),
    ]:
        p = ROOT / "data/curated" / fname
        if p.is_file():
            for item in json.loads(p.read_text(encoding="utf-8")):
                msgs = item.get("conversation", [])
                if msgs and not _is_legacy_identity_prompt(msgs[0].get("content", "")):
                    out.append({"messages": msgs, "weight": weight, "source": source})

    comp_path = ROOT / "data/curated/computer_answers.json"
    if comp_path.is_file():
        for item in json.loads(comp_path.read_text(encoding="utf-8")):
            ans = _normalize_text(item.get("answer", ""))
            for q in item.get("questions", [])[:4]:
                qn = _normalize_text(q)
                if qn and ans and not _is_legacy_identity_prompt(qn):
                    out.append({
                        "messages": [{"role": "user", "content": qn}, {"role": "assistant", "content": ans}],
                        "weight": 1,
                        "source": "computer_answers",
                    })
    return out


def build_dataset(args: argparse.Namespace) -> dict:
    rng = random.Random(args.seed)
    tokenizer_path = ROOT / "checkpoints/bpe_stage1_vocab.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer missing: {tokenizer_path}")
    tokenizer = BPETokenizer.load(tokenizer_path)

    all_scenarios = ALL_DOMAIN_SCENARIOS + _build_variation_scenarios()
    # Deterministic leak-free scenario-level holdout: ~10% of entire domain scenarios go strictly to val/test
    scenarios_shuffled = list(all_scenarios)
    rng.shuffle(scenarios_shuffled)
    n_holdout = max(4, round(len(scenarios_shuffled) * 0.10))
    val_scenarios = scenarios_shuffled[:n_holdout]
    train_scenarios = scenarios_shuffled[n_holdout:]

    train_records: list[dict] = []
    val_records: list[dict] = []
    skipped_overflow = 0

    def _encode_item(messages: list[dict], source: str, weight: int = 1, target_bucket: list[dict] | None = None):
        nonlocal skipped_overflow
        encoded = encode_conversation(messages, tokenizer, args.context, assistant_eos=True)
        if not encoded:
            skipped_overflow += 1
            return
        dest = train_records if target_bucket is None else target_bucket
        for ex in encoded:
            ex["source"] = source
            for _ in range(weight):
                dest.append({"tokens": ex["tokens"], "answer_start": ex["answer_start"], "source": source})

    # 1. Hand-curated patent dialogues -> train (plus 1 clean held-out copy of select multi-turn)
    curated_patent = load_curated_patent_dialogues()
    for item in curated_patent:
        _encode_item(item["messages"], item["source"], weight=item["weight"], target_bucket=train_records)

    # 2. Procedural cross-domain scenarios (augmented across phrasings & target repeats up to target patent count)
    # Each train scenario generates 6 distinct tasks -> 49 * 6 = ~294 base items.
    # Repeat balanced multi-task cycles with varied prompt wrappers to reach ~6,800-7,500 high-signal patent examples.
    prompt_variants_per_task = {
        "patent_classify": [
            lambda s: f"Give CPC classification and prior-art search strategy for {s['title']}: {s['concept']} using {s['feature']}.",
            lambda s: f"Which CPC codes fit {s['concept']} ({s['feature']})?",
            lambda s: f"Decompose {s['title']} for patent prior-art searching across patents and papers.",
        ],
        "patent_evaluate": [
            lambda s: f"/patent {s['title']}: {s['concept']} using {s['feature']} to prevent {s['prior_limitation']}.",
            lambda s: f"/novelty {s['title']} ({s['concept']} with {s['feature']}).",
            lambda s: f"Score the patentability and Section 102/103 risk of {s['concept']} featuring {s['feature']}.",
            lambda s: f"Evaluate novelty for a project in {s['domain']}: {s['concept']} achieving {s['metric']}.",
        ],
        "patent_boost": [
            lambda s: f"How do I boost the {s['base_score']}/100 novelty score of {s['title']} when prior art hits {s['concept']}?",
            lambda s: f"Suggest a verifiable engineering differentiator to boost {s['title']} above 70/100 against {s['prior_limitation']}.",
            lambda s: f"My {s['domain']} invention only scored {s['base_score']}/100. Give a strong patent design-around pivot.",
        ],
        "patent_claims": [
            lambda s: f"Draft a concise independent claim core for {s['title']} using {s['novel_pivot']} ({s['metric']}).",
            lambda s: f"How should I anchor Section 101 and 112 claims for {s['title']}?",
        ],
        "patent_strategy": [
            lambda s: f"What NPL prior-art sources and filing trade-offs apply to {s['title']} ({s['cpc']})?",
            lambda s: f"Should {s['title']} be patented or kept as a trade secret?",
        ],
    }

    for sc_list, bucket, repeats in [(train_scenarios, train_records, args.patent_repeats), (val_scenarios, val_records, 1)]:
        for sc in sc_list:
            for r_idx in range(repeats):
                convs = _build_scenario_conversations(
                    sc, seed=args.seed + r_idx * 131 + int(_scenario_group_id(sc)[:8], 16) % 997
                )
                for conv in convs:
                    src = conv["source"]
                    msgs = conv["messages"]
                    # Vary single-turn prompt wording cleanly across repeats for robustness
                    if r_idx > 0 and src in prompt_variants_per_task and len(msgs) == 2:
                        alt_fn = prompt_variants_per_task[src][r_idx % len(prompt_variants_per_task[src])]
                        msgs = [{"role": "user", "content": alt_fn(sc)}, msgs[1]]
                    _encode_item(msgs, src, weight=1, target_bucket=bucket)

    # 3. General Robbie core & instruction replay from existing checkpoints' curriculum
    for item in load_core_replay_conversations():
        _encode_item(item["messages"], item["source"], weight=item["weight"], target_bucket=train_records)

    base_train_path = ROOT / "data/processed/chat_300m_v1/answers/train.pt"
    base_val_path = ROOT / "data/processed/chat_300m_v1/answers/validation.pt"
    if base_train_path.is_file() and args.general_replay > 0:
        base_train = torch.load(base_train_path, map_location="cpu", weights_only=True)
        idx_pool = list(range(len(base_train)))
        rng.shuffle(idx_pool)
        added = 0
        for idx in idx_pool:
            if added >= args.general_replay:
                break
            ex = base_train[idx]
            if len(ex["tokens"]) <= args.context + 1:
                train_records.append({
                    "tokens": ex["tokens"],
                    "answer_start": ex["answer_start"],
                    "source": f"replay_{ex.get('source', 'general')}",
                })
                added += 1

    if base_val_path.is_file():
        base_val = torch.load(base_val_path, map_location="cpu", weights_only=True)
        for ex in base_val[:args.general_val_replay]:
            if len(ex["tokens"]) <= args.context + 1:
                val_records.append({
                    "tokens": ex["tokens"],
                    "answer_start": ex["answer_start"],
                    "source": f"val_replay_{ex.get('source', 'general')}",
                })

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    ans_dir = args.output_dir / "answers"
    ans_dir.mkdir(parents=True, exist_ok=True)
    train_path = ans_dir / "train.pt"
    val_path = ans_dir / "validation.pt"
    test_path = ans_dir / "test.pt"

    test_records = val_records[: min(300, len(val_records))]
    torch.save(train_records, train_path)
    torch.save(val_records, val_path)
    torch.save(test_records, test_path)

    manifest = {
        "format_version": FORMAT_VERSION,
        "dialogue_format": "assistant-eos-v1",
        "context": args.context,
        "objective": "assistant_sft_patent_all_domains",
        "tokenizer_sha256": digest_file(tokenizer_path),
        "held_out_scenarios": [s["title"] for s in val_scenarios],
        "skipped_overflow": skipped_overflow,
        "splits": {
            "train": {
                "examples": len(train_records),
                "sha256": digest_file(train_path),
                "sources": dict(Counter(s.get("source", "unknown") for s in train_records)),
            },
            "validation": {
                "examples": len(val_records),
                "sha256": digest_file(val_path),
                "sources": dict(Counter(s.get("source", "unknown") for s in val_records)),
            },
            "test": {
                "examples": len(test_records),
                "sha256": digest_file(test_path),
            },
        },
    }
    (ans_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/patent_300m_v1")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--patent-repeats", type=int, default=16,
                        help="Number of phrased multi-task cycles per training domain scenario")
    parser.add_argument("--general-replay", type=int, default=6200,
                        help="Number of general chat_300m_v1 examples mixed into training")
    parser.add_argument("--general-val-replay", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_dataset(args)
    tr = manifest["splits"]["train"]
    va = manifest["splits"]["validation"]
    print(f"Prepared Patent SFT Curriculum in {args.output_dir / 'answers'}:")
    print(f"  Train:      {tr['examples']:,} examples -> {tr['sources']}")
    print(f"  Validation: {va['examples']:,} examples -> {va['sources']}")
    print(f"  Overflow skipped: {manifest['skipped_overflow']}")
    print(f"  Held-out validation scenarios ({len(manifest['held_out_scenarios'])}): {manifest['held_out_scenarios']}")


if __name__ == "__main__":
    main()
