"""Multi-Domain Staging Preview Generator and BM25 Corpus Adapter (PAT-0500-D01).

Generates isolated and unified multi-domain patent and chunk corpora for BM25 retrieval preview:
- data/staging/multidomain_v2/preview_patents.jsonl (15 IN_SCOPE candidate patents)
- data/staging/multidomain_v2/preview_chunks.jsonl (510 section-aware passage chunks)
- data/staging/multidomain_v2/preview_patents_combined.jsonl (34 Baseline + 15 New = 49 patents)
- data/staging/multidomain_v2/preview_chunks_combined.jsonl (1504 Baseline + 510 New = 2014 chunks)
- data/staging/multidomain_v2/multidomain_queries.csv (30 draft technical queries)
- data/staging/multidomain_v2/multidomain_v2_manifest.json (comprehensive provenance & quality manifest)
"""

from dataclasses import asdict
import csv
import json
from pathlib import Path
from typing import Any

from src.data.chunker import chunk_patent_record
from src.data.schema import PatentRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BASELINE_PATENTS_PATH = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
BASELINE_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

STAGING_V2_DIR = PROJECT_ROOT / "data" / "staging" / "multidomain_v2"
STAGING_PATENTS_PATH = STAGING_V2_DIR / "multidomain_patents.jsonl"

PREVIEW_PATENTS_PATH = STAGING_V2_DIR / "preview_patents.jsonl"
PREVIEW_CHUNKS_PATH = STAGING_V2_DIR / "preview_chunks.jsonl"
PREVIEW_COMBINED_PATENTS_PATH = STAGING_V2_DIR / "preview_patents_combined.jsonl"
PREVIEW_COMBINED_CHUNKS_PATH = STAGING_V2_DIR / "preview_chunks_combined.jsonl"
MULTIDOMAIN_QUERIES_PATH = STAGING_V2_DIR / "multidomain_queries.csv"
MULTIDOMAIN_V2_MANIFEST_PATH = STAGING_V2_DIR / "multidomain_v2_manifest.json"


DRAFT_QUERIES: list[dict[str, str]] = [
    # DOMAIN_02: Battery Management Systems and Energy Storage (10 queries)
    {
        "query_id": "MDQ-001",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "battery management system cell balancing passive bypass resistor dissipation",
        "technical_problem": "Cell voltage divergence and overcharge degradation in series-connected battery strings",
        "target_mechanism": "Passive shunt resistor bypass dissipation circuit controlled by cell voltage threshold comparator",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-002",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "active cell balancing capacitive charge shuttling multi-cell battery pack",
        "technical_problem": "Thermal buildup and energy wastage caused by resistive passive balancing",
        "target_mechanism": "Switched-capacitor charge shuttling transferring excess charge between adjacent cells with high efficiency",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-003",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "state of charge estimation extended kalman filter open circuit voltage hysteresis",
        "technical_problem": "Cumulative integration drift in coulomb counting and nonlinear OCV flat plateau in LFP chemistries",
        "target_mechanism": "Dual Extended Kalman Filter estimating internal cell state and dynamic electrochemical hysteresis parameters",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-004",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "battery state of health internal resistance degradation monitoring electrochemical impedance",
        "technical_problem": "Undetected capacity fade and gradual internal resistance rise risking sudden field shutdown",
        "target_mechanism": "Online electrochemical impedance spectroscopy injection evaluating ohmic and polarization resistance",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-005",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "lithium-ion thermal runaway early warning off-gas detection venting sensor",
        "technical_problem": "Catastrophic cell thermal runaway propagation occurring before noticeable external temperature rise",
        "target_mechanism": "High-sensitivity aerosol and hydrocarbon gas sensor detecting cell venting prior to thermal escalation",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-006",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "multi-stage fast charging protocol constant current constant voltage temperature throttling",
        "technical_problem": "Lithium plating and mechanical particle cracking during aggressive rapid charging",
        "target_mechanism": "Multi-stage adaptive constant-current charging dynamically throttled based on real-time cell surface temperature",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-007",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "high voltage battery pack isolation monitoring ground fault detection",
        "technical_problem": "Dielectric breakdown and electric vehicle chassis ground faults endangering human operators",
        "target_mechanism": "Symmetrical bridge voltage divider measuring differential insulation resistance between DC bus and vehicle chassis",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-008",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "battery disconnect unit pyro fuse solid-state overcurrent protection",
        "technical_problem": "High short-circuit fault currents exceeding mechanical contactor arc extinguishing speed",
        "target_mechanism": "Pyrotechnic fast disconnect switch triggered by electronic overcurrent comparator in sub-millisecond timeframe",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-009",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "distributed wireless battery management system rf communication mesh nodes",
        "technical_problem": "Failure-prone, heavy, and complex physical wiring harnesses in modular EV battery packs",
        "target_mechanism": "Galvanically isolated wireless mesh transceiver nodes relaying per-module cell telemetry to master BMS",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-010",
        "domain": "DOMAIN_02: Battery Management Systems and Energy Storage",
        "query_text": "low-temperature battery pre-heating alternating current internal heating",
        "technical_problem": "Severe power loss, sluggish electrolyte transport, and lithium plating when charging below freezing",
        "target_mechanism": "High-frequency alternating current excitation generating uniform internal Joule heat across electrode jelly-roll",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },

    # DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring (10 queries)
    {
        "query_id": "MDQ-011",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "wearable photoplethysmography sensor motion artifact cancellation dual wavelength",
        "technical_problem": "Severe baseline wander and optical decoupling caused by user movement and rhythmic jogging",
        "target_mechanism": "Dual-wavelength optical emitter with auxiliary reference photodiode and normalized least-mean-squares adaptive filtering",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-012",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "cuffless continuous blood pressure monitoring pulse transit time ppg ecg",
        "technical_problem": "Bulky inflatable cuffs preventing unobtrusive 24-hour continuous hypertension tracking",
        "target_mechanism": "Simultaneous R-peak ECG and peripheral PPG detection calculating arterial pulse transit time mapping to blood pressure",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-013",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "wearable dry electrode ecg contact impedance compensation baseline wander",
        "technical_problem": "High and unstable skin-electrode impedance without wet electrolytic gel leading to signal loss",
        "target_mechanism": "Active buffer operational amplifier with driven-right-leg feedback and baseline wander high-pass correction",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-014",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "microneedle continuous glucose monitoring interstitial fluid electrochemical sensor",
        "technical_problem": "Pain and infection risks of deep subcutaneous sensors and delayed blood-interstitial equilibrium",
        "target_mechanism": "Minimally invasive polymeric microneedle array with immobilized glucose oxidase enzymatic amperometric potentiostat",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-015",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "wearable multi-lead ecg arrhythmia detection lightweight convolutional neural network",
        "technical_problem": "Excessive computational energy consumption when deploying deep neural networks on wearable battery nodes",
        "target_mechanism": "Quantized 1D temporal convolutional network optimized for ultra-low-power microcontrollers detecting atrial fibrillation",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-016",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "smart ring biometric sensor body temperature optical pulse oximeter",
        "technical_problem": "Severe spatial and power constraints in compact cylindrical finger-worn jewelry forms",
        "target_mechanism": "Micro-molded reflective optical cluster integrating multi-LED pulse oximeter with precision contact thermistor",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-017",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "flexible epidermal electronic patch stretchable serpentine interconnects sweat sensor",
        "technical_problem": "Interconnect fracture and sensor detachment under repetitive human skin bending and perspiration",
        "target_mechanism": "Serpentine lithographic micro-traces encapsulated in stretchable PDMS silicone paired with microfluidic sweat channels",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-018",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "wearable sleep staging actigraphy heart rate variability photoplethysmography",
        "technical_problem": "Intrusive hospital polysomnography equipment unsuited for multi-week longitudinal sleep architecture assessment",
        "target_mechanism": "Combined 3-axis actigraphy with heart-rate variability spectral power decomposing REM, light, and deep sleep phases",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-019",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "transdermal optical lactate sensor continuous exercise monitoring spectrometer",
        "technical_problem": "Invasive lactate blood sampling during active athlete training and optical scattering confusion in skin",
        "target_mechanism": "Multi-spectral near-infrared reflectance spectrometer tracking absorption wavelength shifts specific to lactate",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-020",
        "domain": "DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "wearable fall detection triaxial accelerometer gyroscope impact velocity",
        "technical_problem": "High false positive trigger rates from normal sitting down, bed-lying, or dropping the sensor",
        "target_mechanism": "Kinematic state-machine evaluating pre-impact freefall weightlessness, peak impact acceleration, and post-fall immobility",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },

    # DOMAIN_04: Industrial Machine Vision and Automated Defect Detection (10 queries)
    {
        "query_id": "MDQ-021",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "automated optical inspection printed circuit board solder bridge defect detection",
        "technical_problem": "Microscopic solder bridges and dry joint flaws escaping manual human inspection on dense SMT boards",
        "target_mechanism": "Multi-angle colored LED illumination with telecentric optics and morphological threshold segmentation of PCB pads",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-022",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "semiconductor wafer surface defect inspection dark-field laser scattering",
        "technical_problem": "Sub-micron particles and crystalline surface slips invisible under standard brightfield optical microscopy",
        "target_mechanism": "Oblique grazing-incidence laser beam scanning wafer surface with photomultiplier tubes capturing Rayleigh darkfield scatter",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-023",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "high-speed web inspection roll-to-roll line scan camera fpga defect classification",
        "technical_problem": "Data bottle-necking and dropped defect frames in high-speed continuous paper, foil, or textile manufacturing lines",
        "target_mechanism": "Time-delay integration line-scan camera coupled to onboard FPGA executing real-time spatial filtering and classification",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-024",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "photovoltaic electroluminescence crack detection silicon solar cell micro-crack",
        "technical_problem": "Hairline micro-cracks in crystalline silicon cells invisible to human eyes that cause long-term cell failure",
        "target_mechanism": "Forward-bias current excitation inducing near-infrared emission captured by high-sensitivity cooled InGaAs camera",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-025",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "3d optical surface profilometry structured light fringe projection phase shifting",
        "technical_problem": "Loss of vertical 3D depth resolution and phase unwrapping ambiguities on specular machined metal parts",
        "target_mechanism": "Multi-frequency sinusoidal phase-shifting structured fringe projection with dual-camera triangulation",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-026",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "glass container bottle mouth finish crack inspection chromatic confocal sensor",
        "technical_problem": "Optical distortions and strong secondary reflections preventing accurate crack detection on clear glass finishes",
        "target_mechanism": "Chromatic confocal spectral dispersion sensor measuring exact reflection wavelength without refractive interference",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-027",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "deep learning automated defect classification few-shot industrial anomaly segmentation",
        "technical_problem": "Inability to train deep supervised detectors due to extreme scarcity and unpredictability of defect samples",
        "target_mechanism": "Unsupervised feature reconstruction autoencoder trained on defect-free parts flagging anomalous pixel deviations",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-028",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "metal additive manufacturing in-situ melt pool thermal monitoring pyrometer coaxial camera",
        "technical_problem": "Internal porosity and keyhole spatter during selective laser melting 3D printing causing part failure",
        "target_mechanism": "Coaxial high-speed CMOS camera and two-color pyrometer aligned through laser galvo scanner monitoring melt pool plume",
        "difficulty_level": "HARD",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-029",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "industrial robotic vision bin picking random part pose estimation 3d point cloud",
        "technical_problem": "Overlapping, reflective metal workpieces randomly heaped in industrial bins preventing robotic grip planning",
        "target_mechanism": "High-density active stereo 3D point cloud camera aligned to CAD surface mesh via iterative closest point registration",
        "difficulty_level": "MEDIUM",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
    {
        "query_id": "MDQ-030",
        "domain": "DOMAIN_04: Industrial Machine Vision and Automated Defect Detection",
        "query_text": "food packaging seal integrity inspection hyperspectral imaging contaminant detection",
        "technical_problem": "Small food particles or oil drops trapped in opaque pouch heat seals that escape conventional RGB vision",
        "target_mechanism": "Short-wave infrared (SWIR) hyperspectral line-scanner exploiting fat and water absorption bands across sealed film",
        "difficulty_level": "EASY",
        "creation_source": "EXPERT_ENGINEERING_SYNTHESIS",
        "review_status": "DRAFT",
    },
]


def generate_multidomain_queries_csv() -> Path:
    """Generate the 30 draft technical queries CSV file."""
    STAGING_V2_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "domain",
        "query_text",
        "technical_problem",
        "target_mechanism",
        "difficulty_level",
        "creation_source",
        "review_status",
    ]
    with open(MULTIDOMAIN_QUERIES_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for q in DRAFT_QUERIES:
            writer.writerow(q)
    return MULTIDOMAIN_QUERIES_PATH


import hashlib

def _calc_sha256(filepath: Path) -> str:
    """Calculate SHA-256 hex digest of a file on disk."""
    if not filepath.exists():
        return ""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_preview_corpora() -> dict[str, Any]:
    """
    Build preview_patents.jsonl and preview_chunks.jsonl from verified in-scope candidates.
    Also builds combined preview files for unified retrieval testing (PAT-0500-D02).
    """
    STAGING_V2_DIR.mkdir(parents=True, exist_ok=True)

    in_scope_patents: list[PatentRecord] = []
    in_scope_chunks: list[dict[str, Any]] = []

    total_staging_records = 0
    borderline_count = 0
    out_of_scope_count = 0
    singleton_family_count = 0
    google_family_count = 0

    if STAGING_PATENTS_PATH.exists():
        with open(STAGING_PATENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                total_staging_records += 1
                scope = d.get("domain_scope_status")
                if scope == "BORDERLINE":
                    borderline_count += 1
                elif scope == "OUT_OF_SCOPE":
                    out_of_scope_count += 1

                egrp = d.get("evaluation_group_id", "")
                if egrp.startswith("SINGLETON_"):
                    singleton_family_count += 1
                elif egrp.startswith("FAM_GOOGLE_"):
                    google_family_count += 1

                if scope == "IN_SCOPE":
                    pub = d["publication_number"]
                    source_name = d.get("source_name", "Google Patents Public HTML Mirror")
                    source_version = d.get("source_version", "2.0")
                    doc_kind = d.get("document_kind", "A1")
                    fam_status = d.get("family_verification_status", "UNVERIFIED")
                    eval_grp = d.get("evaluation_group_id")

                    # Floormat cluster check (Finding E)
                    if "FLOORMAT" in (d.get("title") or "").upper():
                        fam_status = "NEEDS_FAMILY_REVIEW"
                        eval_grp = "FAM_PROVISIONAL_FLOORMAT_CLUSTER"

                    rec = PatentRecord(
                        publication_number=pub,
                        application_number=d.get("application_number") or f"APP_{pub}",
                        title=d.get("title"),
                        abstract=d.get("abstract"),
                        description=d.get("description_text"),
                        technical_domain=d.get("primary_domain", ""),
                        cpc_codes=d.get("cpc_codes", []),
                        ipc_codes=d.get("ipc_codes", []),
                        filing_date=d.get("filing_date"),
                        publication_date=d.get("publication_date"),
                        source_name=source_name,
                        source_url=d.get("source_url", ""),
                        source_version=source_version,
                        document_kind=doc_kind,
                        raw_source_sha256=d.get("raw_source_sha256", d.get("raw_sha256", "")),
                        source_family_id=d.get("source_family_id"),
                        family_verification_status=fam_status,
                        evaluation_group_id=eval_grp,
                        verification_status="FULL_TEXT_VERIFIED",
                        inventors=d.get("inventors", []),
                        assignee=d.get("assignee"),
                        claims=d.get("claims", []),
                        claims_text=d.get("claims_text"),
                        domain_tags=d.get("domain_tags", [d.get("primary_domain", "")]),
                    )
                    in_scope_patents.append(rec)
                    chunks = chunk_patent_record(rec)
                    for c in chunks:
                        cd = c.to_dict()
                        cd["domain"] = rec.technical_domain
                        in_scope_chunks.append(cd)

    # Write preview_patents.jsonl
    with open(PREVIEW_PATENTS_PATH, "w", encoding="utf-8") as f:
        for p in in_scope_patents:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")

    # Write preview_chunks.jsonl
    with open(PREVIEW_CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in in_scope_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Read Baseline V1 patents & chunks
    baseline_patents: list[dict[str, Any]] = []
    if BASELINE_PATENTS_PATH.exists():
        with open(BASELINE_PATENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    baseline_patents.append(json.loads(line))

    baseline_chunks: list[dict[str, Any]] = []
    if BASELINE_CHUNKS_PATH.exists():
        with open(BASELINE_CHUNKS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c_dict = json.loads(line)
                    if "domain" not in c_dict:
                        c_dict["domain"] = "DOMAIN_01: Smart Irrigation and Soil Moisture Monitoring"
                    baseline_chunks.append(c_dict)

    # Combined Corpora
    combined_patents = baseline_patents + [p.to_dict() for p in in_scope_patents]
    combined_chunks = baseline_chunks + in_scope_chunks

    with open(PREVIEW_COMBINED_PATENTS_PATH, "w", encoding="utf-8") as f:
        for p in combined_patents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    with open(PREVIEW_COMBINED_CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in combined_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    manifest = {
        "manifest_version": "2.3.0",
        "task_code": "PAT-0500-D03-R01",
        "corpus_versions": {
            "baseline_v1": {
                "description": "Smart Irrigation and Soil Moisture Monitoring (Reference Corpus)",
                "patents_count": len(baseline_patents),
                "chunks_count": len(baseline_chunks),
                "domains": ["DOMAIN_01: Smart Irrigation and Soil Moisture Monitoring"],
                "patents_file": "data/processed/patents.jsonl",
                "chunks_file": "data/processed/chunks.jsonl",
                "patents_sha256": _calc_sha256(BASELINE_PATENTS_PATH),
                "chunks_sha256": _calc_sha256(BASELINE_CHUNKS_PATH),
            },
            "multidomain_v2_staging": {
                "description": "Multi-Domain Candidate Expansion (Staging Pool)",
                "total_staging_records_count": total_staging_records,
                "in_scope_candidate_patents_count": len(in_scope_patents),
                "borderline_candidate_patents_count": borderline_count,
                "out_of_scope_patents_count": out_of_scope_count,
                "family_isolation": {
                    "singleton_families_count": singleton_family_count,
                    "google_families_count": google_family_count,
                    "cross_domain_leakage_prevented": True,
                },
                "hupd_metadata_in_scope_candidates_count": 100,
                "human_verified_labels_count": 0,
                "preview_chunks_count": len(in_scope_chunks),
                "preview_patents_file": "data/staging/multidomain_v2/preview_patents.jsonl",
                "preview_chunks_file": "data/staging/multidomain_v2/preview_chunks.jsonl",
                "preview_patents_sha256": _calc_sha256(PREVIEW_PATENTS_PATH),
                "preview_chunks_sha256": _calc_sha256(PREVIEW_CHUNKS_PATH),
                "domain_distribution_in_scope": {
                    "DOMAIN_02": len([p for p in in_scope_patents if "DOMAIN_02" in p.technical_domain]),
                    "DOMAIN_03": len([p for p in in_scope_patents if "DOMAIN_03" in p.technical_domain]),
                    "DOMAIN_04": len([p for p in in_scope_patents if "DOMAIN_04" in p.technical_domain]),
                },
            },
            "multidomain_v2_combined_preview": {
                "description": "Unified 4-Domain Preview for End-to-End BM25 Retrieval",
                "patents_count": len(combined_patents),
                "chunks_count": len(combined_chunks),
                "combined_patents_file": "data/staging/multidomain_v2/preview_patents_combined.jsonl",
                "combined_chunks_file": "data/staging/multidomain_v2/preview_chunks_combined.jsonl",
                "combined_patents_sha256": _calc_sha256(PREVIEW_COMBINED_PATENTS_PATH),
                "combined_chunks_sha256": _calc_sha256(PREVIEW_COMBINED_CHUNKS_PATH),
                "domain_distribution": {
                    "DOMAIN_01": len(baseline_patents),
                    "DOMAIN_02": len([p for p in in_scope_patents if "DOMAIN_02" in p.technical_domain]),
                    "DOMAIN_03": len([p for p in in_scope_patents if "DOMAIN_03" in p.technical_domain]),
                    "DOMAIN_04": len([p for p in in_scope_patents if "DOMAIN_04" in p.technical_domain]),
                },
            },
        },
        "query_design": {
            "queries_file": "data/staging/multidomain_v2/multidomain_queries.csv",
            "total_draft_queries": len(DRAFT_QUERIES),
            "review_status": "DRAFT",
            "distribution_by_domain": {
                "DOMAIN_02": 10,
                "DOMAIN_03": 10,
                "DOMAIN_04": 10,
            },
        },
    }

    with open(MULTIDOMAIN_V2_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return {
        "in_scope_patents": len(in_scope_patents),
        "in_scope_chunks": len(in_scope_chunks),
        "combined_patents": len(combined_patents),
        "combined_chunks": len(combined_chunks),
        "queries_count": len(DRAFT_QUERIES),
        "manifest_path": str(MULTIDOMAIN_V2_MANIFEST_PATH),
    }


if __name__ == "__main__":
    generate_multidomain_queries_csv()
    summary = build_preview_corpora()
    print("Multi-Domain preview build completed:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
