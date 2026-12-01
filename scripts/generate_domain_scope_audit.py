import csv
import json
from pathlib import Path

raw_dir = Path("data/staging/multidomain_v2/raw")
jsonl_path = Path("data/staging/multidomain_v2/multidomain_patents.jsonl")

with open(jsonl_path, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

# Domain criteria definitions
# DOMAIN_02: Battery Management Systems and Energy Storage (H01M, H02J7)
# DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring (A61B5)
# DOMAIN_04: Industrial Machine Vision and Automated Defect Detection (G06T7/0002, G06T7/0004)

AUDIT_RULES = {
    # DOMAIN_02
    "US10664562B2": {
        "status": "IN_SCOPE",
        "reason": "Directly addresses battery state of charge (SOC) tracking and equivalent circuit models for battery management.",
        "technical_problem": "Accurate state of charge estimation in dynamically operating batteries.",
        "solution_mechanism": "Dynamic equivalent circuit parameter estimation and voltage residual benchmarking.",
    },
    "US8548761B2": {
        "status": "IN_SCOPE",
        "reason": "Directly targets battery management systems (BMS) measuring SOC using current and voltage algorithms.",
        "technical_problem": "Discrepancy between current-based (SOCi) and voltage-based (SOCv) charge calculations.",
        "solution_mechanism": "Adaptive selection algorithm choosing between SOCi and SOCv depending on operating current mode.",
    },
    "US6983212B2": {
        "status": "IN_SCOPE",
        "reason": "Directly discloses battery management system and cell-level balancing control in a battery string.",
        "technical_problem": "Individual cell imbalance and overcharging in multi-cell battery strings.",
        "solution_mechanism": "Distributed cell controller shunting current around fully charged cells.",
    },
    "US9136717B2": {
        "status": "BORDERLINE",
        "reason": "Discloses a semiconductor IC for battery terminal protection; relates to battery charging circuits but focuses primarily on silicon ESD/terminal architecture rather than macro BMS algorithms.",
        "technical_problem": "Terminal breakdown in battery charger semiconductor integrated circuits.",
        "solution_mechanism": "Protective circuit device connected between neighboring terminal pairs in the IC.",
    },
    "US8816644B2": {
        "status": "IN_SCOPE",
        "reason": "Covers rechargeable battery charging interruption using an intelligent timer mechanism.",
        "technical_problem": "Overcharging and degradation of secondary batteries left connected to AC mains.",
        "solution_mechanism": "Timer-operable electrical extension cord interrupting power supply upon timeout.",
    },
    "US9847656B2": {
        "status": "IN_SCOPE",
        "reason": "Directly discloses an energy storage system (ESS) and driving method with battery state sensing.",
        "technical_problem": "Accurate battery state and degradation measurement under dynamic ESS grid loads.",
        "solution_mechanism": "Integrated energy storage controller driving bidirectional inverters and battery racks.",
    },
    "US9583960B2": {
        "status": "IN_SCOPE",
        "reason": "Covers optimal charging methods for electrochemical accumulators (lithium/NiMH batteries).",
        "technical_problem": "Degradation and prolonged charging times in electrochemical accumulator packs.",
        "solution_mechanism": "Determining initial electrochemical state and adjusting multistage current profiles.",
    },
    "US10361578B2": {
        "status": "BORDERLINE",
        "reason": "Covers hot swap current controllers in circuit boards; general power management rather than chemical battery management.",
        "technical_problem": "Inrush current during hot-plugging of circuit boards into energized backplanes.",
        "solution_mechanism": "Gate driver ramp control limiting surge current in hot swap pass FETs.",
    },
    "US9373966B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Focuses on wireless power transfer using magnetic vector potential, not battery chemistry or BMS control.",
        "technical_problem": "Efficiency loss in near-field inductive power transmission.",
        "solution_mechanism": "Driving input conductors with pulsed voltage waveforms to produce magnetic vector potential.",
    },
    "US9018907B2": {
        "status": "IN_SCOPE",
        "reason": "Directly targets precise power prediction for traction storage-battery systems in electric vehicles.",
        "technical_problem": "Uncertainty in maximum discharge/charge power capability of traction battery packs.",
        "solution_mechanism": "Predictive model computing peak power envelope based on internal impedance and state of charge.",
    },

    # DOMAIN_03
    "US10136819B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Covers super-continuum laser sources and bulk optical bench assemblies; not a wearable physiological sensor.",
        "technical_problem": "Spectral bandwidth limitations in short-wave infrared laser sources.",
        "solution_mechanism": "Near-infrared laser diodes combined with non-linear optical fibers for broadband illumination.",
    },
    "US9962088B2": {
        "status": "BORDERLINE",
        "reason": "Discloses a handheld audiometric resonance diagnostic device; non-invasive acoustic sensing but not body-worn/wearable.",
        "technical_problem": "Invasive tissue sampling for diagnostic pathology screening.",
        "solution_mechanism": "Transducing acoustic resonance frequencies through external anatomical contact.",
    },
    "US10729337B2": {
        "status": "BORDERLINE",
        "reason": "Discloses non-invasive left ventricular pressure estimation; clinical cardiac diagnostic apparatus rather than everyday wearable monitor.",
        "technical_problem": "Invasive catheterization required to measure left ventricular end-diastolic pressure (LVEDP).",
        "solution_mechanism": "Combining external acoustic heart sounds with peripheral pulse waveforms.",
    },
    "US10485434B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses wearable non-invasive and non-occlusive blood pressure monitoring device worn on an appendage.",
        "technical_problem": "Discomfort and discontinuity of cuff-based blood pressure cuffs.",
        "solution_mechanism": "Wearable strap with optical photoplethysmography and tonometric sensors on wrist/finger.",
    },
    "US10856754B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Discloses an intrauterine obstetric balloon catheter to assist labor; surgical/obstetric mechanical device completely unrelated to wearable physiological sensors.",
        "technical_problem": "Prolonged maternal labor and fetal distress during vaginal parturition.",
        "solution_mechanism": "Inflatable intrauterine balloon mechanically augmenting uterine expulsion forces.",
    },
    "US10912469B2": {
        "status": "IN_SCOPE",
        "reason": "Directly discloses an electronic fitness device (wearable wristband) with optical cardiac PPG monitoring.",
        "technical_problem": "Motion artifacts degrading optical heart rate signals during vigorous exercise.",
        "solution_mechanism": "Multi-wavelength optical transmitter array with adaptive noise-cancelling photodetectors.",
    },
    "US10123700B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Discloses an ophthalmic clinical tabletop alignment apparatus for eye examinations; stationary clinical equipment, not wearable.",
        "technical_problem": "Manual alignment difficulty in ophthalmic clinical measurement optics.",
        "solution_mechanism": "Automated tracking alignment mechanism using corneal reflection image sensors.",
    },
    "US9848784B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses evaluating physical/psychological stress states from sensor-derived heart rate variability (HRV).",
        "technical_problem": "Quantifying autonomic nervous system stress response from non-invasive signals.",
        "solution_mechanism": "Spectral analysis of R-R intervals from wearable cardiac sensors.",
    },
    "US10206584B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Discloses an intravascular optical coherence tomography (OCT) guide probe for crossing arterial occlusions; invasive surgical catheter wire, not a wearable health monitor.",
        "technical_problem": "Navigating completely occluded coronary arteries during catheterization.",
        "solution_mechanism": "Fiber-optic intravascular probe delivering real-time OCT imaging at catheter tip.",
    },
    "US10646124B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses a wearable pulse measurement device and photoplethysmography processing method.",
        "technical_problem": "Erroneous pulse wave readings caused by skin displacement and ambient lighting.",
        "solution_mechanism": "Photodetector filtering pulse waveform signals with baseline wander suppression.",
    },

    # DOMAIN_04
    "US10282830B2": {
        "status": "BORDERLINE",
        "reason": "Discloses digital image contrast enhancement algorithms; generic computer vision rather than dedicated industrial manufacturing inspection.",
        "technical_problem": "Loss of fine details in low-contrast digital photographs.",
        "solution_mechanism": "Subdividing image histograms and applying piece-wise dynamic contrast stretching.",
    },
    "US9710892B2": {
        "status": "BORDERLINE",
        "reason": "Discloses general digital image enhancement; edge enhancement filter rather than industrial quality control.",
        "technical_problem": "Blurring and high-frequency edge attenuation in captured imagery.",
        "solution_mechanism": "Multi-scale gradient filtering to enhance salient visual features.",
    },
    "US10311559B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses inspection apparatus presenting determination results and defect reasons for manufactured objects.",
        "technical_problem": "Lack of explainability in automated defect classification systems.",
        "solution_mechanism": "Machine vision model outputting classification score accompanied by feature-attribution heatmaps.",
    },
    "US10593036B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Discloses laboratory sperm inspection and motility tracking; biological fertility analysis, not industrial manufacturing defect detection.",
        "technical_problem": "Manual microscope counting of semen motility parameters.",
        "solution_mechanism": "Automated microscopic trajectory tracking of moving biological cells.",
    },
    "US9898818B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Discloses medical measurement of retinal disease progression from fundus scans; ophthalmology diagnostics, not industrial defect detection.",
        "technical_problem": "Subjective clinical grading of macular degeneration and retinal lesions.",
        "solution_mechanism": "Segmenting geographic atrophy lesions in fundus autofluorescence scans.",
    },
    "US10192305B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses automated test image analysis for defect detection in manufactured electronic/mechanical articles.",
        "technical_problem": "High false-positive rates in automated optical inspection (AOI) lines.",
        "solution_mechanism": "Comparing test images against golden templates using localized statistical difference kernels.",
    },
    "US9953408B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses automated optical inspection and monitoring of gas turbine exterior component surfaces.",
        "technical_problem": "Manual inspection of thermal barrier coating spallation in turbine blades.",
        "solution_mechanism": "Optical centroid alignment and 3D surface defect mapping on industrial turbine parts.",
    },
    "US10706530B2": {
        "status": "BORDERLINE",
        "reason": "Discloses general object detection with bounding box annotations; foundational CV rather than manufacturing line defect inspection.",
        "technical_problem": "High computational overhead in dense multi-class object localization.",
        "solution_mechanism": "Anchor-free bounding box prediction from user-specified spatial seed points.",
    },
    "US10068326B2": {
        "status": "IN_SCOPE",
        "reason": "Discloses systems and methods for enhancing visual inspection of manufactured objects to detect surface defects.",
        "technical_problem": "Detecting micro-cracks and surface flaws under varying industrial illumination.",
        "solution_mechanism": "Directional multi-angle lighting combined with photometric stereo defect segmentation.",
    },
    "US9875540B2": {
        "status": "OUT_OF_SCOPE",
        "reason": "Discloses medical patient-specific anatomical atlas matching from MRI/CT scans; medical radiology, not industrial defect detection.",
        "technical_problem": "Morphological organ variation in radiological scan alignment.",
        "solution_mechanism": "Non-rigid elastic registration matching patient CT scans to standard anatomical templates.",
    },
}

def generate_audit():
    out_csv = Path("artifacts/multidomain_domain_scope_audit.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in records:
        pub = r["publication_number"]
        dom_key = r["primary_domain"].split(":")[0]
        title = r["title"]
        cpcs = "; ".join(r.get("cpc_codes", []))
        info = AUDIT_RULES.get(pub, {
            "status": "NEEDS_REVIEW",
            "reason": "Unspecified",
            "technical_problem": "Unspecified",
            "solution_mechanism": "Unspecified",
        })
        rows.append({
            "publication_number": pub,
            "domain_key": dom_key,
            "domain_name": r["primary_domain"].split(":", 1)[1].strip(),
            "title": title,
            "scope_status": info["status"],
            "cpc_codes": cpcs,
            "source_url": r["source_url"],
            "technical_problem": info["technical_problem"],
            "solution_mechanism": info["solution_mechanism"],
            "audit_justification": info["reason"],
        })

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "publication_number", "domain_key", "domain_name", "title",
            "scope_status", "cpc_codes", "source_url", "technical_problem",
            "solution_mechanism", "audit_justification"
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated domain scope audit CSV at: {out_csv}")
    from collections import Counter
    counts = Counter((r["domain_key"], r["scope_status"]) for r in rows)
    for (dom, st), c in sorted(counts.items()):
        print(f"  {dom} | {st:<12}: {c}")

if __name__ == "__main__":
    generate_audit()
