"""
Generate Frozen Multi-Domain Scientific Labeling Pool (PAT-0700-D01 Sections 03-05 & 08).

Constructs a domain-balanced, reproducible candidate universe across ALL 7 technical domains
using REAL BM25SearchEngine(GENERAL_V3) rankings:
- 20 technical queries (3 per domain x 6 + 2 for Science/Materials = 20 queries)
  grounded in real corpus domains without copying target patent titles verbatim,
  transparently preserving creation_source & DRAFT status.
- 11 candidates per query = 220 frozen pairs (HIGH_BM25, MID_LOW_BM25, HARD_NEGATIVE_CONTROL,
  ZERO_BM25_CONTROL).
- Cautious family & suspected-cluster evaluation_group_id assignment (verified, suspected
  cluster unverified, or UNKNOWN).
- Marks ~28 balanced pilot pairs (4 per domain) as PILOT_SESSION_01 for initial human labeling.
- Strictly 0 synthetic/automatic human labels ('human_relevance_label' == '').
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.family_audit import resolve_cautious_family_metadata, summarize_family_audit
from src.ml.label_store import CorruptQueueError, LabelStore
from src.retrieval.bm25_engine import BM25SearchEngine, _is_html_mirror_record
DEFAULT_QUERIES_PATH = ROOT_DIR / "data" / "annotations" / "general_multidomain_queries.csv"
DEFAULT_QUEUE_PATH = ROOT_DIR / "data" / "annotations" / "general_multidomain_labeling_queue.csv"
DEFAULT_SAFE_MANIFEST_PATH = ROOT_DIR / "artifacts" / "PAT-0700-D01_general_pool_manifest.csv"
DEFAULT_SUMMARY_PATH = ROOT_DIR / "artifacts" / "PAT-0700-D01_general_pool_summary.json"

QUERY_VERSION = "GMQ_V1.0"
CORPUS_VERSION = "GENERAL_V3"
RANDOM_SEED = 20261201
FROZEN_PRODUCTION_MANIFEST_SHA256 = "802e8a4cc9495bc99f73eb6819adc3b3199fab6d0fbae927c4cb667e3aaa2b55"
_FROZEN_PRODUCTION_TARGETS = {
    DEFAULT_QUERIES_PATH.resolve(),
    DEFAULT_QUEUE_PATH.resolve(),
    DEFAULT_SAFE_MANIFEST_PATH.resolve(),
    DEFAULT_SUMMARY_PATH.resolve(),
}

GENERAL_MULTIDOMAIN_QUERIES: list[dict[str, str]] = [
    # DOMAIN_01: Smart Irrigation (Reused from V1 queries.csv)
    {
        "query_id": "GMQ-01",
        "domain_id": "DOMAIN_01",
        "domain_label": "Smart Irrigation and Soil Moisture Monitoring",
        "query_text": "capacitive soil moisture measurement",
        "technical_problem": "Accurate non-destructive soil water content sensing under variable salinity and temperature.",
        "target_mechanism": "Capacitive dielectric permittivity sensor electrode and measurement circuit.",
        "target_cpc_prefixes": "A01G25,G01N27",
        "creation_source": "EXISTING_V1_QUERY:Q07",
        "review_status": "BASELINE_REFERENCE",
    },
    {
        "query_id": "GMQ-02",
        "domain_id": "DOMAIN_01",
        "domain_label": "Smart Irrigation and Soil Moisture Monitoring",
        "query_text": "solenoid valve driver circuit irrigation",
        "technical_problem": "Reducing actuator power draw while reliably switching multi-zone field irrigation valves.",
        "target_mechanism": "Microcontroller-controlled low-power latchable solenoid valve actuation circuit.",
        "target_cpc_prefixes": "A01G25,F16K31",
        "creation_source": "EXISTING_V1_QUERY:Q08",
        "review_status": "BASELINE_REFERENCE",
    },
    {
        "query_id": "GMQ-03",
        "domain_id": "DOMAIN_01",
        "domain_label": "Smart Irrigation and Soil Moisture Monitoring",
        "query_text": "solar powered irrigation gateway telemetry",
        "technical_problem": "Operating remote agricultural irrigation controllers off-grid with wireless telemetry.",
        "target_mechanism": "Solar energy harvesting node communicating sensor telemetry to an irrigation controller.",
        "target_cpc_prefixes": "A01G25,H04W",
        "creation_source": "EXISTING_V1_QUERY:Q16",
        "review_status": "BASELINE_REFERENCE",
    },
    # DOMAIN_02: Energy & Battery (Reused from V2 draft queries)
    {
        "query_id": "GMQ-04",
        "domain_id": "DOMAIN_02",
        "domain_label": "Battery Management Systems and Energy Storage",
        "query_text": "active cell balancing capacitive charge shuttling multi-cell battery pack",
        "technical_problem": "Preventing usable capacity loss caused by cell voltage divergence in series battery packs.",
        "target_mechanism": "Switched-capacitor active charge transfer circuit equalizing series cell voltages.",
        "target_cpc_prefixes": "H02J7,H01M10",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-002",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-05",
        "domain_id": "DOMAIN_02",
        "domain_label": "Battery Management Systems and Energy Storage",
        "query_text": "state of charge estimation extended kalman filter open circuit voltage hysteresis",
        "technical_problem": "Estimating battery state of charge accurately despite nonlinear relaxation and current load changes.",
        "target_mechanism": "Equivalent-circuit state observer / Kalman filter with OCV hysteresis compensation.",
        "target_cpc_prefixes": "G01R31,H01M10,H02J7",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-003",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-06",
        "domain_id": "DOMAIN_02",
        "domain_label": "Battery Management Systems and Energy Storage",
        "query_text": "lithium-ion thermal runaway early warning off-gas detection venting sensor",
        "technical_problem": "Detecting incipient thermal runaway in rechargeable battery packs before flame propagation.",
        "target_mechanism": "Internal gas/pressure/thermal sensing threshold triggering battery pack isolation.",
        "target_cpc_prefixes": "H01M10,H01M50,G01N",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-005",
        "review_status": "DRAFT",
    },
    # DOMAIN_03: Wearable Health Sensors (Reused from V2 draft queries)
    {
        "query_id": "GMQ-07",
        "domain_id": "DOMAIN_03",
        "domain_label": "Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "wearable photoplethysmography sensor motion artifact cancellation dual wavelength",
        "technical_problem": "Removing motion-induced optical noise during continuous wrist pulse monitoring.",
        "target_mechanism": "Dual-wavelength PPG optical sensor paired with motion/accelerometer adaptive filtering.",
        "target_cpc_prefixes": "A61B5",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-011",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-08",
        "domain_id": "DOMAIN_03",
        "domain_label": "Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "cuffless continuous blood pressure monitoring pulse transit time ppg ecg",
        "technical_problem": "Estimating arterial blood pressure continuously without an inflatable occlusive cuff.",
        "target_mechanism": "Synchronized PPG and ECG waveform pulse-transit-time extraction.",
        "target_cpc_prefixes": "A61B5",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-012",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-09",
        "domain_id": "DOMAIN_03",
        "domain_label": "Wearable Health Sensors and Physiological Signal Monitoring",
        "query_text": "microneedle continuous glucose monitoring interstitial fluid electrochemical sensor",
        "technical_problem": "Minimally invasive continuous biomarker monitoring in dermal interstitial fluid.",
        "target_mechanism": "Micro-needle amperometric enzyme electrode patch with wearable readout.",
        "target_cpc_prefixes": "A61B5,G01N27",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-014",
        "review_status": "DRAFT",
    },
    # DOMAIN_04: Industrial Machine Vision (Reused from V2 draft queries)
    {
        "query_id": "GMQ-10",
        "domain_id": "DOMAIN_04",
        "domain_label": "Industrial Machine Vision and Automated Defect Detection",
        "query_text": "automated optical inspection printed circuit board solder bridge defect detection",
        "technical_problem": "Detecting microscopic solder bridging and placement faults on assembled circuit boards.",
        "target_mechanism": "Multi-angle optical camera inspection and template/image defect classification.",
        "target_cpc_prefixes": "G06T7,G01N21",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-021",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-11",
        "domain_id": "DOMAIN_04",
        "domain_label": "Industrial Machine Vision and Automated Defect Detection",
        "query_text": "semiconductor wafer surface defect inspection dark-field laser scattering",
        "technical_problem": "Identifying sub-micron surface particles and micro-scratches across patterned wafers.",
        "target_mechanism": "Laser dark-field scatterometry illumination and oblique optical detection array.",
        "target_cpc_prefixes": "G01N21,H01L21,G06T7",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-022",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-12",
        "domain_id": "DOMAIN_04",
        "domain_label": "Industrial Machine Vision and Automated Defect Detection",
        "query_text": "industrial robotic vision bin picking random part pose estimation 3d point cloud",
        "technical_problem": "Estimating 6-DoF grasp poses for randomly oriented industrial parts inside cluttered bins.",
        "target_mechanism": "3D depth point-cloud registration matching CAD geometry for robotic picking.",
        "target_cpc_prefixes": "G06T7,B25J9",
        "creation_source": "EXISTING_V2_DRAFT:MDQ-029",
        "review_status": "DRAFT",
    },
    # DOMAIN_05: Software & AI (LLM-assisted drafts grounded in V3 topics without title copying)
    {
        "query_id": "GMQ-13",
        "domain_id": "DOMAIN_05",
        "domain_label": "Software and Information Systems",
        "query_text": "fault tolerant distributed object memory cluster storage indexing",
        "technical_problem": "Maintaining consistent low-latency object lookup across clustered memory nodes during failures.",
        "target_mechanism": "Replicated distributed index mapping object keys across fault-tolerant memory fabrics.",
        "target_cpc_prefixes": "G06F3,H04L67,G06F11",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-14",
        "domain_id": "DOMAIN_05",
        "domain_label": "Software and Information Systems",
        "query_text": "dynamic edge cloud workload allocation policy orchestration network proxy",
        "technical_problem": "Scheduling multi-tenant cloud and edge computing resources while enforcing utilization policies.",
        "target_mechanism": "Policy-driven resource manager orchestrating proxy communication and cluster node allocation.",
        "target_cpc_prefixes": "H04L41,H04L67,G06F9",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-15",
        "domain_id": "DOMAIN_05",
        "domain_label": "Software and Information Systems",
        "query_text": "machine learning crowd sensing visual object detection mobile tracking",
        "technical_problem": "Locating misplaced physical objects collaboratively using distributed mobile visual sensors.",
        "target_mechanism": "Automated feature classification and proximity crowd-sensing fusion across mobile cameras.",
        "target_cpc_prefixes": "G06K9,G06V,H04W4",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    # DOMAIN_06: IoT & Autonomous Robotics (LLM-assisted drafts grounded in V3 topics)
    {
        "query_id": "GMQ-16",
        "domain_id": "DOMAIN_06",
        "domain_label": "Technology, IoT, and Autonomous Robotics",
        "query_text": "teleoperated multi joint robotic manipulator master slave kinematics control",
        "technical_problem": "Synchronizing articulated surgical/precision slave arms accurately with operator master input.",
        "target_mechanism": "Kinematic joint mapping and feedback control loop between master console and slave manipulator.",
        "target_cpc_prefixes": "B25J9,A61B34",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-17",
        "domain_id": "DOMAIN_06",
        "domain_label": "Technology, IoT, and Autonomous Robotics",
        "query_text": "cooperative wireless mimo sensor network channel state feedback modulation",
        "technical_problem": "Sustaining spectral efficiency and reliable packet delivery across dense IoT/5G wireless nodes.",
        "target_mechanism": "Demodulation reference signal channel estimation with cooperative node CSI feedback.",
        "target_cpc_prefixes": "H04L25,H04B7,H04W",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-18",
        "domain_id": "DOMAIN_06",
        "domain_label": "Technology, IoT, and Autonomous Robotics",
        "query_text": "autonomous vehicle onboard sensor event logging telemetry controller",
        "technical_problem": "Selecting salient high-bandwidth automotive/robotic sensor events for constrained onboard memory.",
        "target_mechanism": "Context-aware trigger filtering vehicle state telemetry before non-volatile storage logging.",
        "target_cpc_prefixes": "G07C5,G05D1,B60W",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    # DOMAIN_07: Science, Materials & Chemical Research (LLM-assisted drafts grounded in V3 topics)
    {
        "query_id": "GMQ-19",
        "domain_id": "DOMAIN_07",
        "domain_label": "Science, Materials, and Chemical Research Technology",
        "query_text": "diffuse reflectance optical spectroscopy sample holder spectrometer analyzer",
        "technical_problem": "Improving signal uniformity and contamination isolation during rapid solid/powder optical spectroscopy.",
        "target_mechanism": "Detachable rotating sample spinner coupled to an optical diffuse reflectance spectrometer.",
        "target_cpc_prefixes": "G01N21,G01J3",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
    {
        "query_id": "GMQ-20",
        "domain_id": "DOMAIN_07",
        "domain_label": "Science, Materials, and Chemical Research Technology",
        "query_text": "polymer nanopore molecular target sensing nucleic acid fragment identification",
        "technical_problem": "Detecting low-abundance target biomolecules or nucleic acid fragments rapidly at single-molecule scale.",
        "target_mechanism": "Polymer scaffold nanopore ionic/mass-signature assay differentiating cleavage fragments.",
        "target_cpc_prefixes": "C12Q1,G01N33,B82Y",
        "creation_source": "LLM_ASSISTED_DRAFT",
        "review_status": "DRAFT",
    },
]


TURKISH_QUERY_AIDS: dict[str, dict[str, str]] = {
    "GMQ-01": {
        "technical_problem_tr": "Değişken tuzluluk ve sıcaklık altında tahribatsız, doğru toprak su içeriği ölçümü.",
        "target_mechanism_tr": "Kapasitif dielektrik geçirgenlik sensör elektrodu ve ölçüm devresi.",
    },
    "GMQ-02": {
        "technical_problem_tr": "Çok bölgeli tarla sulama vanalarını güvenilir biçimde anahtarlarken aktüatör güç tüketimini azaltma.",
        "target_mechanism_tr": "Mikrodenetleyici kontrollü düşük güçlü mandallı solenoid vana sürme devresi.",
    },
    "GMQ-03": {
        "technical_problem_tr": "Uzak tarımsal sulama kontrolcülerini şebekeden bağımsız ve kablosuz telemetri ile çalıştırma.",
        "target_mechanism_tr": "Sensör telemetrisini sulama kontrolcüsüne ileten güneş enerjisi hasadı düğümü.",
    },
    "GMQ-04": {
        "technical_problem_tr": "Seri bağlı batarya paketlerinde hücre voltajı sapmalarının kullanılabilir kapasiteyi düşürmesini önleme.",
        "target_mechanism_tr": "Anahtarlamalı kapasitörlerle seri hücre voltajlarını eşitleyen aktif yük aktarım devresi.",
    },
    "GMQ-05": {
        "technical_problem_tr": "Doğrusal olmayan gevşeme ve yük değişimlerine rağmen batarya şarj durumunu (SoC) hassas kestirme.",
        "target_mechanism_tr": "Açık devre voltajı histerezisi telafili eşdeğer devre durum gözlemcisi / Kalman filtresi.",
    },
    "GMQ-06": {
        "technical_problem_tr": "Şarj edilebilir batarya paketlerinde alev yayılmadan önce başlayan termal kaçak belirtisini algılama.",
        "target_mechanism_tr": "Paket izolasyonunu tetikleyen dahili gaz/basınç/sıcaklık eşiği sensörü.",
    },
    "GMQ-07": {
        "technical_problem_tr": "Bilekten sürekli nabız ölçümü sırasında hareket kaynaklı optik gürültüyü temizleme.",
        "target_mechanism_tr": "Hareket/ivmeölçer adaptif filtrelemeyle eşleştirilmiş çift dalga boylu PPG optik sensör.",
    },
    "GMQ-08": {
        "technical_problem_tr": "Şişirilebilir manşon kullanmadan sürekli arteriyel kan basıncı kestirimi.",
        "target_mechanism_tr": "Senkronize PPG ve EKG dalga formlarından nabız geçiş süresi (PTT) çıkarımı.",
    },
    "GMQ-09": {
        "technical_problem_tr": "Deri altı dokular arası sıvıda minimal invaziv sürekli biyobelirteç/glikoz izleme.",
        "target_mechanism_tr": "Giyilebilir okuma ünitesine bağlı mikro-iğneli amperometrik enzim elektrot yaması.",
    },
    "GMQ-10": {
        "technical_problem_tr": "Montajlı baskılı devre kartlarında mikroskobik lehim köprüsü ve yerleşim hatalarını tespit etme.",
        "target_mechanism_tr": "Çok açılı optik kamera denetimi ve şablon/görüntü tabanlı kusur sınıflandırma.",
    },
    "GMQ-11": {
        "technical_problem_tr": "Desenli yarı iletken plakalarda mikron altı yüzey parçacıklarını ve mikro çizikleri belirleme.",
        "target_mechanism_tr": "Lazer karanlık alan saçılımı aydınlatması ve eğik optik algılama dizisi.",
    },
    "GMQ-12": {
        "technical_problem_tr": "Karmaşık kutular içinde rastgele konumlanmış endüstriyel parçalar için 6 serbestlik dereceli kavrama pozu kestirimi.",
        "target_mechanism_tr": "Robotik toplama için CAD geometrisiyle eşleşen 3B derinlik nokta bulutu hizalaması.",
    },
    "GMQ-13": {
        "technical_problem_tr": "Arıza durumlarında kümelenmiş bellek düğümleri arasında tutarlı ve düşük gecikmeli nesne aramasını sürdürme.",
        "target_mechanism_tr": "Hata toleranslı bellek dokularında nesne anahtarlarını eşleyen çoğaltılmış dağıtık indeks.",
    },
    "GMQ-14": {
        "technical_problem_tr": "Kullanım politikalarını uygularken çok kiracılı bulut ve uç bilişim kaynaklarını dinamik planlama.",
        "target_mechanism_tr": "Vekil iletişimi ve küme düğümü tahsisini yöneten politika güdümlü kaynak yöneticisi.",
    },
    "GMQ-15": {
        "technical_problem_tr": "Dağıtık mobil görsel sensörleri işbirlikçi biçimde kullanarak kayıp fiziksel nesnelerin yerini bulma.",
        "target_mechanism_tr": "Mobil kameralar arasında otomatik öznitelik sınıflandırma ve yakınlık kitle-algılama birleştirmesi.",
    },
    "GMQ-16": {
        "technical_problem_tr": "Eklemli cerrahi/hassas bağımlı kolları operatör ana girişiyle yüksek doğrulukla senkronize etme.",
        "target_mechanism_tr": "Ana konsol ile bağımlı manipülatör arasında kinematik eklem eşleme ve geri bildirim kontrol döngüsü.",
    },
    "GMQ-17": {
        "technical_problem_tr": "Yoğun IoT/5G kablosuz düğümler arasında spektral verimliliği ve güvenilir paket iletimini koruma.",
        "target_mechanism_tr": "İşbirlikçi düğüm CSI geri bildirimiyle demodülasyon referans sinyali kanal kestirimi.",
    },
    "GMQ-18": {
        "technical_problem_tr": "Kısıtlı araç içi/robotik bellek için yüksek bant genişlikli kritik sensör olaylarını seçici kaydetme.",
        "target_mechanism_tr": "Kalıcı belleğe yazmadan önce araç durumu telemetrisini filtreleyen bağlama duyarlı tetikleyici.",
    },
    "GMQ-19": {
        "technical_problem_tr": "Hızlı katı/toz optik spektroskopisinde sinyal düzgünlüğünü artırma ve kirlenmeyi izole etme.",
        "target_mechanism_tr": "Optik dağınık yansıma spektrometresine bağlı sökülebilir döner numune döndürücü.",
    },
    "GMQ-20": {
        "technical_problem_tr": "Tek molekül ölçeğinde düşük yoğunluklu hedef biyomolekülleri veya nükleik asit parçalarını hızla algılama.",
        "target_mechanism_tr": "Kesim parçalarını iyonik/kütle imzasıyla ayırt eden polimer iskeleli nanogözenek testi.",
    },
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def _normalize_q(val: Any) -> str:
    return " ".join(str(val or "").strip().split())


def _save_csv_staged_tmp(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.staged.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        try:
            os.fsync(f.fileno())
        except (AttributeError, OSError):
            pass
    return tmp_path


def _patent_domain_short(rec: dict[str, Any]) -> str:
    raw = str(rec.get("primary_domain") or rec.get("technical_domain") or "")
    if raw.startswith("DOMAIN_"):
        return raw.split(":")[0].strip()
    if "irrigation" in raw.lower() or "soil moisture" in raw.lower():
        return "DOMAIN_01"
    return "OTHER"


def _load_and_validate_existing_queue(queue_path: Path) -> dict[str, dict[str, str]]:
    """
    Fail-closed load of existing annotation queue via LabelStore(strict=True).
    Raises CorruptQueueError on malformed CSV or duplicate pair_id.
    Returns reviewed annotations keyed by pair_id with original query_text & publication_number.
    """
    if not queue_path.exists():
        return {}
    store = LabelStore(queue_path=queue_path)
    records = store.load_records(strict=True)
    preserved: dict[str, dict[str, str]] = {}
    for r in records:
        lbl = str(r.get("human_relevance_label") or "").strip()
        status = str(r.get("review_status") or "").strip()
        if lbl in {"0", "1", "2"}:
            if status != "REVIEWED":
                raise CorruptQueueError(f"Lifecycle violation on {r['pair_id']}: label={lbl} with status={status}")
            preserved[r["pair_id"]] = {
                "human_relevance_label": lbl,
                "reviewer_id": str(r.get("reviewer_id") or "").strip(),
                "review_status": "REVIEWED",
                "review_notes": str(r.get("review_notes") or "").strip(),
                "reviewed_at": str(r.get("reviewed_at") or "").strip(),
                "query_text": _normalize_q(r.get("query_text")),
                "publication_number": str(r.get("publication_number") or "").strip().upper(),
            }
    return preserved


def verify_frozen_general_pool_integrity(
    queries_path: Path = DEFAULT_QUERIES_PATH,
    queue_path: Path = DEFAULT_QUEUE_PATH,
    manifest_path: Path = DEFAULT_SAFE_MANIFEST_PATH,
) -> dict[str, Any]:
    """Read-only verification of frozen production POOL_D manifest, queue, queries, and Turkish aids."""
    if not manifest_path.exists() or not queue_path.exists() or not queries_path.exists():
        raise FileNotFoundError("Missing frozen POOL_D file(s) required for integrity check.")

    manifest_sha = _file_sha256(manifest_path)
    if manifest_sha != FROZEN_PRODUCTION_MANIFEST_SHA256:
        raise ValueError(
            f"Frozen manifest SHA-256 mismatch: expected {FROZEN_PRODUCTION_MANIFEST_SHA256}, got {manifest_sha}"
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))
    with open(queries_path, "r", encoding="utf-8") as f:
        query_rows = list(csv.DictReader(f))
    queue_rows = LabelStore(queue_path=queue_path).load_records(strict=True)

    if len(manifest_rows) != 220 or len(queue_rows) != 220:
        raise ValueError(f"Expected 220 frozen pairs (manifest={len(manifest_rows)}, queue={len(queue_rows)}).")

    pilot_rows = [r for r in manifest_rows if str(r.get("pilot_batch") or "").strip() == "PILOT_SESSION_01"]
    if len(pilot_rows) != 28 or len({r.get("domain_id") for r in pilot_rows}) != 7:
        raise ValueError(f"Expected 28 balanced pilot pairs across 7 domains (found {len(pilot_rows)}).")

    man_keys = {(r["pair_id"], r["query_id"], r["publication_number"]) for r in manifest_rows}
    q_keys = {(r["pair_id"], r["query_id"], r["publication_number"]) for r in queue_rows}
    if man_keys != q_keys:
        raise ValueError("Canonical queue membership diverged from frozen manifest!")

    expected_queries = {q["query_id"]: _normalize_q(q["query_text"]) for q in GENERAL_MULTIDOMAIN_QUERIES}
    actual_queries = {q["query_id"]: _normalize_q(q["query_text"]) for q in query_rows}
    if actual_queries != expected_queries:
        raise ValueError("Production queries content diverged from frozen GENERAL_MULTIDOMAIN_QUERIES!")
    missing_tr = [
        q["query_id"]
        for q in query_rows
        if not str(q.get("technical_problem_tr") or "").strip()
        or not str(q.get("target_mechanism_tr") or "").strip()
    ]
    if missing_tr:
        raise ValueError(f"Missing Turkish query aid columns on queries: {missing_tr}")

    return {
        "manifest_sha256": manifest_sha,
        "total_pairs": len(queue_rows),
        "pilot_pairs": len(pilot_rows),
        "total_queries": len(query_rows),
        "turkish_aids_complete": True,
    }


def write_queries_with_turkish_aids(output_queries_path: Path = DEFAULT_QUERIES_PATH) -> Path:
    """Safely updates ONLY isolated non-production query CSVs; production queries CSV is frozen."""
    if Path(output_queries_path).resolve() == DEFAULT_QUERIES_PATH.resolve() and DEFAULT_QUERIES_PATH.exists():
        raise PermissionError(
            f"Production queries file {output_queries_path} is frozen; write experimental copies to an isolated path."
        )
    fieldnames = [
        "query_id",
        "query_version",
        "domain_id",
        "domain_label",
        "query_text",
        "technical_problem",
        "technical_problem_tr",
        "target_mechanism",
        "target_mechanism_tr",
        "target_cpc_prefixes",
        "creation_source",
        "review_status",
    ]
    rows = [
        {
            "query_version": QUERY_VERSION,
            **q,
            **TURKISH_QUERY_AIDS.get(q["query_id"], {"technical_problem_tr": "", "target_mechanism_tr": ""}),
        }
        for q in GENERAL_MULTIDOMAIN_QUERIES
    ]
    tmp = _save_csv_staged_tmp(output_queries_path, fieldnames, rows)
    try:
        os.replace(tmp, output_queries_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return output_queries_path


def build_general_labeling_pool(
    output_queries_path: Optional[Path] = None,
    output_queue_path: Optional[Path] = None,
    output_safe_manifest_path: Optional[Path] = None,
    output_summary_path: Optional[Path] = None,
    candidates_per_query: int = 11,
    seed: int = RANDOM_SEED,
    preserve_existing_labels: bool = True,
    overwrite_existing: bool = False,
    queries_override: Optional[list[dict[str, str]]] = None,
    drop_publications: Optional[set[str]] = None,
) -> dict[str, Any]:
    """
    Constructs the frozen 20-query x 11-candidate (220 pairs) general multi-domain pool
    grounded in REAL BM25SearchEngine(GENERAL_V3) rankings.
    Fail-closed protections:
    - Refuses to overwrite existing queue unless overwrite_existing=True.
    - Rejects corrupt CSV or duplicate pair_ids in existing queue before any write.
    - Refuses to drop any already-labeled candidate (e.g. seed change or exclusion).
    - Refuses to silently carry an old human label if query_text changed for that pair_id.
    - Stages all temporary files and creates backups before atomic commits.
    """
    q_path = Path(output_queries_path) if output_queries_path else DEFAULT_QUERIES_PATH
    queue_path = Path(output_queue_path) if output_queue_path else DEFAULT_QUEUE_PATH
    manifest_path = Path(output_safe_manifest_path) if output_safe_manifest_path else DEFAULT_SAFE_MANIFEST_PATH
    summary_path = Path(output_summary_path) if output_summary_path else DEFAULT_SUMMARY_PATH

    target_resolved = {
        p.resolve()
        for p in (q_path, queue_path, manifest_path, summary_path)
        if p is not None
    }
    if target_resolved & _FROZEN_PRODUCTION_TARGETS:
        raise PermissionError(
            "Production POOL_D is FROZEN and immutable (PAT-0700-D01-R02). "
            "Regenerating or overwriting production queries/queue/manifest/summary is strictly blocked; "
            "run experimental generations only in an isolated temporary directory or new version path."
        )

    if not preserve_existing_labels:
        raise PermissionError(
            "preserve_existing_labels=False is prohibited to prevent silent loss of human annotations."
        )

    if queue_path.exists() and not overwrite_existing:
        raise FileExistsError(
            f"Refusing to automatically overwrite existing annotation store {queue_path}. "
            "Pass overwrite_existing=True explicitly only for audited isolated tests."
        )

    preserved_annotations = _load_and_validate_existing_queue(queue_path) if preserve_existing_labels else {}

    rng = random.Random(seed)
    engine = BM25SearchEngine.from_corpus_version(CORPUS_VERSION)
    all_patents = list(engine.patent_metadata_map.values())
    drop_set = {p.strip().upper() for p in (drop_publications or set())}
    all_pubs_sorted = sorted(
        pub for pub in engine.patent_metadata_map
        if pub not in engine.quarantined_pubs and pub not in drop_set
    )

    family_map = resolve_cautious_family_metadata(all_patents)
    family_summary = summarize_family_audit(family_map)

    active_queries = queries_override if queries_override is not None else GENERAL_MULTIDOMAIN_QUERIES
    active_q_by_id = {q["query_id"]: _normalize_q(q["query_text"]) for q in active_queries}

    # Pre-check 1: Never silently carry or overwrite a labeled pair whose query_text changed (or whose query disappeared)
    for pid, prev in sorted(preserved_annotations.items()):
        # Extract query_id prefix matching active queries or stored pair
        matched_qid = next((qid for qid in active_q_by_id if pid.startswith(f"{qid}_")), None)
        if matched_qid is None:
            raise ValueError(
                f"Fail-closed: query for already-labeled pair '{pid}' is missing from active queries."
            )
        if active_q_by_id[matched_qid] != prev["query_text"]:
            raise ValueError(
                f"Fail-closed: query_text changed for already-labeled pair '{pid}' "
                f"('{prev['query_text']}' -> '{active_q_by_id[matched_qid]}'). "
                "Refusing to carry stale human label to modified query."
            )

    query_fieldnames = [
        "query_id",
        "query_version",
        "domain_id",
        "domain_label",
        "query_text",
        "technical_problem",
        "technical_problem_tr",
        "target_mechanism",
        "target_mechanism_tr",
        "target_cpc_prefixes",
        "creation_source",
        "review_status",
    ]
    query_rows: list[dict[str, str]] = []
    for q in active_queries:
        tr_aid = TURKISH_QUERY_AIDS.get(q["query_id"], {"technical_problem_tr": "", "target_mechanism_tr": ""})
        query_rows.append({"query_version": QUERY_VERSION, **tr_aid, **q})

    queue_rows: list[dict[str, Any]] = []
    safe_manifest_rows: list[dict[str, Any]] = []
    strata_counts: dict[str, int] = {}
    domain_pair_counts: dict[str, int] = {}
    pilot_pair_ids: list[str] = []

    # Track one primary query per domain to mark 4 balanced pairs x 7 domains = 28 PILOT_SESSION_01 pairs
    seen_pilot_domains: set[str] = set()

    for q in active_queries:
        qid = q["query_id"]
        qtxt = q["query_text"]
        qdom = q["domain_id"]

        ranked_results = [r for r in engine.search(qtxt, top_k_patents=len(all_pubs_sorted) + len(drop_set)) if r.publication_number not in drop_set]
        rank_by_pub = {r.publication_number: (idx + 1, r) for idx, r in enumerate(ranked_results)}
        pos_pubs = [r.publication_number for r in ranked_results]
        pos_set = set(pos_pubs)
        zero_pubs = [p for p in all_pubs_sorted if p not in pos_set]

        chosen: list[tuple[str, str, str]] = []  # (pub, stratum, reason)
        chosen_set: set[str] = set()

        def _add_candidate(pub: str, stratum: str, reason: str) -> bool:
            if pub in chosen_set or pub not in engine.patent_metadata_map:
                return False
            chosen_set.add(pub)
            chosen.append((pub, stratum, reason))
            return True

        # 1. HIGH_BM25 (Top 3 positive ranks, preferring distinct evaluation groups)
        used_eval_groups_high: set[str] = set()
        for pub in pos_pubs:
            if sum(1 for _, st, _ in chosen if st == "HIGH_BM25") >= 3:
                break
            eg = family_map[pub]["evaluation_group_id"]
            if eg not in used_eval_groups_high or len(pos_pubs) <= 5:
                if _add_candidate(pub, "HIGH_BM25", "Top real BM25 passage rank candidate"):
                    used_eval_groups_high.add(eg)

        # 2. MID_LOW_BM25 (4 candidates spanning mid ranks [4..30] and lower positive tail [31..])
        mid_pool = [p for p in pos_pubs[3:30] if p not in chosen_set]
        low_pool = [p for p in pos_pubs[30:] if p not in chosen_set]
        for pool, target_cnt, label_reason in [
            (mid_pool, 2, "Stratified mid-rank real BM25 candidate (ranks 4-30)"),
            (low_pool, 2, "Stratified lower-rank real BM25 tail candidate (ranks >30)"),
        ]:
            picked = 0
            shuffled = list(pool)
            rng.shuffle(shuffled)
            for p in shuffled:
                if picked >= target_cnt:
                    break
                if _add_candidate(p, "MID_LOW_BM25", label_reason):
                    picked += 1

        # Fill any shortfall in MID_LOW_BM25 from remaining positive ranks
        for p in pos_pubs[3:]:
            if sum(1 for _, st, _ in chosen if st == "MID_LOW_BM25") >= 4:
                break
            _add_candidate(p, "MID_LOW_BM25", "Fallback lower-rank real BM25 candidate")

        # 3. HARD_NEGATIVE_CONTROL (2 candidates: prefer low/mid lexical match in SAME domain or tangential domain)
        same_dom_weak = [
            p for p in reversed(pos_pubs[10:])
            if p not in chosen_set and _patent_domain_short(engine.patent_metadata_map[p]) == qdom
        ]
        cross_dom_mid = [
            p for p in pos_pubs[15:80]
            if p not in chosen_set and _patent_domain_short(engine.patent_metadata_map[p]) != qdom
        ]
        hard_pool = same_dom_weak[:15] + cross_dom_mid[:20]
        rng.shuffle(hard_pool)
        hard_picked = 0
        for p in hard_pool:
            if hard_picked >= 2:
                break
            p_dom = _patent_domain_short(engine.patent_metadata_map[p])
            reason = (
                f"Same-domain ({p_dom}) low-rank lexical distractor hard negative control"
                if p_dom == qdom
                else f"Cross-domain ({p_dom}) lexical-overlap hard negative control"
            )
            if _add_candidate(p, "HARD_NEGATIVE_CONTROL", reason):
                hard_picked += 1

        # 4. ZERO_BM25_CONTROL (2 genuine 0-score control candidates)
        zero_shuffled = list(zero_pubs)
        rng.shuffle(zero_shuffled)
        # Prefer cross-domain genuine zero matches first
        zero_cross = [p for p in zero_shuffled if _patent_domain_short(engine.patent_metadata_map[p]) != qdom]
        zero_ordered = zero_cross + [p for p in zero_shuffled if p not in set(zero_cross)]
        zero_picked = 0
        for p in zero_ordered:
            if zero_picked >= 2:
                break
            if _add_candidate(p, "ZERO_BM25_CONTROL", "Genuine zero BM25 score out-of-topic control candidate"):
                zero_picked += 1

        # Ensure exact candidates_per_query if zero_pubs was smaller
        for p in reversed(pos_pubs):
            if len(chosen) >= candidates_per_query:
                break
            _add_candidate(p, "MID_LOW_BM25", "Tail rank fill candidate")

        # Pilot batch mark: first query per domain contributes 1 from each of 4 strata = 4 x 7 = 28 pairs
        is_pilot_query = qdom not in seen_pilot_domains
        if is_pilot_query:
            seen_pilot_domains.add(qdom)
        pilot_strata_done: set[str] = set()

        for pub, stratum, reason in chosen[:candidates_per_query]:
            p_meta = engine.patent_metadata_map[pub]
            fam_info = family_map[pub]
            pair_id = f"{qid}_{pub}"

            if pub in rank_by_pub:
                bm_rank, bm_obj = rank_by_pub[pub]
                bm_score = round(float(bm_obj.bm25_score), 4)
                bm_cand = "True"
                ev_chunk_id = bm_obj.chunk_id
                src_url = bm_obj.source_url
                txt_status = bm_obj.text_availability_status
                rag_elig = str(bm_obj.rag_evidence_eligible)
                src_name = bm_obj.source_name
            else:
                bm_rank = ""
                bm_score = 0.0
                bm_cand = "False"
                ev_chunk_id = ""
                src_url = str(p_meta.get("source_url") or f"https://patents.google.com/patent/{pub}/en")
                verif_entry = engine.verified_pub_status.get(pub)
                if _is_html_mirror_record(p_meta):
                    txt_status = "HTML_SNIPPET_VERIFIED_ONLY"
                    rag_elig = "False"
                elif verif_entry:
                    txt_status = verif_entry[1]
                    rag_elig = str(txt_status in {"CLAIMS_AND_DESCRIPTION_VERIFIED", "DESCRIPTION_AVAILABLE"})
                else:
                    txt_status = "UNVERIFIED_LOCAL_TEXT"
                    rag_elig = "False"
                src_name = str(p_meta.get("source_name") or "Local Patent Corpus")

            pilot_tag = ""
            if is_pilot_query and stratum not in pilot_strata_done and len(pilot_strata_done) < 4:
                pilot_strata_done.add(stratum)
                pilot_tag = "PILOT_SESSION_01"
                pilot_pair_ids.append(pair_id)

            prev_ann = preserved_annotations.get(pair_id)
            if prev_ann is not None:
                if _normalize_q(qtxt) != prev_ann["query_text"]:
                    raise ValueError(
                        f"Fail-closed: query_text changed for already-labeled pair '{pair_id}' "
                        f"('{prev_ann['query_text']}' -> '{_normalize_q(qtxt)}'). "
                        "Refusing to carry stale human label to modified query."
                    )
                if pub != prev_ann["publication_number"]:
                    raise ValueError(f"Fail-closed: publication mismatch on labeled pair '{pair_id}'.")
            prev_ann = prev_ann or {}

            row_full = {
                "pair_id": pair_id,
                "query_id": qid,
                "query_version": QUERY_VERSION,
                "corpus_version": CORPUS_VERSION,
                "domain_id": qdom,
                "query_text": qtxt,
                "publication_number": pub,
                "patent_title": p_meta.get("title", ""),
                "patent_domain": _patent_domain_short(p_meta),
                "source_name": src_name,
                "source_url": src_url,
                "text_availability_status": txt_status,
                "rag_evidence_eligible": rag_elig,
                "family_id": fam_info["family_id"],
                "family_verification_status": fam_info["family_verification_status"],
                "evaluation_group_id": fam_info["evaluation_group_id"],
                "bm25_score": f"{bm_score:.4f}",
                "bm25_rank": str(bm_rank),
                "bm25_candidate": bm_cand,
                "evidence_chunk_id": ev_chunk_id,
                "sampling_stratum": stratum,
                "sampling_reason": reason,
                "random_seed": str(seed),
                "pilot_batch": pilot_tag,
                "human_relevance_label": prev_ann.get("human_relevance_label", ""),
                "reviewer_id": prev_ann.get("reviewer_id", ""),
                "review_status": prev_ann.get("review_status", "PENDING_HUMAN_REVIEW"),
                "review_notes": prev_ann.get("review_notes", ""),
                "reviewed_at": prev_ann.get("reviewed_at", ""),
            }
            queue_rows.append(row_full)

            safe_manifest_rows.append({
                "pair_id": pair_id,
                "query_id": qid,
                "query_version": QUERY_VERSION,
                "corpus_version": CORPUS_VERSION,
                "domain_id": qdom,
                "publication_number": pub,
                "patent_domain": _patent_domain_short(p_meta),
                "source_name": src_name,
                "text_availability_status": txt_status,
                "rag_evidence_eligible": rag_elig,
                "family_id": fam_info["family_id"],
                "family_verification_status": fam_info["family_verification_status"],
                "evaluation_group_id": fam_info["evaluation_group_id"],
                "bm25_score": f"{bm_score:.4f}",
                "bm25_rank": str(bm_rank),
                "bm25_candidate": bm_cand,
                "evidence_chunk_id": ev_chunk_id,
                "sampling_stratum": stratum,
                "sampling_reason": reason,
                "random_seed": str(seed),
                "pilot_batch": pilot_tag,
            })

            strata_counts[stratum] = strata_counts.get(stratum, 0) + 1
            domain_pair_counts[qdom] = domain_pair_counts.get(qdom, 0) + 1

    queue_fieldnames = list(queue_rows[0].keys()) if queue_rows else []
    safe_manifest_fieldnames = list(safe_manifest_rows[0].keys()) if safe_manifest_rows else []

    # Fail-closed check: no already-labeled pair may be dropped by seed or filtering changes
    new_pair_ids = {r["pair_id"] for r in queue_rows}
    dropped_labeled = sorted(pid for pid in preserved_annotations if pid not in new_pair_ids)
    if dropped_labeled:
        raise RuntimeError(
            f"Fail-closed: regenerating pool would drop {len(dropped_labeled)} labeled candidate(s): "
            f"{dropped_labeled[:5]}. Aborting without modifying disk."
        )

    # Multi-file staged write + backup prior to atomic commit
    staged_tmps: list[tuple[Path, Path]] = []
    try:
        q_tmp = _save_csv_staged_tmp(q_path, query_fieldnames, query_rows)
        staged_tmps.append((q_tmp, q_path))
        queue_tmp = _save_csv_staged_tmp(queue_path, queue_fieldnames, queue_rows)
        staged_tmps.append((queue_tmp, queue_path))
        man_tmp: Optional[Path] = None
        if manifest_path:
            man_tmp = _save_csv_staged_tmp(manifest_path, safe_manifest_fieldnames, safe_manifest_rows)
            staged_tmps.append((man_tmp, manifest_path))

        # Back up existing annotation store if overwriting
        if queue_path.exists():
            LabelStore(queue_path=queue_path).create_backup()

        for tmp_p, target_p in staged_tmps:
            os.replace(tmp_p, target_p)
    finally:
        for tmp_p, _ in staged_tmps:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass

    summary = {
        "task_code": "PAT-0700-D01-R01",
        "corpus_version": CORPUS_VERSION,
        "corpus_patents_sha256": _file_sha256(engine.patents_path),
        "corpus_chunks_sha256": _file_sha256(engine.chunks_path),
        "query_version": QUERY_VERSION,
        "queries_sha256": _file_sha256(q_path),
        "random_seed": seed,
        "total_queries": len(query_rows),
        "total_candidate_pairs": len(queue_rows),
        "unique_pair_ids": len(new_pair_ids),
        "unique_publications_sampled": len({r["publication_number"] for r in queue_rows}),
        "unique_evaluation_groups_sampled": len({r["evaluation_group_id"] for r in queue_rows}),
        "human_labels_count": sum(1 for r in queue_rows if str(r["human_relevance_label"]).strip() != ""),
        "pilot_session_01_count": len(pilot_pair_ids),
        "domain_query_counts": {
            dom: sum(1 for q in query_rows if q["domain_id"] == dom)
            for dom in sorted({q["domain_id"] for q in query_rows})
        },
        "domain_pair_counts": dict(sorted(domain_pair_counts.items())),
        "strata_counts": dict(sorted(strata_counts.items())),
        "query_creation_source_counts": {
            src: sum(1 for q in query_rows if q["creation_source"] == src)
            for src in sorted({q["creation_source"] for q in query_rows})
        },
        "family_audit_across_corpus": family_summary,
        "recall_scope_warning": (
            "Recall@K computed on this sampled 220-pair pool evaluates relative ranking inside the frozen "
            "candidate universe and MUST NOT be presented as true recall across the full patent universe."
        ),
        "files": {
            "queries_csv": str(q_path),
            "queries_sha256": _file_sha256(q_path),
            "safe_manifest_csv": str(manifest_path) if manifest_path else None,
            "safe_manifest_sha256": _file_sha256(manifest_path) if manifest_path and manifest_path.exists() else None,
        },
    }

    if summary_path:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        sum_tmp = summary_path.with_name(f"{summary_path.name}.staged.tmp")
        try:
            sum_tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(sum_tmp, summary_path)
        finally:
            if sum_tmp.exists():
                sum_tmp.unlink()

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate frozen multi-domain labeling pool (PAT-0700-D01)")
    parser.add_argument("--output-queries-path", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--output-queue-path", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--output-manifest-path", type=Path, default=DEFAULT_SAFE_MANIFEST_PATH)
    parser.add_argument("--output-summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--overwrite-existing", action="store_true", help="Explicitly permit audited migration over existing queue")
    args = parser.parse_args()

    res = build_general_labeling_pool(
        output_queries_path=args.output_queries_path,
        output_queue_path=args.output_queue_path,
        output_safe_manifest_path=args.output_manifest_path,
        output_summary_path=args.output_summary_path,
        seed=args.seed,
        overwrite_existing=args.overwrite_existing,
    )
    print(json.dumps({
        "total_queries": res["total_queries"],
        "total_candidate_pairs": res["total_candidate_pairs"],
        "unique_pair_ids": res["unique_pair_ids"],
        "pilot_session_01_count": res["pilot_session_01_count"],
        "human_labels_count": res["human_labels_count"],
        "strata_counts": res["strata_counts"],
        "domain_pair_counts": res["domain_pair_counts"],
    }, indent=2))
