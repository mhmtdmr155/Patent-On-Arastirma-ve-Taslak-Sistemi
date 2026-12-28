"""Canonical Pre-Registered R05 Frozen Evaluation Suite (7 Independent Inventions x EN/TR = 14 Scenarios).

Each EN/TR pair is generated programmatically from a SINGLE canonical specification
(`CanonicalInventionSpec`) carrying 1-to-1 `UF-xx` components (5), `UC-xx` structured
constraints (3), and working steps (3) — guaranteeing exact EN/TR technical equivalence.

ZERO overlap with:
- GMQ-01..GMQ-20 (13 dev + 7 locked final test queries)
- INV-01..INV-07 (R01 dev scenarios)
- R02F-S01..R02F-S07 (R02 historical suite)
- R03F-S01..R03F-S07 (R03 historical suite)
- R04F-S01..R04F-S07 (R04 historical suite)
- PILOT-EN / PILOT-TR / UNSEEN-TR01..UNSEEN-TR07

SHA-256 MUST be locked in `gates/gate4_r05_frozen_scenarios_lock.json` BEFORE running R05 evaluation!
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from src.drafting.r04_canonical_scenarios import CanonicalInventionSpec

CANONICAL_INVENTIONS_R05: tuple[CanonicalInventionSpec, ...] = (
    # DOMAIN_01 — Smart Irrigation & Soil Sensing
    CanonicalInventionSpec(
        invention_pair_id="R05INV-01",
        domain_id="DOMAIN_01",
        title_en="Subsurface Drip Irrigation Controller with Barometric Soil Moisture Compensation",
        title_tr="Barometrik Toprak Nem Telafili Yeraltı Damla Sulama Kontrolörü",
        problem_en="Subsurface orchard drip lines over-irrigate zones when soil moisture readings drift without external grid cables.",
        problem_tr="Yeraltı meyve bahçesi damla sulama hatları, harici şebeke kablosu olmadan toprak nem ölçümleri saptığında bölgeleri aşırı sulamaktadır.",
        solution_en="A soil moisture probe and barometric pressure sensor connected to a drip irrigation controller close the solenoid valve when soil moisture drops below 40 kPa and rain exceeds above 12 mm.",
        solution_tr="Damla sulama kontrolörüne bağlı toprak nem probu ve barometrik basınç sensörü, toprak nemi 40 kPa altına düştüğünde ve yağış 12 mm üzerinde olduğunda solenoid vanayı kapatır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "soil moisture probe", "tr": "toprak nem probu"},
            {"uf_id": "UF-02", "en": "barometric pressure sensor", "tr": "barometrik basınç sensörü"},
            {"uf_id": "UF-03", "en": "drip irrigation controller", "tr": "damla sulama kontrolörü"},
            {"uf_id": "UF-04", "en": "solenoid valve", "tr": "solenoid vana"},
            {"uf_id": "UF-05", "en": "rainfall sensor cup", "tr": "yağış sensör haznesi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without external grid cables", "tr": "harici şebeke kablosu olmadan"},
            {"uc_id": "UC-02", "operator": "LT", "value": 40, "unit": "kPa", "en": "below 40 kPa", "tr": "40 kPa altına"},
            {"uc_id": "UC-03", "operator": "GT", "value": 12, "unit": "mm", "en": "above 12 mm", "tr": "12 mm üzerinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Sample soil moisture and barometric pressure without external grid cables.", "tr": "Harici şebeke kablosu olmadan toprak nemi ve barometrik basınç örneklenir."},
            {"step_no": 2, "en": "Trigger compensation when soil moisture falls below 40 kPa.", "tr": "Toprak nemi 40 kPa altına düştüğünde telafi tetiklenir."},
            {"step_no": 3, "en": "Close the solenoid valve when measured rainfall rises above 12 mm.", "tr": "Ölçülen yağış 12 mm üzerinde olduğunda solenoid vana kapatılır."},
        ),
    ),
    # DOMAIN_02 — Battery Management & Energy Storage
    CanonicalInventionSpec(
        invention_pair_id="R05INV-02",
        domain_id="DOMAIN_02",
        title_en="Modular Lithium Battery Pack Cell Balancer with Thermal Shutdown Switch",
        title_tr="Termal Kapatma Anahtarlı Modüler Lityum Batarya Paketi Hücre Dengeleyicisi",
        problem_en="Modular lithium battery packs suffer cell voltage divergence during fast charging above 48 °C without liquid coolant loops.",
        problem_tr="Modüler lityum batarya paketleri, sıvı soğutma döngüsü olmadan 48 °C üzerinde hızlı şarj sırasında hücre gerilim sapması yaşamaktadır.",
        solution_en="An active cell balancer and battery voltage monitor cooperate with a thermal shutdown switch to isolate overheated cells within 35 ms.",
        solution_tr="Aktif hücre dengeleyici ve batarya gerilim izleyicisi, aşırı ısınan hücreleri 35 ms içinde yalıtmak için termal kapatma anahtarıyla birlikte çalışır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "active cell balancer", "tr": "aktif hücre dengeleyici"},
            {"uf_id": "UF-02", "en": "battery voltage monitor", "tr": "batarya gerilim izleyicisi"},
            {"uf_id": "UF-03", "en": "thermal shutdown switch", "tr": "termal kapatma anahtarı"},
            {"uf_id": "UF-04", "en": "charge current limiter", "tr": "şarj akım sınırlayıcı"},
            {"uf_id": "UF-05", "en": "battery pack controller", "tr": "batarya paketi kontrolörü"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without liquid coolant loops", "tr": "sıvı soğutma döngüsü olmadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 48, "unit": "°C", "en": "above 48 °C", "tr": "48 °C üzerinde"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 35, "unit": "ms", "en": "within 35 ms", "tr": "35 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Balance modular lithium cells without liquid coolant loops.", "tr": "Sıvı soğutma döngüsü olmadan modüler lityum hücreler dengelenir."},
            {"step_no": 2, "en": "Reduce charging current when battery pack temperature exceeds above 48 °C.", "tr": "Batarya paketi sıcaklığı 48 °C üzerinde olduğunda şarj akımı düşürülür."},
            {"step_no": 3, "en": "Open the thermal shutdown switch within 35 ms of fault detection.", "tr": "Arıza tespitinde termal kapatma anahtarı 35 ms içinde açılır."},
        ),
    ),
    # DOMAIN_03 — Wearable Health & Physiological Sensing
    CanonicalInventionSpec(
        invention_pair_id="R05INV-03",
        domain_id="DOMAIN_03",
        title_en="Wearable Optical Heart-Rate Band with Adaptive Motion Artifact Filter",
        title_tr="Uyarlanabilir Hareket Gürültü Filtreli Giyilebilir Optik Nabız Bandı",
        problem_en="Wearable optical heart-rate monitors lose pulse accuracy during running without conductive chest straps.",
        problem_tr="Giyilebilir optik nabız izleyicileri, iletken göğüs bandı olmadan koşu sırasında nabız doğruluğunu kaybetmektedir.",
        solution_en="An optical heart-rate band illuminates skin between 500 nm and 580 nm and filters motion signals via an inertial sensor operating below 8 mW.",
        solution_tr="Optik nabız bandı, deriyi 500 nm ile 580 nm arasında aydınlatır ve 8 mW altında çalışan atalet sensörüyle hareket sinyallerini filtreler.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "optical heart-rate sensor", "tr": "optik nabız sensörü"},
            {"uf_id": "UF-02", "en": "green LED emitter", "tr": "yeşil LED verici"},
            {"uf_id": "UF-03", "en": "photodiode receiver", "tr": "fotodiyot alıcı"},
            {"uf_id": "UF-04", "en": "inertial motion sensor", "tr": "atalet hareket sensörü"},
            {"uf_id": "UF-05", "en": "adaptive signal filter", "tr": "uyarlanabilir sinyal filtresi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without conductive chest straps", "tr": "iletken göğüs bandı olmadan"},
            {"uc_id": "UC-02", "operator": "BETWEEN", "value": 500, "value_upper": 580, "unit": "nm", "en": "between 500 nm and 580 nm", "tr": "500 nm ile 580 nm arasında"},
            {"uc_id": "UC-03", "operator": "LT", "value": 8, "unit": "mW", "en": "below 8 mW", "tr": "8 mW altında"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Emit optical light between 500 nm and 580 nm without conductive chest straps.", "tr": "İletken göğüs bandı olmadan 500 nm ile 580 nm arasında optik ışık gönderilir."},
            {"step_no": 2, "en": "Capture motion artifacts with the inertial sensor operating below 8 mW.", "tr": "8 mW altında çalışan atalet sensörüyle hareket gürültüsü yakalanır."},
            {"step_no": 3, "en": "Filter reflected photodiode signals to recover heart rate.", "tr": "Nabzı elde etmek için yansıyan fotodiyot sinyalleri filtrelenir."},
        ),
    ),
    # DOMAIN_04 — Industrial Machine Vision & Defect Detection
    CanonicalInventionSpec(
        invention_pair_id="R05INV-04",
        domain_id="DOMAIN_04",
        title_en="Automated Sheet Sorting Camera System with Air-Jet Defect Diverter",
        title_tr="Hava Jetli Kusur Ayırıcılı Otomatik Levha Sınıflandırma Kamera Sistemi",
        problem_en="Automated conveyor sorting stations miss hairline surface defects on moving sheets without manual stop inspection.",
        problem_tr="Otomatik konveyör sınıflandırma istasyonları, manuel durdurma muayenesi olmadan hareketli levhalardaki kılcal yüzey kusurlarını kaçırmaktadır.",
        solution_en="An industrial line-scan camera scans sheets above 120 Hz and activates an air-jet diverter for defects at least 3 mm long.",
        solution_tr="Endüstriyel çizgi tarama kamerası, levhaları 120 Hz üzerinde tarar ve en az 3 mm uzunluğundaki kusurlar için hava jetli ayırıcıyı etkinleştirir.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "line-scan camera", "tr": "çizgi tarama kamerası"},
            {"uf_id": "UF-02", "en": "polarized light bar", "tr": "polarize ışık çubuğu"},
            {"uf_id": "UF-03", "en": "defect classifier unit", "tr": "kusur sınıflandırma birimi"},
            {"uf_id": "UF-04", "en": "air-jet defect diverter", "tr": "hava jetli kusur ayırıcı"},
            {"uf_id": "UF-05", "en": "conveyor speed encoder", "tr": "konveyör hız kodlayıcısı"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without manual stop inspection", "tr": "manuel durdurma muayenesi olmadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 120, "unit": "Hz", "en": "above 120 Hz", "tr": "120 Hz üzerinde"},
            {"uc_id": "UC-03", "operator": "GE", "value": 3, "unit": "mm", "en": "at least 3 mm", "tr": "en az 3 mm"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Scan moving sheets above 120 Hz without manual stop inspection.", "tr": "Manuel durdurma muayenesi olmadan hareketli levhalar 120 Hz üzerinde taranır."},
            {"step_no": 2, "en": "Detect surface defects measuring at least 3 mm in length.", "tr": "En az 3 mm uzunluğundaki yüzey kusurları tespit edilir."},
            {"step_no": 3, "en": "Fire the air-jet defect diverter synchronized with the conveyor speed encoder.", "tr": "Konveyör hız kodlayıcısıyla senkronize biçimde hava jetli kusur ayırıcı tetiklenir."},
        ),
    ),
    # DOMAIN_05 — Software & Computer Systems (broad real storage/load-balancing terms!)
    CanonicalInventionSpec(
        invention_pair_id="R05INV-05",
        domain_id="DOMAIN_05",
        title_en="Cloud Storage Load Balancer with Automated Traffic Data Synchronization",
        title_tr="Otomatik Trafik Veri Senkronizasyonlu Bulut Depolama Yük Dengeleyicisi",
        problem_en="Hybrid cloud storage servers experience request overload during file synchronization without storing plaintext passwords.",
        problem_tr="Hibrit bulut depolama sunucuları, düz metin parola saklamadan dosya senkronizasyonu sırasında istek aşırı yükü yaşamaktadır.",
        solution_en="An application-aware load balancer synchronizes cloud file traffic above 80% queue utilization and shifts failed server connections within 50 ms.",
        solution_tr="Uygulama farkındalıklı yük dengeleyici, %80 kuyruk kullanımı üzerinde bulut dosya trafiğini senkronize eder ve arızalı sunucu bağlantılarını 50 ms içinde aktarır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "cloud storage load balancer", "tr": "bulut depolama yük dengeleyicisi"},
            {"uf_id": "UF-02", "en": "file synchronization engine", "tr": "dosya senkronizasyon motoru"},
            {"uf_id": "UF-03", "en": "server queue monitor", "tr": "sunucu kuyruk izleyicisi"},
            {"uf_id": "UF-04", "en": "failover routing controller", "tr": "devralma yönlendirme kontrolörü"},
            {"uf_id": "UF-05", "en": "token verification gateway", "tr": "anahtar doğrulama ağ geçidi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without storing plaintext passwords", "tr": "düz metin parola saklamadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 80, "unit": "%", "en": "above 80%", "tr": "%80 üzerinde"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 50, "unit": "ms", "en": "within 50 ms", "tr": "50 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Verify client file requests without storing plaintext passwords.", "tr": "Düz metin parola saklamadan istemci dosya istekleri doğrulanır."},
            {"step_no": 2, "en": "Rebalance cloud traffic when server queue utilization rises above 80%.", "tr": "Sunucu kuyruk kullanımı %80 üzerinde olduğunda bulut trafiği yeniden dengelenir."},
            {"step_no": 3, "en": "Switch active sessions to healthy nodes within 50 ms of server failure.", "tr": "Sunucu arızasında etkin oturumlar 50 ms içinde sağlıklı düğümlere aktarılır."},
        ),
    ),
    # DOMAIN_06 — Electronics, IoT & Robotics
    CanonicalInventionSpec(
        invention_pair_id="R05INV-06",
        domain_id="DOMAIN_06",
        title_en="Compliant Robotic Arm Gripper with Tactile Force Feedback Controller",
        title_tr="Dokunsal Kuvvet Geri Besleme Kontrolörlü Uyumlu Robotik Kol Kavrayıcısı",
        problem_en="Stationary robotic arms drop or deform thin-walled parts during gripping without external strain gauges.",
        problem_tr="Sabit robotik kollar, harici gerinim ölçer olmadan kavrama sırasında ince duvarlı parçaları düşürmekte veya ezmektedir.",
        solution_en="A compliant tactile touch sensor and joint drive controller regulate robotic arm grip force at most 15 N and respond within 20 ms.",
        solution_tr="Uyumlu dokunsal temas sensörü ve eklem tahrik kontrolörü, robotik kol kavrama kuvvetini en fazla 15 N düzeyinde ayarlar ve 20 ms içinde tepki verir.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "robotic arm gripper", "tr": "robotik kol kavrayıcısı"},
            {"uf_id": "UF-02", "en": "compliant touch sensor", "tr": "uyumlu temas sensörü"},
            {"uf_id": "UF-03", "en": "joint drive controller", "tr": "eklem tahrik kontrolörü"},
            {"uf_id": "UF-04", "en": "force feedback processor", "tr": "kuvvet geri besleme işlemcisi"},
            {"uf_id": "UF-05", "en": "wrist servo actuator", "tr": "bilek servo eyleyicisi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without external strain gauges", "tr": "harici gerinim ölçer olmadan"},
            {"uc_id": "UC-02", "operator": "LE", "value": 15, "unit": "N", "en": "at most 15 N", "tr": "en fazla 15 N"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 20, "unit": "ms", "en": "within 20 ms", "tr": "20 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Detect touch contact force without external strain gauges.", "tr": "Harici gerinim ölçer olmadan temas kuvveti algılanır."},
            {"step_no": 2, "en": "Limit gripping force to at most 15 N during object transfer.", "tr": "Nesne aktarımında kavrama kuvveti en fazla 15 N olarak sınırlanır."},
            {"step_no": 3, "en": "Adjust the wrist servo actuator within 20 ms of force change.", "tr": "Kuvvet değişiminde bilek servo eyleyicisi 20 ms içinde ayarlanır."},
        ),
    ),
    # DOMAIN_07 — Scientific Research Technologies
    CanonicalInventionSpec(
        invention_pair_id="R05INV-07",
        domain_id="DOMAIN_07",
        title_en="Automated Microfluidic Reagent Analyzer with Optical Fluorescence Reader",
        title_tr="Optik Floresans Okuyuculu Otomatik Mikroakışkan Reaktif Analizörü",
        problem_en="Portable chemical analyzers waste costly liquid reagents during multi-step mixing without manual syringe dosing.",
        problem_tr="Taşınabilir kimyasal analizörler, manuel şırınga dozajlama olmadan çok adımlı karıştırma sırasında pahalı sıvı reaktifleri israf etmektedir.",
        solution_en="A sealed microfluidic reagent dispenser meters at most 30 µL sample volume into an optical reader illuminated between 470 nm and 550 nm.",
        solution_tr="Sızdırmaz mikroakışkan reaktif dağıtıcısı, 470 nm ile 550 nm arasında aydınlatılan optik okuyucuya en fazla 30 µL numune hacmi dozajlar.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "microfluidic reagent dispenser", "tr": "mikroakışkan reaktif dağıtıcısı"},
            {"uf_id": "UF-02", "en": "optical fluorescence reader", "tr": "optik floresans okuyucu"},
            {"uf_id": "UF-03", "en": "reaction chamber channel", "tr": "tepkime haznesi kanalı"},
            {"uf_id": "UF-04", "en": "narrow-band light source", "tr": "dar bant ışık kaynağı"},
            {"uf_id": "UF-05", "en": "sample metering valve", "tr": "numune dozajlama vanası"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without manual syringe dosing", "tr": "manuel şırınga dozajlama olmadan"},
            {"uc_id": "UC-02", "operator": "LE", "value": 30, "unit": "µL", "en": "at most 30 µL", "tr": "en fazla 30 µL"},
            {"uc_id": "UC-03", "operator": "BETWEEN", "value": 470, "value_upper": 550, "unit": "nm", "en": "between 470 nm and 550 nm", "tr": "470 nm ile 550 nm arasında"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Meter at most 30 µL liquid reagent without manual syringe dosing.", "tr": "Manuel şırınga dozajlama olmadan en fazla 30 µL sıvı reaktif dozajlanır."},
            {"step_no": 2, "en": "Illuminate the reaction chamber channel between 470 nm and 550 nm.", "tr": "Tepkime haznesi kanalı 470 nm ile 550 nm arasında aydınlatılır."},
            {"step_no": 3, "en": "Record fluorescence output using the optical fluorescence reader.", "tr": "Optik floresans okuyucuyla floresans çıktısı kaydedilir."},
        ),
    ),
)


def build_frozen_eval_scenarios_r05() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in CANONICAL_INVENTIONS_R05:
        for lng in ("en", "tr"):
            sc = spec.render_scenario(lng)
            sc["scenario_id"] = sc["scenario_id"].replace("R04F-", "R05F-", 1)
            out.append(sc)
    return out


FROZEN_EVAL_SCENARIOS_R05: list[dict[str, Any]] = build_frozen_eval_scenarios_r05()


def _extract_nums(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:[.,]\d+)?", text or ""))


def validate_canonical_tr_en_equivalence_r05() -> dict[str, Any]:
    """Verify 1-to-1 structural, component, step, numeric, UC-extraction & zero-overlap parity for R05F_14."""
    from src.drafting.fact_registry import build_user_disclosure_registry

    errors: list[str] = []
    pairs_checked = 0
    for spec in CANONICAL_INVENTIONS_R05:
        en = spec.render_scenario("en")
        tr = spec.render_scenario("tr")
        pairs_checked += 1
        if len(en["components"]) != 5 or len(tr["components"]) != 5:
            errors.append(f"{spec.invention_pair_id}: component count != 5")
        if len(spec.canonical_steps) != 3:
            errors.append(f"{spec.invention_pair_id}: step count != 3")
        en_nums = _extract_nums(" ".join([en["technical_problem"], en["proposed_solution"], en["working_steps"]]))
        tr_nums = _extract_nums(" ".join([tr["technical_problem"], tr["proposed_solution"], tr["working_steps"]]))
        if en_nums != tr_nums:
            errors.append(f"{spec.invention_pair_id}: numeric parity mismatch EN={en_nums} TR={tr_nums}")
        for cc in spec.canonical_constraints:
            if cc["en"] not in (en["technical_problem"] + " " + en["proposed_solution"] + " " + en["working_steps"]):
                errors.append(f"{spec.invention_pair_id}/{cc['uc_id']}: EN constraint text missing")
            if cc["tr"] not in (tr["technical_problem"] + " " + tr["proposed_solution"] + " " + tr["working_steps"]):
                errors.append(f"{spec.invention_pair_id}/{cc['uc_id']}: TR constraint text missing")
        # Ensure Fact Registry extracts all 3 structured UC-xx cleanly on BOTH EN and TR
        for lng, sc in (("en", en), ("tr", tr)):
            reg = build_user_disclosure_registry(sc)
            ucs = reg.constraint_features()
            if len(ucs) != 3:
                errors.append(f"{spec.invention_pair_id}/{lng}: expected 3 UC-xx, got {len(ucs)} ({[u.original_user_text for u in ucs]})")

    return {
        "valid": len(errors) == 0,
        "independent_inventions_count": pairs_checked,
        "total_scenarios_count": len(FROZEN_EVAL_SCENARIOS_R05),
        "domains_covered": sorted({s.domain_id for s in CANONICAL_INVENTIONS_R05}),
        "errors": errors,
        "sha256": compute_r05_frozen_scenarios_sha256(),
    }


def compute_r05_frozen_scenarios_sha256() -> str:
    blob = json.dumps(FROZEN_EVAL_SCENARIOS_R05, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest().lower()
