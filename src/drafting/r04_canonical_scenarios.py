"""Canonical Pre-Registered R04 Frozen Evaluation Suite (7 Independent Inventions x EN/TR = 14 Scenarios).

Remediates ChatGPT Finding F:
- Every EN/TR scenario pair is generated programmatically from a SINGLE canonical
  structured specification (`CanonicalInventionSpec`) carrying explicit 1-to-1
  `UF-xx` components, `UC-xx` constraints (exact operator, numeric value, SI unit,
  negation), and working steps — guaranteeing strict EN/TR technical equivalence.

ZERO overlap with:
- GMQ-01..GMQ-20 (13 dev + 7 locked final test queries)
- INV-01..INV-07 (R01 dev scenarios)
- R02F-S01..R02F-S07 (R02 historical suite)
- R03F-S01..R03F-S07 (R03 historical suite)
- PILOT-EN / PILOT-TR
- UNSEEN-TR01..UNSEEN-TR07

SHA-256 MUST be locked in `gates/gate6_r04_frozen_scenarios_lock.json` BEFORE running R04 Stage 3!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Any


@dataclass(frozen=True)
class CanonicalInventionSpec:
    invention_pair_id: str
    domain_id: str
    title_en: str
    title_tr: str
    problem_en: str
    problem_tr: str
    solution_en: str
    solution_tr: str
    canonical_components: tuple[dict[str, str], ...]
    canonical_constraints: tuple[dict[str, Any], ...]
    canonical_steps: tuple[dict[str, Any], ...]

    def render_scenario(self, lang: str) -> dict[str, Any]:
        is_tr = lang == "tr"
        suffix = "TR" if is_tr else "EN"
        idx_num = int(self.invention_pair_id.split("-")[1])
        comps = [c["tr"] if is_tr else c["en"] for c in self.canonical_components]
        steps_lines = [
            f"{st['step_no']}. {st['tr'] if is_tr else st['en']}"
            for st in self.canonical_steps
        ]
        return {
            "scenario_id": f"R04F-S{idx_num:02d}-{suffix}",
            "invention_pair_id": self.invention_pair_id,
            "domain_id": self.domain_id,
            "language": lang,
            "title": self.title_tr if is_tr else self.title_en,
            "technical_problem": self.problem_tr if is_tr else self.problem_en,
            "proposed_solution": self.solution_tr if is_tr else self.solution_en,
            "components": comps,
            "working_steps": " ".join(steps_lines),
            "canonical_constraints": [dict(c) for c in self.canonical_constraints],
        }


CANONICAL_INVENTIONS_R04: tuple[CanonicalInventionSpec, ...] = (
    # DOMAIN_01 — Smart Irrigation & Soil Sensing
    CanonicalInventionSpec(
        invention_pair_id="R04INV-01",
        domain_id="DOMAIN_01",
        title_en="Gravity-Fed Root-Zone Drip Irrigation Manifold with Rain-Cutoff Check Valve",
        title_tr="Yağmur Kesme Çek Valfli Yerçekimi Beslemeli Kök Bölgesi Damla Sulama Manifoldu",
        problem_en="Orchard drip irrigation lines waste water during rainfall when valve manifolds misread soil suction without buried power cables.",
        problem_tr="Meyve bahçesi damla sulama hatları, gömülü güç kablosu olmadan vana manifoldları toprak emişini yanlış okuduğunda yağış sırasında su israf etmektedir.",
        solution_en="A soil moisture tensiometer and rain-cutoff check valve mounted on a drip manifold open irrigation valves below 35 kPa suction and close them at least 15 mm rainfall.",
        solution_tr="Damla manifolduna monte edilen toprak nem tensiyometresi ve yağmur kesme çek valfi, 35 kPa altında sulama vanasını açar ve en az 15 mm yağışta vanayı kapatır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "drip irrigation manifold", "tr": "damla sulama manifoldu"},
            {"uf_id": "UF-02", "en": "soil moisture tensiometer", "tr": "toprak nem tensiyometresi"},
            {"uf_id": "UF-03", "en": "rain-cutoff check valve", "tr": "yağmur kesme çek valfi"},
            {"uf_id": "UF-04", "en": "rainfall gauge cup", "tr": "yağmur ölçüm haznesi"},
            {"uf_id": "UF-05", "en": "flow control center", "tr": "akış kontrol merkezi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without buried power cables", "tr": "gömülü güç kablosu olmadan"},
            {"uc_id": "UC-02", "operator": "LT", "value": 35, "unit": "kPa", "en": "below 35 kPa", "tr": "35 kPa altında"},
            {"uc_id": "UC-03", "operator": "GE", "value": 15, "unit": "mm", "en": "at least 15 mm", "tr": "en az 15 mm"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Read soil moisture tension without buried power cables.", "tr": "Gömülü güç kablosu olmadan toprak nem gerilimi okunur."},
            {"step_no": 2, "en": "Open the drip manifold valve when soil suction drops below 35 kPa.", "tr": "Toprak emişi 35 kPa altına düştüğünde damla manifold vanası açılır."},
            {"step_no": 3, "en": "Close the rain-cutoff check valve after accumulating at least 15 mm rainfall.", "tr": "En az 15 mm yağış biriktiğinde yağmur kesme çek valfi kapatılır."},
        ),
    ),
    # DOMAIN_02 — Battery Management & Energy Storage
    CanonicalInventionSpec(
        invention_pair_id="R04INV-02",
        domain_id="DOMAIN_02",
        title_en="Lithium Battery Pack Isolation Monitor with Pre-Charge Resistor Relay",
        title_tr="Ön Şarj Direnç Röleli Lityum Batarya Paketi İzolasyon İzleyicisi",
        problem_en="Multi-cell lithium battery packs experience arcing damage during high-temperature startup above 55 °C without external cooling fans.",
        problem_tr="Çok hücreli lityum batarya paketleri, harici soğutma fanı olmadan 55 °C üzerinde başlatma sırasında ark hasarı yaşamaktadır.",
        solution_en="A shunt current sensor and pre-charge resistor relay pair with a battery pack isolation monitor to interrupt fault currents within 40 ms.",
        solution_tr="Şönt akım sensörü ve ön şarj direnç rölesi, 40 ms içinde arıza akımlarını kesmek için batarya paketi izolasyon izleyicisiyle eşleşir.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "battery pack isolation monitor", "tr": "batarya paketi izolasyon izleyicisi"},
            {"uf_id": "UF-02", "en": "shunt current sensor", "tr": "şönt akım sensörü"},
            {"uf_id": "UF-03", "en": "pre-charge resistor relay", "tr": "ön şarj direnç rölesi"},
            {"uf_id": "UF-04", "en": "thermal cutoff switch", "tr": "termal kesme anahtarı"},
            {"uf_id": "UF-05", "en": "pack controller", "tr": "paket kontrolörü"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without external cooling fans", "tr": "harici soğutma fanı olmadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 55, "unit": "°C", "en": "above 55 °C", "tr": "55 °C üzerinde"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 40, "unit": "ms", "en": "within 40 ms", "tr": "40 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Measure pack leakage current without external cooling fans.", "tr": "Harici soğutma fanı olmadan paket kaçak akımı ölçülür."},
            {"step_no": 2, "en": "Engage the pre-charge resistor relay when cell temperature exceeds above 55 °C.", "tr": "Hücre sıcaklığı 55 °C üzerinde olduğunda ön şarj direnç rölesi devreye alınır."},
            {"step_no": 3, "en": "Isolate the lithium battery pack within 40 ms upon fault detection.", "tr": "Arıza algılandığında lityum batarya paketi 40 ms içinde yalıtılır."},
        ),
    ),
    # DOMAIN_03 — Wearable Health & Physiological Sensing
    CanonicalInventionSpec(
        invention_pair_id="R04INV-03",
        domain_id="DOMAIN_03",
        title_en="Wrist-Worn Optical Pulse Waveform Sensor with Accelerometer Motion Compensation",
        title_tr="İvmeölçer Hareket Telafili Bileğe Takılan Optik Nabız Dalga Formu Sensörü",
        problem_en="Wearable pulse waveform monitors suffer motion distortion during brisk walking without adhesive electrodes.",
        problem_tr="Giyilebilir nabız dalga formu izleyicileri, yapışkan elektrot olmadan tempolu yürüyüş sırasında hareket bozulmasına uğramaktadır.",
        solution_en="An optical emitter-detector pair between 520 nm and 660 nm combines with a triaxial accelerometer filter operating below 10 mW to recover pulse waveforms.",
        solution_tr="520 nm ile 660 nm arasındaki optik verici-algılayıcı çifti, nabız dalga formlarını kurtarmak için 10 mW altında çalışan üç eksenli ivmeölçer filtresiyle birleşir.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "optical pulse sensor", "tr": "optik nabız sensörü"},
            {"uf_id": "UF-02", "en": "dual-wavelength LED emitter", "tr": "çift dalga boylu LED verici"},
            {"uf_id": "UF-03", "en": "photodiode detector", "tr": "fotodiyot algılayıcı"},
            {"uf_id": "UF-04", "en": "triaxial accelerometer", "tr": "üç eksenli ivmeölçer"},
            {"uf_id": "UF-05", "en": "motion compensation processor", "tr": "hareket telafisi işlemcisi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without adhesive electrodes", "tr": "yapışkan elektrot olmadan"},
            {"uc_id": "UC-02", "operator": "LT", "value": 10, "unit": "mW", "en": "below 10 mW", "tr": "10 mW altında"},
            {"uc_id": "UC-03", "operator": "BETWEEN", "value": 520, "value_upper": 660, "unit": "nm", "en": "between 520 nm and 660 nm", "tr": "520 nm ile 660 nm arasında"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Illuminate wrist skin between 520 nm and 660 nm without adhesive electrodes.", "tr": "Yapışkan elektrot olmadan bilek derisi 520 nm ile 660 nm arasında aydınlatılır."},
            {"step_no": 2, "en": "Subtract accelerometer motion baseline while operating below 10 mW.", "tr": "10 mW altında çalışırken ivmeölçer hareket tabanı çıkarılır."},
            {"step_no": 3, "en": "Output compensated pulse waveform samples.", "tr": "Telafi edilmiş nabız dalga formu örnekleri çıktılanır."},
        ),
    ),
    # DOMAIN_04 — Industrial Machine Vision & Defect Detection
    CanonicalInventionSpec(
        invention_pair_id="R04INV-04",
        domain_id="DOMAIN_04",
        title_en="Dual-Angle Conveyor Optical Inspection Station with Pneumatic Reject Actuator",
        title_tr="Pnömatik Ayırma Eyleyicili Çift Açılı Konveyör Optik Muayene İstasyonu",
        problem_en="High-speed conveyor lines miss shallow edge cracks on opaque sheets without manual recalibration during lighting shifts.",
        problem_tr="Yüksek hızlı konveyör hatları, aydınlatma değişimleri sırasında manuel yeniden kalibrasyon olmadan opak levhalardaki sığ kenar çatlaklarını kaçırmaktadır.",
        solution_en="A dual-angle line-scan camera samples surface frames above 100 Hz and actuates a pneumatic reject nozzle for defects at least 2 mm wide.",
        solution_tr="Çift açılı çizgi tarama kamerası, 100 Hz üzerinde yüzey karelerini örnekler ve en az 2 mm genişliğindeki kusurlar için pnömatik ayırma nozulunu çalıştırır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "line-scan inspection camera", "tr": "çizgi tarama muayene kamerası"},
            {"uf_id": "UF-02", "en": "dual-angle LED illuminator", "tr": "çift açılı LED aydınlatıcı"},
            {"uf_id": "UF-03", "en": "defect segmentation processor", "tr": "kusur bölütleyici işlemci"},
            {"uf_id": "UF-04", "en": "pneumatic reject actuator", "tr": "pnömatik ayırma eyleyicisi"},
            {"uf_id": "UF-05", "en": "conveyor encoder", "tr": "konveyör kodlayıcısı"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without manual recalibration", "tr": "manuel yeniden kalibrasyon olmadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 100, "unit": "Hz", "en": "above 100 Hz", "tr": "100 Hz üzerinde"},
            {"uc_id": "UC-03", "operator": "GE", "value": 2, "unit": "mm", "en": "at least 2 mm", "tr": "en az 2 mm"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Capture dual-angle frames above 100 Hz without manual recalibration.", "tr": "Manuel yeniden kalibrasyon olmadan 100 Hz üzerinde çift açılı kareler alınır."},
            {"step_no": 2, "en": "Segment surface defect regions measuring at least 2 mm wide.", "tr": "En az 2 mm genişliğindeki yüzey kusur bölgeleri bölütlenir."},
            {"step_no": 3, "en": "Fire the pneumatic reject actuator synchronized with the conveyor encoder.", "tr": "Konveyör kodlayıcısıyla senkronize olarak pnömatik ayırma eyleyicisi tetiklenir."},
        ),
    ),
    # DOMAIN_05 — Software & Computer Systems
    CanonicalInventionSpec(
        invention_pair_id="R04INV-05",
        domain_id="DOMAIN_05",
        title_en="Distributed Key-Value Storage Cluster with Quorum Log Backpressure Limiter",
        title_tr="Çoğunluk Günlüğü Geri Basınç Sınırlayıcılı Dağıtık Anahtar-Değer Depolama Kümesi",
        problem_en="Distributed key-value storage nodes stall during replica failover when disk queues saturate without storing plaintext credentials.",
        problem_tr="Dağıtık anahtar-değer depolama düğümleri, düz metin parola saklamadan disk kuyrukları doygunluğa ulaştığında kopya devralma sırasında durmaktadır.",
        solution_en="A write-ahead log quorum monitor throttles incoming writes above 75% queue utilization and completes replica failover within 30 ms.",
        solution_tr="Önden yazma günlüğü çoğunluk izleyicisi, %75 kullanım üzerinde gelen yazma isteklerini sınırlar ve 30 ms içinde kopya devralmayı tamamlar.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "distributed key-value node", "tr": "dağıtık anahtar-değer düğümü"},
            {"uf_id": "UF-02", "en": "write-ahead log monitor", "tr": "önden yazma günlüğü izleyicisi"},
            {"uf_id": "UF-03", "en": "quorum coordinator", "tr": "çoğunluk koordinatörü"},
            {"uf_id": "UF-04", "en": "backpressure rate limiter", "tr": "geri basınç hız sınırlayıcı"},
            {"uf_id": "UF-05", "en": "replica failover controller", "tr": "kopya devralma kontrolörü"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without storing plaintext credentials", "tr": "düz metin parola saklamadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 75, "unit": "%", "en": "above 75%", "tr": "%75 üzerinde"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 30, "unit": "ms", "en": "within 30 ms", "tr": "30 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Authenticate cluster writes without storing plaintext credentials.", "tr": "Düz metin parola saklamadan küme yazma istekleri doğrulanır."},
            {"step_no": 2, "en": "Apply backpressure throttling when disk queue utilization rises above 75%.", "tr": "Disk kuyruk kullanımı %75 üzerinde olduğunda geri basınç sınırlaması uygulanır."},
            {"step_no": 3, "en": "Commit leader failover across quorum nodes within 30 ms.", "tr": "Çoğunluk düğümlerinde lider devralma 30 ms içinde tamamlanır."},
        ),
    ),
    # DOMAIN_06 — Electronics, IoT & Robotics
    CanonicalInventionSpec(
        invention_pair_id="R04INV-06",
        domain_id="DOMAIN_06",
        title_en="Articulated Robotic Gripper Wrist with Capacitive Force Pad and Torque Limiter",
        title_tr="Kapasitif Kuvvet Pedli ve Tork Sınırlayıcılı Eklemli Robotik Kavrayıcı Bilek",
        problem_en="Industrial robotic gripper arms crush fragile enclosures during pick-and-place cycles without external load cells.",
        problem_tr="Endüstriyel robotik kavrayıcı kollar, harici yük hücresi olmadan tutma ve yerleştirme döngülerinde hassas muhafazaları ezmektedir.",
        solution_en="A capacitive force pad coupled to a joint torque limiter caps robotic grip force at most 12 N and reacts within 25 ms of contact.",
        solution_tr="Eklem tork sınırlayıcısına bağlı kapasitif kuvvet pedi, robotik kavrama kuvvetini en fazla 12 N düzeyinde tutar ve temas anında 25 ms içinde tepki verir.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "robotic gripper wrist", "tr": "robotik kavrayıcı bilek"},
            {"uf_id": "UF-02", "en": "capacitive force pad", "tr": "kapasitif kuvvet pedi"},
            {"uf_id": "UF-03", "en": "joint torque limiter", "tr": "eklem tork sınırlayıcısı"},
            {"uf_id": "UF-04", "en": "servo actuator", "tr": "servo eyleyici"},
            {"uf_id": "UF-05", "en": "contact controller", "tr": "temas kontrolörü"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without external load cells", "tr": "harici yük hücresi olmadan"},
            {"uc_id": "UC-02", "operator": "WITHIN", "value": 25, "unit": "ms", "en": "within 25 ms", "tr": "25 ms içinde"},
            {"uc_id": "UC-03", "operator": "LE", "value": 12, "unit": "N", "en": "at most 12 N", "tr": "en fazla 12 N"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Measure finger contact pressure without external load cells.", "tr": "Harici yük hücresi olmadan parmak temas basıncı ölçülür."},
            {"step_no": 2, "en": "Limit servo actuation force to at most 12 N during grasp.", "tr": "Kavrama sırasında servo hareket kuvveti en fazla 12 N olarak sınırlanır."},
            {"step_no": 3, "en": "Trigger the joint torque limiter within 25 ms of contact.", "tr": "Temas anında eklem tork sınırlayıcısı 25 ms içinde tetiklenir."},
        ),
    ),
    # DOMAIN_07 — Scientific Research Technologies
    CanonicalInventionSpec(
        invention_pair_id="R04INV-07",
        domain_id="DOMAIN_07",
        title_en="Microfluidic Optical Assay Cartridge with Narrow-Band LED Photodiode Readout",
        title_tr="Dar Bant LED Fotodiyot Okumalı Mikroakışkan Optik Analiz Kartuşu",
        problem_en="Benchtop analytical assays suffer reagent cross-contamination between test channels without manual pipetting.",
        problem_tr="Tezgah üstü analitik testler, manuel pipetleme olmadan test kanalları arasında reaktif çapraz kirlenmesine maruz kalmaktadır.",
        solution_en="A sealed microfluidic optical assay cartridge routes at most 50 µL liquid sample under narrow-band LED illumination between 450 nm and 540 nm for photodiode readout.",
        solution_tr="Sızdırmaz mikroakışkan optik analiz kartuşu, fotodiyot okuma için en fazla 50 µL sıvı numuneyi 450 nm ile 540 nm arasındaki dar bant LED aydınlatması altına yönlendirir.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "microfluidic assay cartridge", "tr": "mikroakışkan analiz kartuşu"},
            {"uf_id": "UF-02", "en": "narrow-band LED illuminator", "tr": "dar bant LED aydınlatıcı"},
            {"uf_id": "UF-03", "en": "optical cuvette channel", "tr": "optik küvet kanalı"},
            {"uf_id": "UF-04", "en": "photodiode readout array", "tr": "fotodiyot okuma dizisi"},
            {"uf_id": "UF-05", "en": "capillary inlet port", "tr": "kapiler giriş portu"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without manual pipetting", "tr": "manuel pipetleme olmadan"},
            {"uc_id": "UC-02", "operator": "BETWEEN", "value": 450, "value_upper": 540, "unit": "nm", "en": "between 450 nm and 540 nm", "tr": "450 nm ile 540 nm arasında"},
            {"uc_id": "UC-03", "operator": "LE", "value": 50, "unit": "µL", "en": "at most 50 µL", "tr": "en fazla 50 µL"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Draw at most 50 µL sample into the microfluidic assay cartridge without manual pipetting.", "tr": "Manuel pipetleme olmadan mikroakışkan analiz kartuşuna en fazla 50 µL numune alınır."},
            {"step_no": 2, "en": "Illuminate the optical cuvette channel between 450 nm and 540 nm.", "tr": "Optik küvet kanalı 450 nm ile 540 nm arasında aydınlatılır."},
            {"step_no": 3, "en": "Record continuous absorbance signals using the photodiode readout array.", "tr": "Fotodiyot okuma dizisiyle sürekli soğurma sinyalleri kaydedilir."},
        ),
    ),
)


def build_frozen_eval_scenarios_r04() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in CANONICAL_INVENTIONS_R04:
        out.append(spec.render_scenario("en"))
        out.append(spec.render_scenario("tr"))
    return out


FROZEN_EVAL_SCENARIOS_R04: list[dict[str, Any]] = build_frozen_eval_scenarios_r04()


def _extract_numeric_unit_multiset(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:[.,]\d+)?", text or ""))


def validate_canonical_tr_en_equivalence() -> dict[str, Any]:
    """Programmatically verify 1-to-1 structural, component, step, numeric & constraint parity across EN/TR twins."""
    errors: list[str] = []
    pairs_checked = 0
    for spec in CANONICAL_INVENTIONS_R04:
        en = spec.render_scenario("en")
        tr = spec.render_scenario("tr")
        pairs_checked += 1
        if len(en["components"]) != len(tr["components"]) or len(en["components"]) != 5:
            errors.append(f"{spec.invention_pair_id}: component count mismatch")
        if len(spec.canonical_steps) != 3:
            errors.append(f"{spec.invention_pair_id}: step count != 3")
        en_nums = _extract_numeric_unit_multiset(
            " ".join([en["technical_problem"], en["proposed_solution"], en["working_steps"]])
        )
        tr_nums = _extract_numeric_unit_multiset(
            " ".join([tr["technical_problem"], tr["proposed_solution"], tr["working_steps"]])
        )
        if en_nums != tr_nums:
            errors.append(f"{spec.invention_pair_id}: numeric parity mismatch EN={en_nums} TR={tr_nums}")
        for cc in spec.canonical_constraints:
            if cc["en"] not in (en["technical_problem"] + " " + en["proposed_solution"] + " " + en["working_steps"]):
                errors.append(f"{spec.invention_pair_id}/{cc['uc_id']}: EN constraint missing in rendered text")
            if cc["tr"] not in (tr["technical_problem"] + " " + tr["proposed_solution"] + " " + tr["working_steps"]):
                errors.append(f"{spec.invention_pair_id}/{cc['uc_id']}: TR constraint missing in rendered text")

    return {
        "valid": len(errors) == 0,
        "independent_inventions_count": pairs_checked,
        "total_scenarios_count": len(FROZEN_EVAL_SCENARIOS_R04),
        "domains_covered": sorted({s.domain_id for s in CANONICAL_INVENTIONS_R04}),
        "errors": errors,
        "sha256": compute_r04_frozen_scenarios_sha256(),
    }


def compute_r04_frozen_scenarios_sha256() -> str:
    blob = json.dumps(FROZEN_EVAL_SCENARIOS_R04, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest().lower()
