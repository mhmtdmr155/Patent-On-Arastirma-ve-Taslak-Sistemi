"""Canonical Pre-Registered R07 Frozen Evaluation Suite (7 Independent Inventions x EN/TR = 14 Scenarios).

Each EN/TR pair is generated programmatically from a SINGLE canonical specification
(`CanonicalInventionSpec`) carrying:
- 5 explicit `UF-xx` components
- 3 structured `UC-xx` constraints (negation + 2 numeric SI bounds/ranges)
- Explicit `UR-xx` technical relations (including mandatory spatial/geometric placements
  for 6 of 7 domains + signal/control/sequence relations for DOMAIN_05)
- 3 numbered working steps

ZERO overlap with:
- GMQ-01..GMQ-20 (13 dev + 7 locked final test queries)
- INV-01..INV-07 (R01 dev scenarios)
- R02F-S01..R02F-S07 (R02 historical suite)
- R03F-S01..R03F-S07 (R03 historical suite)
- R04F-S01..R04F-S07 (R04 historical suite)
- R05F-S01..R05F-S07 (R05 historical suite)
- Live irrigation demo scenarios

SHA-256 MUST be locked in `gates/r07_frozen_config_and_suite_lock.json` BEFORE running R07 evaluation!
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from src.drafting.r04_canonical_scenarios import CanonicalInventionSpec

CANONICAL_INVENTIONS_R07: tuple[CanonicalInventionSpec, ...] = (
    # DOMAIN_01 — Smart Irrigation & Greenhouse Fertigation
    CanonicalInventionSpec(
        invention_pair_id="R07INV-01",
        domain_id="DOMAIN_01",
        title_en="Dual-Zone Greenhouse Fertigation Mixing Manifold with Inline EC and Moisture Shutoff",
        title_tr="Hat İçi İletkenlik ve Nem Kesmeli Çift Bölgeli Sera Gübreleme Sulama Manifoldu",
        problem_en="Greenhouse fertigation manifolds drift in nutrient concentration when EC and soil moisture probes sit apart without pressurized mains pump.",
        problem_tr="Sera gübreleme sulama manifoldları, basınçlı şebeke pompası olmadan iletkenlik ve toprak nem probları ayrı yerleştirildiğinde besin yoğunluğunu şaşırmaktadır.",
        solution_en="An inline EC probe and soil moisture sensor mounted side-by-side on a mixing manifold regulate a shutoff valve when soil moisture drops below 30 kPa and rain accumulation rises above 25 mm.",
        solution_tr="Karıştırma manifoldu üzerinde yan yana yerleştirilen hat içi iletkenlik probu ve toprak nem sensörü, toprak nemi 30 kPa altına düştüğünde ve yağış birikimi 25 mm üzerinde olduğunda kesme vanasını düzenler.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "inline EC probe", "tr": "hat içi iletkenlik probu"},
            {"uf_id": "UF-02", "en": "soil moisture sensor", "tr": "toprak nem sensörü"},
            {"uf_id": "UF-03", "en": "mixing manifold", "tr": "karıştırma manifoldu"},
            {"uf_id": "UF-04", "en": "shutoff valve", "tr": "kesme vanası"},
            {"uf_id": "UF-05", "en": "fertigation controller", "tr": "gübreleme kontrolörü"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without pressurized mains pump", "tr": "basınçlı şebeke pompası olmadan"},
            {"uc_id": "UC-02", "operator": "LT", "value": 30, "unit": "kPa", "en": "below 30 kPa", "tr": "30 kPa altına"},
            {"uc_id": "UC-03", "operator": "GT", "value": 25, "unit": "mm", "en": "above 25 mm", "tr": "25 mm üzerinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Measure conductivity and moisture from probes mounted side-by-side without pressurized mains pump.", "tr": "Basınçlı şebeke pompası olmadan yan yana yerleştirilen problardan iletkenlik ve nem ölçülür."},
            {"step_no": 2, "en": "Adjust nutrient dosing when soil moisture drops below 30 kPa.", "tr": "Toprak nemi 30 kPa altına düştüğünde besin dozajı ayarlanır."},
            {"step_no": 3, "en": "Close the shutoff valve when rainfall rises above 25 mm.", "tr": "Yağış 25 mm üzerinde olduğunda kesme vanası kapatılır."},
        ),
    ),
    # DOMAIN_02 — Battery Management & Energy Storage
    CanonicalInventionSpec(
        invention_pair_id="R07INV-02",
        domain_id="DOMAIN_02",
        title_en="Bi-Directional Battery Module Equalization Bus with Over-Current Fuse Interrupt",
        title_tr="Aşırı Akım Sigorta Kesicili Çift Yönlü Batarya Modülü Dengeleme Bara Hattı",
        problem_en="Series-linked lithium battery modules suffer runaway voltage drift during fast discharge above 52 °C without external cooling blower.",
        problem_tr="Seri bağlı lityum batarya modülleri, harici soğutma fanı olmadan 52 °C üzerinde hızlı deşarj sırasında kaçak gerilim sapması yaşamaktadır.",
        solution_en="An equalization bus and cell current sensor connected in series feed an over-current fuse interrupt and bus controller to isolate faulty battery modules within 30 ms.",
        solution_tr="Seri bağlı dengeleme bara hattı ve hücre akım sensörü, arızalı batarya modüllerini 30 ms içinde yalıtmak için aşırı akım sigorta kesicisi ve bara kontrolörünü besler.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "equalization bus", "tr": "dengeleme bara hattı"},
            {"uf_id": "UF-02", "en": "cell current sensor", "tr": "hücre akım sensörü"},
            {"uf_id": "UF-03", "en": "over-current fuse interrupt", "tr": "aşırı akım sigorta kesicisi"},
            {"uf_id": "UF-04", "en": "bus controller", "tr": "bara kontrolörü"},
            {"uf_id": "UF-05", "en": "thermal sense strip", "tr": "termal algılama şeridi"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without external cooling blower", "tr": "harici soğutma fanı olmadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 52, "unit": "°C", "en": "above 52 °C", "tr": "52 °C üzerinde"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 30, "unit": "ms", "en": "within 30 ms", "tr": "30 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Monitor battery modules connected in series without external cooling blower.", "tr": "Harici soğutma fanı olmadan seri bağlı batarya modülleri izlenir."},
            {"step_no": 2, "en": "Flag thermal drift when thermal sense strip reads above 52 °C.", "tr": "Termal algılama şeridi 52 °C üzerinde ölçüm yaptığında sapma işaretlenir."},
            {"step_no": 3, "en": "Trigger the over-current fuse interrupt within 30 ms.", "tr": "Aşırı akım sigorta kesicisi 30 ms içinde tetiklenir."},
        ),
    ),
    # DOMAIN_03 — Wearable Health & Physiological Sensing
    CanonicalInventionSpec(
        invention_pair_id="R07INV-03",
        domain_id="DOMAIN_03",
        title_en="Ring-Mounted Dual-Band Optical Oxygen Saturation Sensor with Motion Gate",
        title_tr="Hareket Kapılı Yüzük Tipi Çift Bant Optik Oksijen Doygunluk Sensörü",
        problem_en="Compact optical oxygen sensors mounted on fingers lose pulse reliability during hand swings without fingertip adhesive tape.",
        problem_tr="Parmağa takılan kompakt optik oksijen sensörleri, parmak ucu yapışkan bandı olmadan el hareketleri sırasında nabız güvenilirliğini kaybetmektedir.",
        solution_en="A dual-band optical emitter and photodiode window arranged side-by-side inside a wearable ring band illuminate tissue between 620 nm and 940 nm while a motion gate processor operates below 6 mW.",
        solution_tr="Giyilebilir yüzük gövdesi içinde yan yana yerleştirilen çift bant optik verici ve fotodiyot penceresi dokuyu 620 nm ile 940 nm arasında aydınlatır ve hareket kapısı işlemcisi 6 mW altında çalışır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "dual-band optical emitter", "tr": "çift bant optik verici"},
            {"uf_id": "UF-02", "en": "photodiode window", "tr": "fotodiyot penceresi"},
            {"uf_id": "UF-03", "en": "wearable ring band", "tr": "giyilebilir yüzük gövdesi"},
            {"uf_id": "UF-04", "en": "motion gate processor", "tr": "hareket kapısı işlemcisi"},
            {"uf_id": "UF-05", "en": "miniature accelerometer", "tr": "minyatür ivmeölçer"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without fingertip adhesive tape", "tr": "parmak ucu yapışkan bandı olmadan"},
            {"uc_id": "UC-02", "operator": "BETWEEN", "value": 620, "value_upper": 940, "unit": "nm", "en": "between 620 nm and 940 nm", "tr": "620 nm ile 940 nm arasında"},
            {"uc_id": "UC-03", "operator": "LT", "value": 6, "unit": "mW", "en": "below 6 mW", "tr": "6 mW altında"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Emit light between 620 nm and 940 nm from emitters arranged side-by-side without fingertip adhesive tape.", "tr": "Parmak ucu yapışkan bandı olmadan yan yana yerleştirilen vericilerden 620 nm ile 940 nm arasında ışık gönderilir."},
            {"step_no": 2, "en": "Suppress hand motion noise with the miniature accelerometer operating below 6 mW.", "tr": "6 mW altında çalışan minyatür ivmeölçer ile el hareket gürültüsü bastırılır."},
            {"step_no": 3, "en": "Output gated oxygen saturation estimates from the motion gate processor.", "tr": "Hareket kapısı işlemcisinden filtrelenmiş oksijen doygunluğu tahminleri üretilir."},
        ),
    ),
    # DOMAIN_04 — Industrial Machine Vision & Defect Detection
    CanonicalInventionSpec(
        invention_pair_id="R07INV-04",
        domain_id="DOMAIN_04",
        title_en="Multi-Spectral Conveyor Bottle Seam Inspector with High-Speed Reject Pusher",
        title_tr="Yüksek Hızlı Ayırma İticili Çok Spektrumlu Konveyör Şişe Dikiş Muayene Sistemi",
        problem_en="Fast glass bottling conveyors miss hairline seam cracks around curved necks without manual batch sampling.",
        problem_tr="Hızlı cam şişeleme konveyörleri, manuel parti örneklemesi olmadan eğrisel boyun çevresindeki kılcal dikiş çatlaklarını kaçırmaktadır.",
        solution_en="A multi-spectral inspection camera and ring collimator aligned coaxially scan moving bottles above 150 Hz and trigger a reject pusher for seam flaws at least 4 mm long.",
        solution_tr="Eş eksenli hizalanmış çok spektrumlu muayene kamerası ve halka kolimatör hareketli şişeleri 150 Hz üzerinde tarar ve en az 4 mm uzunluğundaki dikiş kusurlarında ayırma iticisini tetikler.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "multi-spectral inspection camera", "tr": "çok spektrumlu muayene kamerası"},
            {"uf_id": "UF-02", "en": "ring collimator", "tr": "halka kolimatör"},
            {"uf_id": "UF-03", "en": "seam flaw analyzer", "tr": "dikiş kusur analizörü"},
            {"uf_id": "UF-04", "en": "reject pusher", "tr": "ayırma iticisi"},
            {"uf_id": "UF-05", "en": "optical bottle gate", "tr": "optik şişe kapısı"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without manual batch sampling", "tr": "manuel parti örneklemesi olmadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 150, "unit": "Hz", "en": "above 150 Hz", "tr": "150 Hz üzerinde"},
            {"uc_id": "UC-03", "operator": "GE", "value": 4, "unit": "mm", "en": "at least 4 mm", "tr": "en az 4 mm"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Capture bottle neck views aligned coaxially above 150 Hz without manual batch sampling.", "tr": "Manuel parti örneklemesi olmadan eş eksenli hizalanmış şişe boynu görüntüleri 150 Hz üzerinde yakalanır."},
            {"step_no": 2, "en": "Detect seam cracks measuring at least 4 mm long using the seam flaw analyzer.", "tr": "Dikiş kusur analizörü ile en az 4 mm uzunluğundaki dikiş çatlakları saptanır."},
            {"step_no": 3, "en": "Actuate the reject pusher synchronized with the optical bottle gate.", "tr": "Optik şişe kapısıyla senkronize biçimde ayırma iticisi çalıştırılır."},
        ),
    ),
    # DOMAIN_05 — Software & Computer Systems (signal/data-flow & conditional trigger focus)
    CanonicalInventionSpec(
        invention_pair_id="R07INV-05",
        domain_id="DOMAIN_05",
        title_en="Replicated Edge Cache Router with Epoch Fencing and Tail-Latency Throttler",
        title_tr="Dönem Çitlemeli ve Kuyruk Gecikmesi Sınırlayıcılı Çoğaltılmış Uç Önbellek Yönlendiricisi",
        problem_en="Distributed edge cache nodes serve stale object entries during partition failover without storing plaintext session keys.",
        problem_tr="Dağıtık uç önbellek düğümleri, düz metin oturum anahtarı saklamadan ağ bölünmesi devralması sırasında bayat nesne kayıtları sunmaktadır.",
        solution_en="An epoch fencing verifier feeds a replicated cache router that throttles burst writes above 85% buffer utilization and reroutes stale leader requests within 40 ms.",
        solution_tr="Dönem çitleme doğrulayıcısı, %85 tampon kullanımı üzerinde ani yazma trafiğini sınırlayan ve bayat lider isteklerini 40 ms içinde yeniden yönlendiren çoğaltılmış önbellek yönlendiricisini besler.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "epoch fencing verifier", "tr": "dönem çitleme doğrulayıcısı"},
            {"uf_id": "UF-02", "en": "replicated cache router", "tr": "çoğaltılmış önbellek yönlendiricisi"},
            {"uf_id": "UF-03", "en": "buffer utilization monitor", "tr": "tampon kullanım izleyicisi"},
            {"uf_id": "UF-04", "en": "tail-latency throttler", "tr": "kuyruk gecikmesi sınırlayıcısı"},
            {"uf_id": "UF-05", "en": "replica state table", "tr": "kopya durum tablosu"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without storing plaintext session keys", "tr": "düz metin oturum anahtarı saklamadan"},
            {"uc_id": "UC-02", "operator": "GT", "value": 85, "unit": "%", "en": "above 85%", "tr": "%85 üzerinde"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 40, "unit": "ms", "en": "within 40 ms", "tr": "40 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Validate incoming epoch tokens without storing plaintext session keys.", "tr": "Düz metin oturum anahtarı saklamadan gelen dönem belirteçleri doğrulanır."},
            {"step_no": 2, "en": "Transmit throttle commands when buffer utilization rises above 85%.", "tr": "Tampon kullanımı %85 üzerinde olduğunda sınırlama komutları iletilir."},
            {"step_no": 3, "en": "Update the replica state table and fail over within 40 ms.", "tr": "Kopya durum tablosu güncellenir ve 40 ms içinde devralma tamamlanır."},
        ),
    ),
    # DOMAIN_06 — Electronics, IoT & Robotics
    CanonicalInventionSpec(
        invention_pair_id="R07INV-06",
        domain_id="DOMAIN_06",
        title_en="Dual-Finger Pneumatic Assembly Gripper with Optical Slip Detector and Force Cap",
        title_tr="Optik Kayma Dedektörlü ve Kuvvet Sınırlayıcılı Çift Parmaklı Pnömatik Montaj Kavrayıcısı",
        problem_en="Automated pneumatic grippers drop or crush polished metal housings during high-speed assembly without external torque wrenches.",
        problem_tr="Otomatik pnömatik kavrayıcılar, harici tork anahtarı olmadan yüksek hızlı montaj sırasında parlak metal muhafazaları düşürmekte veya ezmektedir.",
        solution_en="Two compliant gripping jaws mounted opposing each other carry an optical slip detector feeding a pneumatic pressure controller to cap clamping force at most 18 N and respond within 15 ms.",
        solution_tr="Karşılıklı yerleştirilen iki uyumlu kavrama çenesi, sıkma kuvvetini en fazla 18 N düzeyinde sınırlamak ve 15 ms içinde tepki vermek için pnömatik basınç kontrolörünü besleyen bir optik kayma dedektörü taşır.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "compliant gripping jaws", "tr": "uyumlu kavrama çeneleri"},
            {"uf_id": "UF-02", "en": "optical slip detector", "tr": "optik kayma dedektörü"},
            {"uf_id": "UF-03", "en": "pneumatic pressure controller", "tr": "pnömatik basınç kontrolörü"},
            {"uf_id": "UF-04", "en": "force cap valve", "tr": "kuvvet sınırlama valfi"},
            {"uf_id": "UF-05", "en": "assembly arm flange", "tr": "montaj kolu flanşı"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without external torque wrenches", "tr": "harici tork anahtarı olmadan"},
            {"uc_id": "UC-02", "operator": "LE", "value": 18, "unit": "N", "en": "at most 18 N", "tr": "en fazla 18 N"},
            {"uc_id": "UC-03", "operator": "WITHIN", "value": 15, "unit": "ms", "en": "within 15 ms", "tr": "15 ms içinde"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Grasp parts between jaws mounted opposing each other without external torque wrenches.", "tr": "Harici tork anahtarı olmadan karşılıklı yerleştirilen çeneler arasında parçalar kavranır."},
            {"step_no": 2, "en": "Limit jaw clamping force to at most 18 N via the force cap valve.", "tr": "Kuvvet sınırlama valfi ile çene sıkma kuvveti en fazla 18 N olarak sınırlanır."},
            {"step_no": 3, "en": "Adjust pneumatic pressure within 15 ms when the optical slip detector triggers.", "tr": "Optik kayma dedektörü tetiklendiğinde pnömatik basınç 15 ms içinde ayarlanır."},
        ),
    ),
    # DOMAIN_07 — Scientific Research Technologies
    CanonicalInventionSpec(
        invention_pair_id="R07INV-07",
        domain_id="DOMAIN_07",
        title_en="Capillary Electrophoresis Micro-Chip Analyzer with Dual-Detector Absorbance Cell",
        title_tr="Çift Dedektörlü Soğurma Hücreli Kapiler Elektroforez Mikroçip Analizörü",
        problem_en="Field biochemistry analyzers lose separation repeatability across sample channels without manual pipette loading.",
        problem_tr="Saha biyokimya analizörleri, manuel pipet yüklemesi olmadan numune kanalları arasında ayrıştırma tekrarlanabilirliğini kaybetmektedir.",
        solution_en="An absorbance detector cell and reference photodiode positioned in parallel along a capillary micro-chip meter at most 25 µL analyte solution under optical illumination between 420 nm and 510 nm.",
        solution_tr="Kapiler mikroçip boyunca paralel yerleştirilen bir soğurma dedektörü hücresi ve referans fotodiyot, 420 nm ile 510 nm arasında optik aydınlatma altında en fazla 25 µL analit çözeltisi ölçer.",
        canonical_components=(
            {"uf_id": "UF-01", "en": "absorbance detector cell", "tr": "soğurma dedektörü hücresi"},
            {"uf_id": "UF-02", "en": "reference photodiode", "tr": "referans fotodiyot"},
            {"uf_id": "UF-03", "en": "capillary micro-chip", "tr": "kapiler mikroçip"},
            {"uf_id": "UF-04", "en": "micro-dose injector", "tr": "mikro doz enjektörü"},
            {"uf_id": "UF-05", "en": "band-limited light emitter", "tr": "bant sınırlı ışık verici"},
        ),
        canonical_constraints=(
            {"uc_id": "UC-01", "operator": "NEGATION", "value": None, "unit": None, "en": "without manual pipette loading", "tr": "manuel pipet yüklemesi olmadan"},
            {"uc_id": "UC-02", "operator": "LE", "value": 25, "unit": "µL", "en": "at most 25 µL", "tr": "en fazla 25 µL"},
            {"uc_id": "UC-03", "operator": "BETWEEN", "value": 420, "value_upper": 510, "unit": "nm", "en": "between 420 nm and 510 nm", "tr": "420 nm ile 510 nm arasında"},
        ),
        canonical_steps=(
            {"step_no": 1, "en": "Load at most 25 µL sample using the micro-dose injector without manual pipette loading.", "tr": "Manuel pipet yüklemesi olmadan mikro doz enjektörü ile en fazla 25 µL numune yüklenir."},
            {"step_no": 2, "en": "Illuminate detectors positioned in parallel between 420 nm and 510 nm.", "tr": "Paralel yerleştirilen dedektörler 420 nm ile 510 nm arasında aydınlatılır."},
            {"step_no": 3, "en": "Record differential absorbance across the capillary micro-chip.", "tr": "Kapiler mikroçip boyunca fark soğurma sinyali kaydedilir."},
        ),
    ),
)


def build_frozen_eval_scenarios_r07() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in CANONICAL_INVENTIONS_R07:
        for lng in ("en", "tr"):
            sc = spec.render_scenario(lng)
            sc["scenario_id"] = sc["scenario_id"].replace("R04F-", "R07F-", 1)
            out.append(sc)
    return out


FROZEN_EVAL_SCENARIOS_R07: list[dict[str, Any]] = build_frozen_eval_scenarios_r07()


def _extract_nums(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:[.,]\d+)?", text or ""))


def validate_canonical_tr_en_equivalence_r07() -> dict[str, Any]:
    """Verify 1-to-1 TR/EN component, step, numeric, UC-xx, UR-xx parity AND zero overlap with prior suites."""
    from src.drafting.fact_registry import build_user_disclosure_registry
    from src.drafting.r02_frozen_scenarios import FROZEN_EVAL_SCENARIOS_R02
    from src.drafting.r03_frozen_scenarios import FROZEN_EVAL_SCENARIOS_R03
    from src.drafting.r04_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R04
    from src.drafting.r05_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R05

    errors: list[str] = []
    prior_titles: set[str] = set()
    for prior_suite in (FROZEN_EVAL_SCENARIOS_R02, FROZEN_EVAL_SCENARIOS_R03, FROZEN_EVAL_SCENARIOS_R04, FROZEN_EVAL_SCENARIOS_R05):
        for ps in prior_suite:
            prior_titles.add(str(ps.get("title") or "").strip().lower())
    prior_titles.add("barometrik telafili toprak kazıklı toprak nem akış kontrol merkezi")
    prior_titles.add("barometric compensated soil stake moisture flow control center")

    pairs_checked = 0
    for spec in CANONICAL_INVENTIONS_R07:
        en = spec.render_scenario("en")
        tr = spec.render_scenario("tr")
        pairs_checked += 1
        if en["title"].strip().lower() in prior_titles or tr["title"].strip().lower() in prior_titles:
            errors.append(f"{spec.invention_pair_id}: title overlaps a prior suite")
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

        reg_en = build_user_disclosure_registry(en)
        reg_tr = build_user_disclosure_registry(tr)
        for lng, reg in (("en", reg_en), ("tr", reg_tr)):
            ucs = reg.constraint_features()
            if len(ucs) != 3:
                errors.append(f"{spec.invention_pair_id}/{lng}: expected 3 UC-xx, got {len(ucs)} ({[u.original_user_text for u in ucs]})")

        mand_en = sorted({r.relation_subtype for r in reg_en.relations if r.mandatory_in_claims})
        mand_tr = sorted({r.relation_subtype for r in reg_tr.relations if r.mandatory_in_claims})
        if mand_en != mand_tr:
            errors.append(f"{spec.invention_pair_id}: mandatory UR parity mismatch EN={mand_en} TR={mand_tr}")

    # Check zero overlap with GMQ query IDs
    for sc in FROZEN_EVAL_SCENARIOS_R07:
        if "GMQ-" in sc["scenario_id"]:
            errors.append(f"{sc['scenario_id']}: overlaps GMQ ID space")

    return {
        "valid": len(errors) == 0,
        "independent_inventions_count": pairs_checked,
        "total_scenarios_count": len(FROZEN_EVAL_SCENARIOS_R07),
        "domains_covered": sorted({s.domain_id for s in CANONICAL_INVENTIONS_R07}),
        "errors": errors,
        "sha256": compute_r07_frozen_scenarios_sha256(),
    }


def compute_r07_frozen_scenarios_sha256() -> str:
    blob = json.dumps(FROZEN_EVAL_SCENARIOS_R07, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest().lower()
