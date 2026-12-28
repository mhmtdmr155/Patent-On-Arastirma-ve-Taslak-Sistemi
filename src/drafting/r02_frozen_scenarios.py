"""Frozen Pre-Registered R02 Evaluation Suite (7 Brand-New Inventions x EN/TR = 14 Scenarios).

ZERO overlap with:
- GMQ-01..GMQ-20 (13 dev + 7 locked final test queries)
- INV-01..INV-07 (R01 dev/regression benchmark scenarios)
- PILOT-EN / PILOT-TR
- UNSEEN-TR01..UNSEEN-TR07

Snapshot hash MUST be frozen BEFORE running R02 evaluations (GATE-6).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

FROZEN_EVAL_SCENARIOS_R02: list[dict[str, Any]] = [
    # DOMAIN_01 — Smart Irrigation & Soil Sensing
    {
        "scenario_id": "R02F-S01-EN",
        "invention_pair_id": "FINV-01",
        "domain_id": "DOMAIN_01",
        "language": "en",
        "title": "Subsurface TDR Root-Zone Irrigation Scheduler with Salinity Calibration",
        "technical_problem": "Saline greenhouse irrigation water skews standard soil moisture sensor readings and causes over-watering of root beds.",
        "proposed_solution": "A subsurface TDR probe measures bulk permittivity and electrical conductivity simultaneously to correct moisture readings before scheduling valve pulses.",
        "components": ["subsurface TDR probe", "conductivity electrode", "calibration controller", "pulse irrigation valve", "wireless logger"],
        "working_steps": "1. Measure soil permittivity and conductivity. 2. Apply salinity correction curve. 3. Trigger short irrigation valve pulses.",
    },
    {
        "scenario_id": "R02F-S01-TR",
        "invention_pair_id": "FINV-01",
        "domain_id": "DOMAIN_01",
        "language": "tr",
        "title": "Tuzluluk Kalibrasyonlu Toprak Altı TDR Kök Bölgesi Sulama Zamanlayıcısı",
        "technical_problem": "Tuzlu sera sulama suyu standart toprak nem sensörü ölçümlerini bozarak aşırı sulamaya yol açmaktadır.",
        "proposed_solution": "Toprak altı TDR probu dielektrik geçirgenliği ve elektriksel iletkenliği birlikte ölçerek vana darbelerini zamanlamadan önce tuzluluk düzeltmesi yapar.",
        "components": ["toprak altı TDR probu", "iletkenlik elektrotu", "kalibrasyon kontrolörü", "darbe sulama vanası", "kablosuz kayıt cihazı"],
        "working_steps": "1. Toprak dielektrik ve iletkenlik verisi ölçülür. 2. Tuzluluk düzeltme eğrisi uygulanır. 3. Kısa sulama vana darbeleri tetiklenir.",
    },
    # DOMAIN_02 — Battery Management & Energy Storage
    {
        "scenario_id": "R02F-S02-EN",
        "invention_pair_id": "FINV-02",
        "domain_id": "DOMAIN_02",
        "language": "en",
        "title": "Acoustic Impedance State-of-Health Monitor for Cylindrical Battery Modules",
        "technical_problem": "Surface voltage curves fail to reveal early internal gas buildup and electrolyte dry-out inside sealed cylindrical lithium-ion battery cells.",
        "proposed_solution": "An ultrasonic transducer pair clamps against module casings to track acoustic attenuation shifts correlated with cell aging and impedance growth.",
        "components": ["ultrasonic transducer", "acoustic coupling pad", "impedance analyzer", "BMS health processor", "module clamp bracket"],
        "working_steps": "1. Emit ultrasonic pulse through cell casing. 2. Record attenuation and phase shift. 3. Estimate battery state-of-health trend.",
    },
    {
        "scenario_id": "R02F-S02-TR",
        "invention_pair_id": "FINV-02",
        "domain_id": "DOMAIN_02",
        "language": "tr",
        "title": "Silindirik Batarya Modülleri İçin Akustik Empedans Sağlık Durumu İzleyicisi",
        "technical_problem": "Yüzey gerilim eğrileri kapalı silindirik lityum iyon batarya hücrelerindeki erken iç gaz oluşumunu ve elektrolit kurumasını gösterememektedir.",
        "proposed_solution": "Ultrasonik dönüştürücü çifti modül gövdesine bağlanarak hücre yaşlanması ve empedans artışıyla ilişkili akustik zayıflama değişimini izler.",
        "components": ["ultrasonik dönüştürücü", "akustik bağlama pedi", "empedans analizörü", "BMS sağlık işlemcisi", "modül kelepçesi"],
        "working_steps": "1. Hücre gövdesinden ultrasonik darbe gönderilir. 2. Zayıflama ve faz kayması kaydedilir. 3. Batarya sağlık durumu eğilimi tahmin edilir.",
    },
    # DOMAIN_03 — Wearable Health & Physiological Sensing
    {
        "scenario_id": "R02F-S03-EN",
        "invention_pair_id": "FINV-03",
        "domain_id": "DOMAIN_03",
        "language": "en",
        "title": "Gel-Free Capacitive Chest Strap for Ambulatory Respiration Monitoring",
        "technical_problem": "Conventional adhesive chest electrodes irritate sensitive skin during multi-day ambulatory respiration tracking without conductive gel.",
        "proposed_solution": "A washable textile strap weaves insulated capacitive sensing plates paired with a low-noise analog front end to measure ribcage expansion continuously.",
        "components": ["insulated textile electrode", "analog front end", "respiration band housing", "BLE radio", "rechargeable coin cell"],
        "working_steps": "1. Detect ribcage capacitance change without conductive gel. 2. Filter baseline wander in analog front end. 3. Transmit breath rate over BLE.",
    },
    {
        "scenario_id": "R02F-S03-TR",
        "invention_pair_id": "FINV-03",
        "domain_id": "DOMAIN_03",
        "language": "tr",
        "title": "Ayakta Solunum İzleme İçin Jelsiz Kapasitif Göğüs Bandı",
        "technical_problem": "Geleneksel yapışkan göğüs elektrotları iletken jel kullanmadan çok günlük solunum takibinde hassas ciltte tahrişe yol açmaktadır.",
        "proposed_solution": "Yıkanabilir tekstil bant yalıtımlı kapasitif algılama plakalarını düşük gürültülü analog ön uç ile birleştirerek göğüs kafesi genişlemesini sürekli ölçer.",
        "components": ["yalıtımlı tekstil elektrotu", "analog ön uç", "solunum bandı gövdesi", "BLE radyo modülü", "şarj edilebilir düğme pil"],
        "working_steps": "1. İletken jel kullanmadan göğüs kapasitans değişimi algılanır. 2. Analog ön uçta taban çizgisi kayması filtrelenir. 3. Solunum hızı BLE ile iletilir.",
    },
    # DOMAIN_04 — Industrial Machine Vision & Defect Detection
    {
        "scenario_id": "R02F-S04-EN",
        "invention_pair_id": "FINV-04",
        "domain_id": "DOMAIN_04",
        "language": "en",
        "title": "Dark-Field Photometric Stereo Solder Joint Void Detector",
        "technical_problem": "Specular reflections on curved tin-lead solder joints mask cold-joint micro-voids under standard bright-field PCB inspection cameras.",
        "proposed_solution": "Four azimuthally arranged dark-field LED rings capture sequential frames fused via photometric stereo into surface normal maps for automated void flagging.",
        "components": ["azimuthal LED ring", "telecentric camera", "photometric stereo processor", "PCB conveyor stage", "defect classifier"],
        "working_steps": "1. Trigger four directional dark-field LED frames. 2. Reconstruct solder surface normal map. 3. Flag cold-joint voids exceeding tolerance.",
    },
    {
        "scenario_id": "R02F-S04-TR",
        "invention_pair_id": "FINV-04",
        "domain_id": "DOMAIN_04",
        "language": "tr",
        "title": "Karanlık Alan Fotometrik Stereo Lehim Bağlantı Boşluğu Dedektörü",
        "technical_problem": "Eğrisel lehim bağlantılarındaki parlak yansımalar standart aydınlık alan PCB muayene kameralarında soğuk lehim boşluklarını gizlemektedir.",
        "proposed_solution": "Dört yönlü karanlık alan LED halkası ardışık kareler çekerek fotometrik stereo ile yüzey normal haritası oluşturur ve boşlukları işaretler.",
        "components": ["yönlü LED halkası", "telesentrik kamera", "fotometrik stereo işlemci", "PCB konveyör tablası", "kusur sınıflandırıcı"],
        "working_steps": "1. Dört yönlü karanlık alan LED karesi tetiklenir. 2. Lehim yüzey normal haritası çıkarılır. 3. Eşik üzerindeki soğuk lehim boşlukları işaretlenir.",
    },
    # DOMAIN_05 — Software & Computer Systems
    {
        "scenario_id": "R02F-S05-EN",
        "invention_pair_id": "FINV-05",
        "domain_id": "DOMAIN_05",
        "language": "en",
        "title": "Hardware-Attested Key Rotation Proxy for Multi-Tenant Databases",
        "technical_problem": "Long-lived static database credentials leak across containerized microservices when session keys are persisted in plaintext configuration files.",
        "proposed_solution": "An enclave-backed proxy rotates short-lived cryptographic access tokens bound to hardware attestation measurements without storing plaintext session keys.",
        "components": ["attestation verifier", "key rotation proxy", "enclave vault", "policy engine", "audit log store"],
        "working_steps": "1. Verify container hardware attestation quote. 2. Issue short-lived encrypted token without storing plaintext keys. 3. Log rotated access grant.",
    },
    {
        "scenario_id": "R02F-S05-TR",
        "invention_pair_id": "FINV-05",
        "domain_id": "DOMAIN_05",
        "language": "tr",
        "title": "Çok Kiracılı Veri Tabanları İçin Donanım Doğrulamalı Anahtar Döndürme Vekili",
        "technical_problem": "Oturum anahtarları düz metin yapılandırma dosyalarında tutulduğunda uzun ömürlü veri tabanı kimlik bilgileri mikroservisler arasında sızmaktadır.",
        "proposed_solution": "Güvenli bölge tabanlı vekil sunucu, düz metin oturum anahtarı saklamadan donanım doğrulama ölçümlerine bağlı kısa ömürlü kriptografik belirteçler döndürür.",
        "components": ["donanım doğrulayıcı", "anahtar döndürme vekili", "güvenli kasa modülü", "politika motoru", "denetim kayıt deposu"],
        "working_steps": "1. Kapsayıcı donanım doğrulama raporu doğrulanır. 2. Düz metin anahtar saklamadan kısa ömürlü şifreli belirteç üretilir. 3. Erişim izni kaydedilir.",
    },
    # DOMAIN_06 — Electronics, IoT & Robotics
    {
        "scenario_id": "R02F-S06-EN",
        "invention_pair_id": "FINV-06",
        "domain_id": "DOMAIN_06",
        "language": "en",
        "title": "Cable-Driven Surgical Manipulator Joint with Strain-Gauge Backlash Compensation",
        "technical_problem": "Elastic cable stretch in multi-joint robotic manipulators introduces positioning backlash during delicate precision insertion tasks.",
        "proposed_solution": "Paired proximal motor encoders and distal foil strain gauges drive a feed-forward tension compensator canceling hysteresis across the joint range.",
        "components": ["foil strain gauge", "proximal encoder", "cable tendon drive", "tension compensator", "distal joint hub"],
        "working_steps": "1. Read motor encoder and distal strain gauge signals. 2. Compute cable stretch error. 3. Apply feed-forward tension offset.",
    },
    {
        "scenario_id": "R02F-S06-TR",
        "invention_pair_id": "FINV-06",
        "domain_id": "DOMAIN_06",
        "language": "tr",
        "title": "Gerinim Ölçer Boşluk Telafili Kablo Tahrikli Robotik Eklem Manipülatörü",
        "technical_problem": "Çok eklemli robotik manipülatörlerdeki elastik kablo esnemesi hassas yerleştirme görevlerinde konumlandırma boşluğuna yol açmaktadır.",
        "proposed_solution": "Yakın uç motor kodlayıcısı ve uzak uç gerinim ölçer çifti, eklem aralığı boyunca histerezisi iptal eden ileri beslemeli gerilim telafisi sürer.",
        "components": ["gerinim ölçer", "motor kodlayıcısı", "kablo tahrik mekanizması", "gerilim telaficisi", "uzak eklem göbeği"],
        "working_steps": "1. Motor kodlayıcı ve uzak gerinim ölçer verisi okunur. 2. Kablo esneme hatası hesaplanır. 3. İleri beslemeli gerilim düzeltmesi uygulanır.",
    },
    # DOMAIN_07 — Scientific Research Technologies
    {
        "scenario_id": "R02F-S07-EN",
        "invention_pair_id": "FINV-07",
        "domain_id": "DOMAIN_07",
        "language": "en",
        "title": "Dual-Beam Raman Microfluidic Droplet Sorting Cartridge",
        "technical_problem": "Manual droplet picking in chemical screening assays suffers low throughput and cross-sample contamination between reagent chambers.",
        "proposed_solution": "A disposable polymer microfluidic cartridge integrates dual-beam Raman excitation fibers with a dielectrophoretic sorting electrode to route droplets automatically.",
        "components": ["polymer microfluidic chip", "Raman excitation fiber", "sorting electrode", "optical bandpass filter", "droplet junction"],
        "working_steps": "1. Focus dual-beam Raman fiber on flowing droplet. 2. Match spectral signature against threshold. 3. Energize sorting electrode to deflect target droplet.",
    },
    {
        "scenario_id": "R02F-S07-TR",
        "invention_pair_id": "FINV-07",
        "domain_id": "DOMAIN_07",
        "language": "tr",
        "title": "Çift Demetli Raman Mikroakışkan Damlacık Ayırma Kartuşu",
        "technical_problem": "Kimyasal tarama testlerinde manuel damlacık seçimi düşük verime ve reaktif odaları arasında çapraz numune kirlenmesine neden olmaktadır.",
        "proposed_solution": "Tek kullanımlık polimer mikroakışkan kartuş, çift demetli Raman uyarı fiberlerini dielektroforetik ayırma elektrotuyla birleştirerek damlacıkları otomatik yönlendirir.",
        "components": ["polimer mikroakışkan çip", "Raman uyarı fiberi", "ayırma elektrotu", "optik bant geçiren filtre", "damlacık kavşağı"],
        "working_steps": "1. Çift demetli Raman fiberi akan damlacığa odaklanır. 2. Spektral imza eşik değerle karşılaştırılır. 3. Hedef damlacığı saptırmak için ayırma elektrotu tetiklenir.",
    },
]


def compute_frozen_scenarios_sha256() -> str:
    blob = json.dumps(FROZEN_EVAL_SCENARIOS_R02, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest().lower()
