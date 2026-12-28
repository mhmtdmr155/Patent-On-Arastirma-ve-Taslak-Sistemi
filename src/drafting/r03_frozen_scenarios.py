"""Brand-New Pre-Registered R03 Frozen Evaluation Suite (7 Inventions x EN/TR = 14 Scenarios).

ZERO overlap with:
- GMQ-01..GMQ-20 (13 dev + 7 locked final test queries)
- INV-01..INV-07 (R01 dev scenarios)
- R02F-S01..R02F-S07 (R02 historical frozen suite — no longer unseen!)
- PILOT-EN / PILOT-TR
- UNSEEN-TR01..UNSEEN-TR07

SHA-256 MUST be locked to `gates/gate6_r03_frozen_scenarios_lock.json` BEFORE running R03 Stage 4!
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

FROZEN_EVAL_SCENARIOS_R03: list[dict[str, Any]] = [
    # DOMAIN_01 — Smart Irrigation & Soil Sensing
    {
        "scenario_id": "R03F-S01-EN",
        "invention_pair_id": "R03INV-01",
        "domain_id": "DOMAIN_01",
        "language": "en",
        "title": "Barometric-Compensated Soil Moisture Flow Control Center with Ground Stake",
        "technical_problem": "Outdoor irrigation sensor assemblies misread soil moisture during rapid atmospheric pressure shifts without buried mains power cables.",
        "proposed_solution": "A side-by-side barometric sensor and soil moisture probe mounted along a ground stake feed a flow control center regulating irrigation valves automatically below 45 kPa.",
        "components": ["soil moisture sensor", "barometric sensor", "ground stake housing", "flow control center", "irrigation valve"],
        "working_steps": "1. Sample barometric pressure and soil moisture without buried mains power cables. 2. Compensate reading when moisture drops below 45 kPa. 3. Actuate irrigation valve.",
    },
    {
        "scenario_id": "R03F-S01-TR",
        "invention_pair_id": "R03INV-01",
        "domain_id": "DOMAIN_01",
        "language": "tr",
        "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
        "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
        "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, 45 kPa altında sulama vanasını düzenleyen akış kontrol merkezini besler.",
        "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
        "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Nem 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
    },
    # DOMAIN_02 — Battery Management & Energy Storage
    {
        "scenario_id": "R03F-S02-EN",
        "invention_pair_id": "R03INV-02",
        "domain_id": "DOMAIN_02",
        "language": "en",
        "title": "AC-Coupled Welded Contactor Fault Detector for Electrified Battery Packs",
        "technical_problem": "High-voltage lithium-ion battery packs risk unsafe energized terminals when main contactors weld closed above 60 °C without secondary mechanical interlocks.",
        "proposed_solution": "An AC coupling injection circuit monitors voltage oscillation across battery pack contactor terminals to detect welded contacts within 50 ms before disconnecting auxiliary rails.",
        "components": ["AC coupling circuit", "battery pack contactor", "voltage sense divider", "fault detector IC", "pack controller"],
        "working_steps": "1. Inject low-amplitude AC test signal across contactor without secondary mechanical interlocks. 2. Measure coupled response above 60 °C. 3. Flag welded contactor within 50 ms.",
    },
    {
        "scenario_id": "R03F-S02-TR",
        "invention_pair_id": "R03INV-02",
        "domain_id": "DOMAIN_02",
        "language": "tr",
        "title": "Elektrikli Batarya Paketleri İçin AC Kuplajlı Yapışmış Kontaktör Dedektörü",
        "technical_problem": "Yüksek gerilimli lityum iyon batarya paketleri ikincil mekanik kilit olmadan 60 °C üzerinde ana kontaktör yapıştığında tehlikeli enerji taşır.",
        "proposed_solution": "AC kuplaj enjeksiyon devresi kontaktör uçları arasındaki gerilim salınımını izleyerek 50 ms içinde yapışmış kontağı tespit eder.",
        "components": ["AC kuplaj devresi", "batarya kontaktörü", "gerilim bölücü sensör", "arıza tespit entegresi", "paket kontrolörü"],
        "working_steps": "1. İkincil mekanik kilit olmadan kontaktöre düşük AC test sinyali uygulanır. 2. 60 °C üzerinde yanıt ölçülür. 3. 50 ms içinde yapışmış kontaktör işaretlenir.",
    },
    # DOMAIN_03 — Wearable Health & Physiological Sensing
    {
        "scenario_id": "R03F-S03-EN",
        "invention_pair_id": "R03INV-03",
        "domain_id": "DOMAIN_03",
        "language": "en",
        "title": "Clip-On Optical Vital Signs Monitor with Ambient Light Rejection",
        "technical_problem": "Portable vital signs clip sensors lose pulse accuracy during outdoor walking without conductive gel or adhesive patches.",
        "proposed_solution": "A spring-loaded clip housing pairs dual-wavelength optical detectors with a synchronized ambient subtraction circuit consuming below 8 mW.",
        "components": ["clip sensor housing", "optical emitter", "photodetector", "ambient subtraction circuit", "vital signs processor"],
        "working_steps": "1. Attach clip sensor without conductive gel. 2. Subtract ambient light baseline below 8 mW. 3. Compute pulse and vital signs.",
    },
    {
        "scenario_id": "R03F-S03-TR",
        "invention_pair_id": "R03INV-03",
        "domain_id": "DOMAIN_03",
        "language": "tr",
        "title": "Ortam Işığı Bastırmalı Klipsli Optik Yaşamsal Bulgu İzleyicisi",
        "technical_problem": "Taşınabilir klipsli yaşamsal bulgu sensörleri iletken jel olmadan dış mekanda yürürken nabız doğruluğunu kaybetmektedir.",
        "proposed_solution": "Yaylı klips gövdesi çift dalga boylu optik algılayıcıları 8 mW altında çalışan ortam ışığı çıkarma devresiyle birleştirir.",
        "components": ["klips sensör gövdesi", "optik verici", "fotodedektör", "ortam ışığı çıkarma devresi", "yaşamsal bulgu işlemcisi"],
        "working_steps": "1. İletken jel olmadan klips sensör takılır. 2. 8 mW altında ortam ışığı tabanı çıkarılır. 3. Nabız ve yaşamsal bulgular hesaplanır.",
    },
    # DOMAIN_04 — Industrial Machine Vision & Defect Detection
    {
        "scenario_id": "R03F-S04-EN",
        "invention_pair_id": "R03INV-04",
        "domain_id": "DOMAIN_04",
        "language": "en",
        "title": "High-Speed Optical Sorting Apparatus with Depth-Value Defect Mapping",
        "technical_problem": "Automated conveyor sorting lines fail to separate warped transparent parts when using intensity-only cameras without manual recalibration.",
        "proposed_solution": "A structured-pattern camera acquires synchronized depth value maps above 120 Hz and drives pneumatic sorting diverters to eject defective items.",
        "components": ["depth value camera", "structured light projector", "sorting controller", "pneumatic diverter", "conveyor guide"],
        "working_steps": "1. Capture depth map above 120 Hz without manual recalibration. 2. Segment warped contour deviations. 3. Trigger pneumatic diverter.",
    },
    {
        "scenario_id": "R03F-S04-TR",
        "invention_pair_id": "R03INV-04",
        "domain_id": "DOMAIN_04",
        "language": "tr",
        "title": "Derinlik Haritalı Yüksek Hızlı Optik Ayırma ve Kusur Tespit Düzeneği",
        "technical_problem": "Otomatik konveyör ayırma hatları manuel yeniden kalibrasyon olmadan yalnız parlaklık kamerası kullandığında eğrilmiş şeffaf parçaları ayıramamaktadır.",
        "proposed_solution": "Yapısal desen kamerası 120 Hz üzerinde senkronize derinlik haritaları çıkararak kusurlu ürünleri pnömatik ayırıcı ile dışarı iter.",
        "components": ["derinlik kamerası", "yapısal ışık projektörü", "ayırma kontrolörü", "pnömatik yönlendirici", "konveyör kılavuzu"],
        "working_steps": "1. Manuel yeniden kalibrasyon olmadan 120 Hz üzerinde derinlik haritası alınır. 2. Eğrilmiş kontur sapmaları ayrılır. 3. Pnömatik yönlendirici tetiklenir.",
    },
    # DOMAIN_05 — Software & Computer Systems
    {
        "scenario_id": "R03F-S05-EN",
        "invention_pair_id": "R03INV-05",
        "domain_id": "DOMAIN_05",
        "language": "en",
        "title": "Fault-Tolerant Distributed Index with I/O-Driven Rate Adaptation",
        "technical_problem": "Distributed object storage nodes suffer tail-latency spikes during replica recovery without dynamic client backpressure.",
        "proposed_solution": "An application-aware load balancer tracks disk I/O queues to throttle replication bursts above 80% utilization while maintaining consistent distributed index snapshots.",
        "components": ["distributed index node", "load balancer", "I/O queue monitor", "rate adapter", "snapshot store"],
        "working_steps": "1. Monitor storage queue depth without storing plaintext tokens. 2. Throttle replication bursts when utilization exceeds 80%. 3. Commit consistent index snapshot.",
    },
    {
        "scenario_id": "R03F-S05-TR",
        "invention_pair_id": "R03INV-05",
        "domain_id": "DOMAIN_05",
        "language": "tr",
        "title": "G/Ç Hız Uyarlamalı Hata Toleranslı Dağıtık Dizinleme Mimarisi",
        "technical_problem": "Dağıtık nesne depolama düğümleri dinamik geri basınç olmadan kopya kurtarma sırasında yüksek gecikme sıçramaları yaşamaktadır.",
        "proposed_solution": "Uygulama farkındalıklı yük dengeleyici disk G/Ç kuyruklarını izleyerek %80 kullanım üzerinde çoğaltma patlamalarını sınırlar ve tutarlı dizin anlık görüntüsü tutar.",
        "components": ["dağıtık dizin düğümü", "yük dengeleyici", "G/Ç kuyruk izleyicisi", "hız uyarlayıcı", "anlık görüntü deposu"],
        "working_steps": "1. Düz metin anahtar saklamadan depolama kuyruk derinliği izlenir. 2. Kullanım %80 üzerine çıktığında çoğaltma hızı düşürülür. 3. Tutarlı dizin görüntüsü kaydedilir.",
    },
    # DOMAIN_06 — Electronics, IoT & Robotics
    {
        "scenario_id": "R03F-S06-EN",
        "invention_pair_id": "R03INV-06",
        "domain_id": "DOMAIN_06",
        "language": "en",
        "title": "Compliant Capacitive Touch Sensor Array for Robotic Servo Wrist",
        "technical_problem": "Rigid industrial robot joints cannot perceive lateral shear forces safely around delicate assemblies without bulky external load cells.",
        "proposed_solution": "A compliant elastomer touch sensor couples directly to a servo controller that caps actuation torque within 20 ms upon contact detection.",
        "components": ["compliant touch sensor", "elastomer sensing pad", "servo controller", "torque limiter", "robotic wrist hub"],
        "working_steps": "1. Sense lateral shear on elastomer pad without external load cells. 2. Transmit force vector to servo controller. 3. Cap torque within 20 ms when contact threshold triggers.",
    },
    {
        "scenario_id": "R03F-S06-TR",
        "invention_pair_id": "R03INV-06",
        "domain_id": "DOMAIN_06",
        "language": "tr",
        "title": "Robotik Servo Bilek İçin Esnek Kapasitif Dokunma Sensör Dizisi",
        "technical_problem": "Sert endüstriyel robot eklemleri harici yük hücresi olmadan hassas montaj çevresindeki yanal kesme kuvvetlerini güvenle algılayamamaktadır.",
        "proposed_solution": "Esnek elastomer dokunma sensörü, temas algılandığında 20 ms içinde hareket torkunu sınırlayan servo kontrolöre doğrudan bağlanır.",
        "components": ["esnek dokunma sensörü", "elastomer algılama pedi", "servo kontrolör", "tork sınırlayıcı", "robotik bilek göbeği"],
        "working_steps": "1. Harici yük hücresi olmadan elastomer pedde yanal kuvvet algılanır. 2. Kuvvet vektörü servo kontrolöre iletilir. 3. Eşik algılandığında 20 ms içinde tork sınırlanır.",
    },
    # DOMAIN_07 — Scientific Research Technologies
    {
        "scenario_id": "R03F-S07-EN",
        "invention_pair_id": "R03INV-07",
        "domain_id": "DOMAIN_07",
        "language": "en",
        "title": "Optical Sensor Element Cartridge for Continuous Liquid Analyte Assay",
        "technical_problem": "Laboratory chemical assays suffer carryover contamination when transferring samples manually between reaction wells without sealed cartridges.",
        "proposed_solution": "A sealed optical sensor element cartridge directs narrow-band illumination between 480 nm and 560 nm across disposable assay channels for continuous readout.",
        "components": ["optical sensor element", "sealed assay cartridge", "bandpass light source", "detector array", "microfluidic inlet"],
        "working_steps": "1. Route liquid sample inside sealed cartridge without manual transfer. 2. Illuminate assay channel between 480 nm and 560 nm. 3. Record continuous optical readout.",
    },
    {
        "scenario_id": "R03F-S07-TR",
        "invention_pair_id": "R03INV-07",
        "domain_id": "DOMAIN_07",
        "language": "tr",
        "title": "Sürekli Sıvı Analit Testi İçin Sızdırmaz Optik Sensör Elemanı Kartuşu",
        "technical_problem": "Laboratuvar kimyasal analizleri sızdırmaz kartuş olmadan manuel numune aktarımı sırasında taşınma kirlenmesine maruz kalmaktadır.",
        "proposed_solution": "Sızdırmaz optik sensör elemanı kartuşu sürekli okuma için tek kullanımlık analiz kanallarına 480 nm ile 560 nm arasında dar bant ışık yönlendirir.",
        "components": ["optik sensör elemanı", "sızdırmaz test kartuşu", "bant geçiren ışık kaynağı", "dedektör dizisi", "mikroakışkan giriş"],
        "working_steps": "1. Manuel aktarım olmadan sıvı numune sızdırmaz kartuşa yönlendirilir. 2. Kanal 480 nm ile 560 nm arasında aydınlatılır. 3. Sürekli optik okuma kaydedilir.",
    },
]


def compute_r03_frozen_scenarios_sha256() -> str:
    blob = json.dumps(FROZEN_EVAL_SCENARIOS_R03, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest().lower()
