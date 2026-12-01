# Multi-Domain Technical Query Design & Formulation Specification

**Task Code:** `PAT-0500-D01`  
**Author:** Mehmet Demir (KSÜ Bilgisayar Mühendisliği)  
**Verification Gate:** Independent Audit by ChatGPT  
**Date:** 2026-11-20  

---

## 1. Query Formulation Principles

To prepare the multi-domain retrieval system for rigorous IR benchmarking and future machine learning evaluation, 30 new technical queries were authored across the three new domains (10 per domain).

Each query adheres to the following scientific criteria:
1. **Multi-Term Specificity:** No single-word or generic queries. Each query specifies problem context and solution components.
2. **Explicit Technical Problem:** Clearly articulates the engineering failure mode, constraint, or physical degradation being addressed.
3. **Target Mechanism:** Concrete technical mechanism or circuit/algorithm architecture expected to resolve the problem.
4. **Graduated Difficulty Levels:** Balanced distribution of `EASY`, `MEDIUM`, and `HARD` queries per domain.
5. **Review Status:** All 30 queries are strictly marked as `DRAFT` in `data/staging/multidomain_v2/multidomain_queries.csv`. No unverified ground truth labels are asserted.

---

## 2. Query Catalogue (30 Draft Queries)

### DOMAIN_02: Battery Management Systems and Energy Storage (10 Queries)

| Query ID | Difficulty | Query Text | Technical Problem | Target Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **MDQ-001** | EASY | `battery management system cell balancing passive bypass resistor dissipation` | Cell voltage divergence in series strings | Passive dissipative shunt resistor comparator |
| **MDQ-002** | MEDIUM | `active cell balancing capacitive charge shuttling multi-cell battery pack` | Thermal energy waste in resistive balancing | Switched-capacitor active charge transfer |
| **MDQ-003** | HARD | `state of charge estimation extended kalman filter open circuit voltage hysteresis` | Integration drift & flat OCV plateaus | Dual Extended Kalman Filter with hysteresis model |
| **MDQ-004** | MEDIUM | `battery state of health internal resistance degradation monitoring electrochemical impedance` | Undetected capacity fade & resistance rise | Online AC electrochemical impedance spectroscopy |
| **MDQ-005** | HARD | `lithium-ion thermal runaway early warning off-gas detection venting sensor` | Rapid catastrophic thermal propagation | Aerosol/hydrocarbon gas sensor before temp spike |
| **MDQ-006** | MEDIUM | `multi-stage fast charging protocol constant current constant voltage temperature throttling` | Lithium plating and dendrite growth | Dynamic pulsed CC-CV with thermal throttling |
| **MDQ-007** | EASY | `high voltage battery pack isolation monitoring ground fault detection` | Chassis ground faults & shock risk | Symmetrical bridge voltage divider isolation monitor |
| **MDQ-008** | MEDIUM | `battery disconnect unit pyro fuse solid-state overcurrent protection` | Arcing in mechanical relays under faults | Pyrotechnic fast disconnect triggered sub-ms |
| **MDQ-009** | HARD | `distributed wireless battery management system rf communication mesh nodes` | Heavy failure-prone physical wire harnesses | Galvanically isolated RF mesh transceiver nodes |
| **MDQ-010** | MEDIUM | `low-temperature battery pre-heating alternating current internal heating` | Severe power loss and plating below 0°C | High-frequency AC excitation internal Joule heating |

---

### DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring (10 Queries)

| Query ID | Difficulty | Query Text | Technical Problem | Target Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **MDQ-011** | EASY | `wearable photoplethysmography sensor motion artifact cancellation dual wavelength` | Motion artifacts during user movement | Dual-wavelength optical emitter with NLMS filter |
| **MDQ-012** | MEDIUM | `cuffless continuous blood pressure monitoring pulse transit time ppg ecg` | Inconvenience of inflatable cuffs | Synchronized ECG + PPG pulse transit time mapping |
| **MDQ-013** | HARD | `wearable dry electrode ecg contact impedance compensation baseline wander` | High skin-electrode impedance without gel | Active op-amp buffer with driven-right-leg feedback |
| **MDQ-014** | MEDIUM | `microneedle continuous glucose monitoring interstitial fluid electrochemical sensor` | Painful fingersticks & interstitial delay | Minimally invasive polymeric microneedles + potentiostat |
| **MDQ-015** | HARD | `wearable multi-lead ecg arrhythmia detection lightweight convolutional neural network` | High energy drain of deep models on MCU | Quantized 1D temporal CNN for arrhythmia detection |
| **MDQ-016** | EASY | `smart ring biometric sensor body temperature optical pulse oximeter` | Form-factor & battery spatial limits | Micro-molded optical module with thermistor |
| **MDQ-017** | MEDIUM | `flexible epidermal electronic patch stretchable serpentine interconnects sweat sensor` | Delamination/cracking from skin stretching | Serpentine lithographic micro-traces in PDMS |
| **MDQ-018** | MEDIUM | `wearable sleep staging actigraphy heart rate variability photoplethysmography` | Bulky hospital polysomnography setups | Actigraphy + HRV spectral sleep phase classifier |
| **MDQ-019** | HARD | `transdermal optical lactate sensor continuous exercise monitoring spectrometer` | Invasive blood draws during athletic training | NIR reflectance spectrometer tracking lactate peak |
| **MDQ-020** | EASY | `wearable fall detection triaxial accelerometer gyroscope impact velocity` | False alarms from normal sitting down | Multi-stage kinematic thresholding state-machine |

---

### DOMAIN_04: Industrial Machine Vision and Automated Defect Detection (10 Queries)

| Query ID | Difficulty | Query Text | Technical Problem | Target Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **MDQ-021** | EASY | `automated optical inspection printed circuit board solder bridge defect detection` | Solder bridging on dense SMT assemblies | Telecentric multi-angle darkfield LED AOI system |
| **MDQ-022** | MEDIUM | `semiconductor wafer surface defect inspection dark-field laser scattering` | Sub-micron particles invisible in brightfield | Oblique grazing laser beam with PMT darkfield detector |
| **MDQ-023** | HARD | `high-speed web inspection roll-to-roll line scan camera fpga defect classification` | Dropped frames in continuous roll lines | TDI line-scan camera with onboard FPGA spatial filter |
| **MDQ-024** | MEDIUM | `photovoltaic electroluminescence crack detection silicon solar cell micro-crack` | Hairline micro-cracks in crystalline cells | Forward-bias current with cooled InGaAs NIR camera |
| **MDQ-025** | HARD | `3d optical surface profilometry structured light fringe projection phase shifting` | Specular reflection & depth loss on metal | Sinusoidal phase-shifting structured fringe projector |
| **MDQ-026** | EASY | `glass container bottle mouth finish crack inspection chromatic confocal sensor` | Optical reflections on curved glass | Chromatic confocal dispersion probe |
| **MDQ-027** | MEDIUM | `deep learning automated defect classification few-shot industrial anomaly segmentation` | Scarcity of defect samples in ramp-up | Unsupervised reconstruction autoencoder |
| **MDQ-028** | HARD | `metal additive manufacturing in-situ melt pool thermal monitoring pyrometer coaxial camera` | Porosity & keyhole defects in 3D printing | Coaxial high-speed CMOS + two-color pyrometer |
| **MDQ-029** | MEDIUM | `industrial robotic vision bin picking random part pose estimation 3d point cloud` | Reflective parts randomly heaped in bins | Structured active stereo 3D point cloud with ICP |
| **MDQ-030** | EASY | `food packaging seal integrity inspection hyperspectral imaging contaminant detection` | Trapped particles in opaque pouch seals | SWIR hyperspectral line-scanner using absorption bands |

---

## 3. Storage and Provenance

These 30 queries are stored in `data/staging/multidomain_v2/multidomain_queries.csv`. They are strictly isolated from the 20 baseline queries in `data/annotations/queries.csv`.
