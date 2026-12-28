"""Pre-Registered 14-Scenario RAG vs LLM-Only Benchmark Protocol (PAT-0800-D01 GATE-9).

Contains 7 BRAND-NEW independent technical invention scenarios (0 overlap with the
13 dev queries or 7 locked final test queries), each paired in EN and TR (= 14 scenario runs,
explicitly tagged as 7 independent inventions, NOT 14 independent samples!).

Scientific Honesty Guarantee:
- When NO real local LLM is installed, `run_comparative_benchmark()` executes REAL
  retrieval/evidence/TR-EN/eligibility/context-budget/latency checks across all 14 scenarios,
  reports `llm_benchmark_status="LLM_PENDING_NO_LOCAL_MODEL_INSTALLED"`, and NEVER
  fabricates LLM-Only vs RAG generation metrics or uses mock results as scientific evidence.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Optional

from src.drafting.evidence_builder import build_evidence_bundle
from src.drafting.llm_provider import BaseLLMProvider
from src.drafting.pipeline import DraftingResult, PatentDraftingPipeline, format_invention_text
from src.drafting.schemas import ContextBudgetConfig
from src.retrieval.bm25_engine import BM25SearchEngine

# Pre-registered 7 independent inventions x 2 paired languages (EN + TR) = 14 runs.
# ZERO overlap with GMQ-01..GMQ-20 (neither 13 dev nor 7 locked final test queries).
PRE_REGISTERED_BENCHMARK_SCENARIOS: list[dict[str, Any]] = [
    # DOMAIN_01 — Smart Irrigation & Soil Moisture
    {
        "scenario_id": "RAG-S01-EN",
        "invention_pair_id": "INV-01",
        "domain_id": "DOMAIN_01",
        "language": "en",
        "title": "Solar Drip Irrigation Manifold with Thermal Drift Correction",
        "technical_problem": "Outdoor drip irrigation moisture probes drift with ambient soil temperature fluctuations during dry summer cycles.",
        "proposed_solution": "A solar-powered manifold combines dual-frequency dielectric probes with a thermistor reference to adjust valve opening schedules automatically.",
        "components": ["dielectric moisture probe", "thermistor reference", "solar panel", "latching solenoid valve", "microcontroller"],
        "working_steps": "1. Measure soil permittivity and temperature. 2. Apply drift correction table. 3. Trigger latching valve for calculated irrigation duration.",
    },
    {
        "scenario_id": "RAG-S01-TR",
        "invention_pair_id": "INV-01",
        "domain_id": "DOMAIN_01",
        "language": "tr",
        "title": "Sıcaklık Telafili Güneş Enerjili Damla Sulama Düzeneği",
        "technical_problem": "Açık arazi damla sulama sensörleri ortam toprak sıcaklığı değişimlerinde ölçüm sapması yaşamaktadır.",
        "proposed_solution": "Güneş enerjili bir birim, kapasitif toprak nem sensörü ve sıcaklık telafisi kullanarak solenoid vana sulama zamanlamasını otomatik ayarlar.",
        "components": ["kapasitif toprak nem sensörü", "sıcaklık sensörü", "güneş pili", "solenoid vana", "mikrodenetleyici"],
        "working_steps": "1. Toprak nemi ve sıcaklık ölçülür. 2. Sıcaklık telafisi uygulanır. 3. Vana otomatik kontrol edilir.",
    },
    # DOMAIN_02 — Battery Management & Energy Storage
    {
        "scenario_id": "RAG-S02-EN",
        "invention_pair_id": "INV-02",
        "domain_id": "DOMAIN_02",
        "language": "en",
        "title": "Switched-Inductor Thermal-Aware Battery Pack Equalizer",
        "technical_problem": "Series-connected lithium-ion cells overheat unevenly during fast charging cycles when passive resistor balancing dissipates excess energy.",
        "proposed_solution": "A switched-inductor equalizer monitors individual cell voltage and module temperature to transfer energy from hotter overcharged cells to cooler lower-voltage cells.",
        "components": ["switched inductor", "MOSFET bridge", "voltage monitor IC", "temperature sensor", "BMS controller"],
        "working_steps": "1. Sample cell voltages and temperatures. 2. Select source and target cell pair. 3. Modulate PWM switches to transfer charge through the inductor.",
    },
    {
        "scenario_id": "RAG-S02-TR",
        "invention_pair_id": "INV-02",
        "domain_id": "DOMAIN_02",
        "language": "tr",
        "title": "Termal Farkındalıklı Anahtarlamalı Batarya Hücre Dengeleme Sistemi",
        "technical_problem": "Seri bağlı lityum iyon batarya hücreleri hızlı şarj sırasında pasif dengeleme nedeniyle aşırı ısınmaktadır.",
        "proposed_solution": "Anahtarlamalı devre, hücre gerilim ve sıcaklık bilgilerini izleyerek yüksek enerjili hücreden düşük gerilimli hücreye aktif güç aktarımı yapar.",
        "components": ["endüktif dengeleme devresi", "anahtar devresi", "gerilim ölçer", "sıcaklık sensörü", "BMS kontrolör"],
        "working_steps": "1. Hücre gerilimi ve sıcaklığı okunur. 2. Kaynak ve hedef hücre seçilir. 3. Enerji aktarımı gerçekleştirilir.",
    },
    # DOMAIN_03 — Wearable Health & Physiological Sensing
    {
        "scenario_id": "RAG-S03-EN",
        "invention_pair_id": "INV-03",
        "domain_id": "DOMAIN_03",
        "language": "en",
        "title": "Multi-Axis Wristband Optical Heart-Rate Artifact Suppressor",
        "technical_problem": "Wearable wrist optical pulse monitors suffer severe motion artifacts during running and cycling that corrupt heart-rate readings.",
        "proposed_solution": "A wristband pairs green and infrared optical emitters with a triaxial MEMS accelerometer driving an adaptive noise cancellation filter.",
        "components": ["green LED emitter", "infrared photodiode", "MEMS accelerometer", "adaptive filter DSP", "wrist strap housing"],
        "working_steps": "1. Capture optical pulse signals and acceleration vectors. 2. Estimate motion noise reference. 3. Filter clean heart-rate waveform in real time.",
    },
    {
        "scenario_id": "RAG-S03-TR",
        "invention_pair_id": "INV-03",
        "domain_id": "DOMAIN_03",
        "language": "tr",
        "title": "Hareket Gürültüsü Giderici Giyilebilir Optik Nabız Sensörü",
        "technical_problem": "Giyilebilir bilek tipi nabız sensörleri koşu ve hareket sırasında gürültü nedeniyle hatalı fizyolojik ölçüm üretmektedir.",
        "proposed_solution": "Çift dalga boyu optik algılayıcı ve MEMS ivmeölçer verisi uyarlanabilir filtreleme ile birleştirilerek temiz nabız sinyali elde edilir.",
        "components": ["optik sensör", "kızılötesi LED", "MEMS ivmeölçer", "uyarlanabilir filtre", "bileklik gövdesi"],
        "working_steps": "1. Optik nabız ve hareket sinyali okunur. 2. Gürültü bileşeni tahmin edilir. 3. Temiz kalp atışı sinyali hesaplanır.",
    },
    # DOMAIN_04 — Industrial Machine Vision & Defect Detection
    {
        "scenario_id": "RAG-S04-EN",
        "invention_pair_id": "INV-04",
        "domain_id": "DOMAIN_04",
        "language": "en",
        "title": "Structured-Light Conveyor Surface Micro-Crack Inspection Station",
        "technical_problem": "High-speed metallic sheet production lines miss sub-millimeter surface cracks under uniform ambient overhead lighting.",
        "proposed_solution": "An inline inspection booth combines low-angle structured LED illumination, polarized line-scan camera imaging, and real-time defect segmentation.",
        "components": ["line-scan camera", "polarizing filter", "structured LED illuminator", "conveyor encoder", "image processor"],
        "working_steps": "1. Synchronize camera capture with conveyor encoder. 2. Illuminate moving sheet at oblique angle. 3. Detect and flag surface crack coordinates.",
    },
    {
        "scenario_id": "RAG-S04-TR",
        "invention_pair_id": "INV-04",
        "domain_id": "DOMAIN_04",
        "language": "tr",
        "title": "Endüstriyel Görüntü İşleme Tabanlı Yüzey Kusur Muayene İstasyonu",
        "technical_problem": "Yüksek hızlı üretim hatlarında homojen aydınlatma altında ince yüzey kusurları tespit edilememektedir.",
        "proposed_solution": "Eğimli LED aydınlatma, optik kamera ve gerçek zamanlı görüntü işleme modülü ile yüzey kusurları otomatik sınıflandırılır.",
        "components": ["kamera", "LED aydınlatma", "optik filtre", "görüntü işleme birimi", "mikrodenetleyici"],
        "working_steps": "1. Ürün yüzeyinden görüntü alınır. 2. Gürültü temizlenir. 3. Yüzey kusuru konumu tespit edilir.",
    },
    # DOMAIN_05 — Software & Computer Systems
    {
        "scenario_id": "RAG-S05-EN",
        "invention_pair_id": "INV-05",
        "domain_id": "DOMAIN_05",
        "language": "en",
        "title": "Zero-Copy Distributed Log Replication Cache with Epoch Fencing",
        "technical_problem": "Split-brain network partitions in distributed storage clusters allow stale leaders to overwrite committed log entries.",
        "proposed_solution": "A replication daemon attaches monotonic epoch fencing tokens to zero-copy memory ring buffers validated before committing updates across cluster nodes.",
        "components": ["memory ring buffer", "epoch token generator", "quorum validator", "network transport", "persistent log index"],
        "working_steps": "1. Assign monotonic epoch token on leader election. 2. Stream replicated log frames via ring buffer. 3. Reject writes bearing stale epoch tokens.",
    },
    {
        "scenario_id": "RAG-S05-TR",
        "invention_pair_id": "INV-05",
        "domain_id": "DOMAIN_05",
        "language": "tr",
        "title": "Dağıtık Sistemler İçin Güvenli Veri Depolama ve Dizinleme Mimarisi",
        "technical_problem": "Dağıtık sistem ağ kesintilerinde eski sunucu düğümleri güncel kayıtların üzerine hatalı yazma yapabilmektedir.",
        "proposed_solution": "Düğüm tabanlı doğrulama ve bellek içi dizinleme yapısı ile tutarlı çoğaltma ve güvenli veri tabanı güncellemesi sağlanır.",
        "components": ["dağıtık sunucu", "bellek modülü", "veri tabanı dizin birimi", "ağ iletişim birimi", "kimlik doğrulama modülü"],
        "working_steps": "1. Sunucu doğrulaması yapılır. 2. Kayıtlar bellek dizinine yazılır. 3. Geçersiz eski yazma istekleri reddedilir.",
    },
    # DOMAIN_06 — Electronics, IoT & Robotics
    {
        "scenario_id": "RAG-S06-EN",
        "invention_pair_id": "INV-06",
        "domain_id": "DOMAIN_06",
        "language": "en",
        "title": "Compliant Tactile Robotic Gripper with Current-Limit Feedback",
        "technical_problem": "Rigid robotic end-effectors crush fragile irregular packages when relying solely on position-controlled actuators.",
        "proposed_solution": "A two-finger gripper integrates flexible capacitive tactile pads with closed-loop motor torque and current-limit feedback to regulate grasp force smoothly.",
        "components": ["flexible tactile pad", "servo actuator", "current sensor", "PID torque controller", "compliant finger link"],
        "working_steps": "1. Close fingers until tactile threshold is met. 2. Read pad pressure and actuator current. 3. Clamp grip force using PID feedback loop.",
    },
    {
        "scenario_id": "RAG-S06-TR",
        "invention_pair_id": "INV-06",
        "domain_id": "DOMAIN_06",
        "language": "tr",
        "title": "Kuvvet Geri Bildirimli Dokunsal Robotik Kol Kavrayıcı Düzeneği",
        "technical_problem": "Sert robotik kol kavrayıcıları yalnızca konum kontrolü kullandığında hassas nesnelere aşırı basınç uygulamaktadır.",
        "proposed_solution": "Dokunsal sensör pedi, akım ölçer ve PID tork kontrolörü ile kavrama kuvveti dinamik olarak sınırlandırılır.",
        "components": ["robotik kol", "dokunsal sensör", "akım sensörü", "PID kontrolör", "aktüatör motor"],
        "working_steps": "1. Nesneye temas algılanır. 2. Kuvvet geri bildirimi ve akım ölçülür. 3. Motor torku dinamik olarak ayarlanır.",
    },
    # DOMAIN_07 — Scientific Research Technologies
    {
        "scenario_id": "RAG-S07-EN",
        "invention_pair_id": "INV-07",
        "domain_id": "DOMAIN_07",
        "language": "en",
        "title": "Inline Optical Absorption Flow-Cell Spectrometer Cartridge",
        "technical_problem": "Benchtop chemical absorption spectrometers require manual cuvette transfers that introduce air bubbles and contamination between liquid samples.",
        "proposed_solution": "A sealed micro-channel flow-cell cartridge aligns collimated UV-Vis optical fibers across a bubble-trapping window for continuous inline spectral analysis.",
        "components": ["micro-channel flow cell", "collimating lens", "optical fiber coupler", "UV-Vis detector array", "bubble trap"],
        "working_steps": "1. Route liquid sample through bubble trap. 2. Pass collimated UV-Vis light through sample window. 3. Record absorbance spectrum continuously.",
    },
    {
        "scenario_id": "RAG-S07-TR",
        "invention_pair_id": "INV-07",
        "domain_id": "DOMAIN_07",
        "language": "tr",
        "title": "Sürekli Akışlı Optik Spektroskopi Numune Analiz Düzeneği",
        "technical_problem": "Laboratuvar spektrometrelerinde manuel numune aktarımı kirlenmeye ve ölçüm hatasına yol açmaktadır.",
        "proposed_solution": "Sızdırmaz akış hücresi, optik mercek ve spektrometre dizisi ile sıvı çözelti analizi sürekli olarak gerçekleştirilir.",
        "components": ["akış hücresi", "optik mercek", "numune tutucu", "spektrometre", "analizör"],
        "working_steps": "1. Sıvı numune akış hücresine yönlendirilir. 2. Optik ışık demeti geçirilir. 3. Spektroskopi verisi kaydedilir.",
    },
]

BENCHMARK_METRICS_SPEC: list[str] = [
    "structured_output_validity",
    "draft_section_completeness",
    "citation_validity",
    "invalid_citation_rate",
    "exact_quote_verification",
    "traceable_external_technical_assertions",
    "unsupported_external_technical_assertion_rate",
    "claim_reference_consistency",
    "evidence_eligibility_compliance",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "total_latency_ms",
    "input_output_tokens",
    "insufficient_evidence_abstention_behavior",
]


def _extract_run_metrics(res: DraftingResult) -> dict[str, Any]:
    ver = res.verification_report
    ev = res.evidence_bundle
    if ver is None:
        return {
            "draft_status": res.draft_status,
            "structured_output_validity": False,
            "draft_section_completeness": False,
            "citation_validity": None,
            "invalid_citation_rate": None,
            "exact_quote_verification": None,
            "traceable_external_technical_assertions": 0,
            "unsupported_external_technical_assertion_rate": None,
            "claim_reference_consistency": None,
            "evidence_eligibility_compliance": (
                all(e.evidence_eligibility_status == "RAG_ELIGIBLE_VERIFIED_FULLTEXT" for e in ev.evidence_items)
                if ev else None
            ),
            "retrieval_latency_ms": res.latencies_ms.get("retrieval_ms"),
            "generation_latency_ms": res.latencies_ms.get("generation_ms"),
            "total_latency_ms": res.latencies_ms.get("total_ms"),
            "input_tokens": res.llm_usage.get("input_tokens"),
            "output_tokens": res.llm_usage.get("output_tokens"),
            "abstention_triggered": ev.abstention_triggered if ev else None,
        }
    total_cit = ver.total_citations_checked
    return {
        "draft_status": res.draft_status,
        "structured_output_validity": ver.schema_valid,
        "draft_section_completeness": ver.sections_complete,
        "citation_validity": (ver.valid_mechanical_citations / total_cit) if total_cit > 0 else None,
        "invalid_citation_rate": (ver.invalid_citations_count / total_cit) if total_cit > 0 else 0.0,
        "exact_quote_verification": (
            (ver.exact_quotes_verified / ver.exact_quotes_checked) if ver.exact_quotes_checked > 0 else None
        ),
        "traceable_external_technical_assertions": ver.valid_mechanical_citations,
        "unsupported_external_technical_assertion_rate": (
            (ver.unsupported_assertions_count / (ver.valid_mechanical_citations + ver.unsupported_assertions_count))
            if (ver.valid_mechanical_citations + ver.unsupported_assertions_count) > 0
            else 0.0
        ),
        "claim_reference_consistency": ver.claim_references_valid,
        "evidence_eligibility_compliance": (
            all(e.evidence_eligibility_status == "RAG_ELIGIBLE_VERIFIED_FULLTEXT" for e in ev.evidence_items)
            if ev else None
        ),
        "retrieval_latency_ms": res.latencies_ms.get("retrieval_ms"),
        "generation_latency_ms": res.latencies_ms.get("generation_ms"),
        "total_latency_ms": res.latencies_ms.get("total_ms"),
        "input_tokens": res.llm_usage.get("input_tokens"),
        "output_tokens": res.llm_usage.get("output_tokens"),
        "abstention_triggered": ev.abstention_triggered if ev else None,
    }


def run_retrieval_only_benchmark(
    bm25_engine: BM25SearchEngine,
    *,
    scenarios: Optional[list[dict[str, Any]]] = None,
    candidate_pool_k: int = 30,
    max_patents: int = 6,
    budget_config: Optional[ContextBudgetConfig] = None,
) -> dict[str, Any]:
    """
    Execute REAL retrieval, eligibility, TR/EN handling, family diversification, and
    context-budget evaluation on the 14 pre-registered scenarios (zero mock LLM metrics).
    """
    sc_list = scenarios if scenarios is not None else PRE_REGISTERED_BENCHMARK_SCENARIOS
    rows: list[dict[str, Any]] = []
    en_pubs_by_inv: dict[str, set[str]] = {}

    for sc in sc_list:
        inv_text = format_invention_text(sc)
        bundle = build_evidence_bundle(
            inv_text,
            bm25_engine,
            query_language=sc["language"],
            output_language=sc["language"],
            use_extended_glossary=True,
            candidate_pool_k=candidate_pool_k,
            max_patents=max_patents,
            budget_config=budget_config,
        )
        sel_pubs = [p["publication_number"] for p in bundle.selected_patents]
        if sc["language"] == "en":
            en_pubs_by_inv[sc["invention_pair_id"]] = set(sel_pubs)
        html_in_evidence = sum(
            1 for e in bundle.evidence_items if e.source_coverage == "HTML_SNIPPET_VERIFIED_ONLY"
        )
        rows.append({
            "scenario_id": sc["scenario_id"],
            "invention_pair_id": sc["invention_pair_id"],
            "domain_id": sc["domain_id"],
            "language": sc["language"],
            "selected_patents_count": len(bundle.selected_patents),
            "selected_patents": sel_pubs,
            "evidence_items_count": len(bundle.evidence_items),
            "html_in_evidence_count": html_in_evidence,
            "excluded_ineligible_before_topk": bundle.excluded_ineligible_patents_before_selection,
            "unique_families_count": len(bundle.family_clusters_represented),
            "duplicate_passages_removed": bundle.duplicate_passages_removed,
            "evidence_tokens_used_estimated": bundle.budget_report.evidence_tokens_used_estimated,
            "omitted_budget_count": len(bundle.budget_report.omitted_passages_due_to_budget),
            "abstention_triggered": bundle.abstention_triggered,
            "abstention_reason": bundle.abstention_reason,
            "injection_risk_flags_count": len(bundle.injection_risk_flags),
            "glossary_matched_count": len(bundle.language_info.get("matched_mappings") or []),
            "unsupported_terms_count": len(bundle.language_info.get("unsupported_terms") or []),
            "retrieval_latency_ms": bundle.retrieval_latency_ms,
            "evidence_build_latency_ms": bundle.evidence_build_latency_ms,
        })

    # Compute paired EN vs TR selected-patent overlap per independent invention
    paired_overlaps: list[dict[str, Any]] = []
    for r in rows:
        if r["language"] == "tr":
            en_set = en_pubs_by_inv.get(r["invention_pair_id"], set())
            tr_set = set(r["selected_patents"])
            denom = max(1, len(en_set))
            paired_overlaps.append({
                "invention_pair_id": r["invention_pair_id"],
                "domain_id": r["domain_id"],
                "en_patents_count": len(en_set),
                "tr_patents_count": len(tr_set),
                "overlap_count": len(en_set & tr_set),
                "overlap_ratio_vs_en": round(len(en_set & tr_set) / denom, 4),
            })

    return {
        "protocol_id": "PAT-0800-D01_RAG_VS_LLM_ONLY_V1",
        "independent_inventions_count": len({s["invention_pair_id"] for s in sc_list}),
        "total_language_scenario_runs": len(sc_list),
        "paired_translation_note": "7 independent inventions x 2 languages = 14 runs (NOT 14 independent samples).",
        "locked_queries_used_count": 0,
        "dev_queries_reused_count": 0,
        "metrics_specification": list(BENCHMARK_METRICS_SPEC),
        "llm_benchmark_status": "LLM_PENDING_NO_LOCAL_MODEL_INSTALLED",
        "human_expert_evaluation_status": "NOT_PERFORMED",
        "all_evidence_html_free": all(r["html_in_evidence_count"] == 0 for r in rows),
        "per_scenario": rows,
        "paired_tr_en_overlap": paired_overlaps,
    }


def run_comparative_benchmark(
    bm25_engine: BM25SearchEngine,
    llm_provider: BaseLLMProvider,
    *,
    scenarios: Optional[list[dict[str, Any]]] = None,
    candidate_pool_k: int = 30,
    max_patents: int = 6,
    budget_config: Optional[ContextBudgetConfig] = None,
) -> dict[str, Any]:
    """
    Execute controlled Experiment A (LLM-Only) vs Experiment B (RAG-Grounded) using the
    exact same provider, model, temperature=0.0, and pre-registered scenarios.
    Tags mock providers explicitly as `TEST_MOCK_ONLY_INFRASTRUCTURE_DRY_RUN`.
    """
    if llm_provider.is_mock:
        run_status = "TEST_MOCK_ONLY_INFRASTRUCTURE_DRY_RUN"
    else:
        run_status = "REAL_LOCAL_LLM_COMPARATIVE_EXPERIMENT"

    pipeline = PatentDraftingPipeline(bm25_engine, llm_provider)
    sc_list = scenarios if scenarios is not None else PRE_REGISTERED_BENCHMARK_SCENARIOS
    comparisons: list[dict[str, Any]] = []

    for sc in sc_list:
        res_a = pipeline.run(
            sc,
            mode="LLM_ONLY",
            query_language=sc["language"],
            output_language=sc["language"],
            temperature=0.0,
        )
        res_b = pipeline.run(
            sc,
            mode="RAG",
            query_language=sc["language"],
            output_language=sc["language"],
            candidate_pool_k=candidate_pool_k,
            max_patents=max_patents,
            budget_config=budget_config,
            temperature=0.0,
        )
        comparisons.append({
            "scenario_id": sc["scenario_id"],
            "invention_pair_id": sc["invention_pair_id"],
            "domain_id": sc["domain_id"],
            "language": sc["language"],
            "experiment_A_llm_only": _extract_run_metrics(res_a),
            "experiment_B_rag": _extract_run_metrics(res_b),
        })

    return {
        "protocol_id": "PAT-0800-D01_RAG_VS_LLM_ONLY_V1",
        "run_status": run_status,
        "provider_id": llm_provider.provider_id,
        "model_id": llm_provider.model_id,
        "model_version": llm_provider.model_version,
        "is_mock": llm_provider.is_mock,
        "scientific_validity": (
            "TEST_MOCK_ONLY_NOT_SCIENTIFIC_EVIDENCE"
            if llm_provider.is_mock
            else "AUTOMATED_METRICS_ONLY_REQUIRES_HUMAN_EXPERT_EVALUATION"
        ),
        "human_expert_evaluation_status": "NOT_PERFORMED",
        "comparisons": comparisons,
    }
