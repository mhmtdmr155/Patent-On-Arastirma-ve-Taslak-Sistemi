"""
Family Provenance & Suspected Cluster Audit Module (PAT-0700-D01 / PAT-0700-D01-R01 Section 04).

Implements conservative evaluation_group_id assignment across heterogeneous patent corpora:
- Separates verified family status ('family_verification_status') from anti-leakage evaluation groups
  ('evaluation_group_id').
- Investigates shared application numbers, shared abstract prefixes, and shared exact normalized
  titles across ALL records — INCLUDING links between VERIFIED and UNKNOWN records!
- NEVER promotes an UNKNOWN record to VERIFIED simply because it matched a VERIFIED record.
- Explicitly logs conflicting VERIFIED/UNKNOWN or multi-family linkages in audit diagnostics.
"""

from collections import defaultdict
import re
from typing import Any

from src.ml.dataset import VERIFIED_FAMILIES


def _norm_text(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def _norm_app_digits(val: Any) -> str:
    return re.sub(r"[^0-9]", "", str(val or ""))


def resolve_cautious_family_metadata(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """
    Resolves conservative family_id, family_verification_status, evaluation_group_id,
    and conflict telemetry for every patent publication_number in the supplied corpus.
    """
    by_pub: dict[str, dict[str, Any]] = {}
    for rec in records:
        pub = str(rec.get("publication_number") or "").strip().upper()
        if pub:
            by_pub[pub] = rec

    all_pubs = sorted(by_pub.keys())
    base_info: dict[str, dict[str, str]] = {}

    # 1. Determine intrinsic family evidence per record WITHOUT exempting VERIFIED records from clustering
    for pub in all_pubs:
        rec = by_pub[pub]
        if pub in VERIFIED_FAMILIES:
            fam_id = VERIFIED_FAMILIES[pub]
            base_info[pub] = {
                "base_family_id": fam_id,
                "base_status": "VERIFIED",
                "base_reason": "verified_pilot_continuation_family",
            }
            continue

        src_fam = str(rec.get("source_family_id") or rec.get("family_id") or "").strip()
        fam_status = str(rec.get("family_verification_status") or "").strip().upper()
        if src_fam and fam_status == "VERIFIED" and "patents.google.com" in str(rec.get("source_url") or "").lower():
            fam_id = f"GOOGLE_FAM_{src_fam}"
            base_info[pub] = {
                "base_family_id": fam_id,
                "base_status": "VERIFIED",
                "base_reason": "google_patents_verified_family_id",
            }
            continue

        base_info[pub] = {
            "base_family_id": "UNKNOWN",
            "base_status": "UNKNOWN",
            "base_reason": "unverified_singleton_unknown",
        }

    # 2. Union-Find over ALL publications (VERIFIED + UNKNOWN jointly)
    parent = {pub: pub for pub in all_pubs}
    link_reasons: dict[str, set[str]] = {pub: set() for pub in all_pubs}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union_list(pubs_list: list[str], reason_tag: str) -> None:
        if len(pubs_list) <= 1:
            return
        root = _find(pubs_list[0])
        for p in pubs_list:
            link_reasons[p].add(reason_tag)
            rp = _find(p)
            if rp != root:
                parent[rp] = root

    verified_groups: dict[str, list[str]] = defaultdict(list)
    app_groups: dict[str, list[str]] = defaultdict(list)
    abs_groups: dict[str, list[str]] = defaultdict(list)
    title_groups: dict[str, list[str]] = defaultdict(list)

    for pub in all_pubs:
        rec = by_pub[pub]
        if base_info[pub]["base_status"] == "VERIFIED":
            verified_groups[base_info[pub]["base_family_id"]].append(pub)

        app_digits = _norm_app_digits(rec.get("application_number"))
        if len(app_digits) >= 6:
            app_groups[app_digits].append(pub)

        abs_prefix = _norm_text(rec.get("abstract"))[:180]
        if len(abs_prefix) >= 60:
            abs_groups[abs_prefix].append(pub)

        norm_title = _norm_text(rec.get("title"))
        if len(norm_title) >= 12:
            title_groups[norm_title].append(pub)

    for pubs_list in verified_groups.values():
        _union_list(pubs_list, "verified_family_membership")
    for pubs_list in app_groups.values():
        _union_list(pubs_list, "shared_application_number")
    for pubs_list in abs_groups.values():
        _union_list(pubs_list, "shared_abstract_prefix")
    for pubs_list in title_groups.values():
        _union_list(pubs_list, "shared_exact_title")

    comp_members: dict[str, list[str]] = defaultdict(list)
    for pub in all_pubs:
        comp_members[_find(pub)].append(pub)

    resolved: dict[str, dict[str, Any]] = {}
    suspected_idx = 0
    conflict_idx = 0

    for root in sorted(comp_members.keys()):
        members = sorted(comp_members[root])
        verified_fams_in_comp = sorted(
            {base_info[p]["base_family_id"] for p in members if base_info[p]["base_status"] == "VERIFIED"}
        )
        has_unknown = any(base_info[p]["base_status"] == "UNKNOWN" for p in members)

        if not verified_fams_in_comp:
            # Pure UNKNOWN / unverified cluster component
            if len(members) == 1:
                pub = members[0]
                resolved[pub] = {
                    "family_id": "UNKNOWN",
                    "family_verification_status": "UNKNOWN",
                    "evaluation_group_id": f"UNKNOWN_{pub}",
                    "cluster_reason": "unverified_singleton_unknown",
                    "has_family_conflict": False,
                    "conflict_detail": "",
                }
            else:
                suspected_idx += 1
                eg_id = f"SUSPECTED_CLUSTER_UNVERIFIED_{suspected_idx:02d}"
                for pub in members:
                    r_tags = sorted(t for t in link_reasons[pub] if t != "verified_family_membership")
                    resolved[pub] = {
                        "family_id": "UNKNOWN",
                        "family_verification_status": "SUSPECTED_CLUSTER_UNVERIFIED",
                        "evaluation_group_id": eg_id,
                        "cluster_reason": "+".join(r_tags) if r_tags else "suspected_near_duplicate",
                        "has_family_conflict": False,
                        "conflict_detail": "",
                    }
        elif len(verified_fams_in_comp) == 1 and not has_unknown:
            # Clean verified family (no unknown duplicates attached)
            vfam = verified_fams_in_comp[0]
            for pub in members:
                resolved[pub] = {
                    "family_id": vfam,
                    "family_verification_status": "VERIFIED",
                    "evaluation_group_id": vfam,
                    "cluster_reason": base_info[pub]["base_reason"],
                    "has_family_conflict": False,
                    "conflict_detail": "",
                }
        else:
            # Conflicting component: VERIFIED + UNKNOWN match OR multiple VERIFIED families matched on app/abstract/title
            if len(verified_fams_in_comp) == 1:
                eg_id = verified_fams_in_comp[0]
                conflict_msg = (
                    f"VERIFIED family {eg_id} linked by near-duplicate signals to UNKNOWN publication(s): "
                    f"{[p for p in members if base_info[p]['base_status'] == 'UNKNOWN']}"
                )
            else:
                conflict_idx += 1
                eg_id = f"CONFLICT_MERGED_GROUP_{conflict_idx:02d}"
                conflict_msg = (
                    f"Multiple VERIFIED families {verified_fams_in_comp} linked by app/abstract/title overlap "
                    f"across members {members}"
                )

            for pub in members:
                bstat = base_info[pub]["base_status"]
                bfam = base_info[pub]["base_family_id"]
                r_tags = sorted(link_reasons[pub])
                if bstat == "VERIFIED":
                    # Retain verified family metadata while unifying evaluation_group_id and flagging conflict
                    resolved[pub] = {
                        "family_id": bfam,
                        "family_verification_status": "VERIFIED",
                        "evaluation_group_id": eg_id,
                        "cluster_reason": "+".join(r_tags),
                        "has_family_conflict": True,
                        "conflict_detail": conflict_msg,
                    }
                else:
                    # NEVER promote UNKNOWN record to VERIFIED!
                    resolved[pub] = {
                        "family_id": "UNKNOWN",
                        "family_verification_status": "SUSPECTED_CLUSTER_UNVERIFIED",
                        "evaluation_group_id": eg_id,
                        "cluster_reason": "+".join(r_tags),
                        "has_family_conflict": True,
                        "conflict_detail": conflict_msg,
                    }

    return resolved


def summarize_family_audit(resolved_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Produces a structured diagnostic summary of verified, suspected, unknown, and conflicting groups."""
    verified_pubs: list[str] = []
    suspected_clusters: dict[str, dict[str, Any]] = {}
    unknown_pubs: list[str] = []
    eval_groups: dict[str, list[str]] = defaultdict(list)
    conflicting_groups: dict[str, dict[str, Any]] = {}

    for pub, meta in sorted(resolved_map.items()):
        stat = meta["family_verification_status"]
        eg = meta["evaluation_group_id"]
        eval_groups[eg].append(pub)
        if stat == "VERIFIED":
            verified_pubs.append(pub)
        elif stat == "SUSPECTED_CLUSTER_UNVERIFIED":
            entry = suspected_clusters.setdefault(
                eg,
                {"cluster_id": eg, "reason": meta["cluster_reason"], "publications": []},
            )
            entry["publications"].append(pub)
        else:
            unknown_pubs.append(pub)

        if meta.get("has_family_conflict"):
            c_entry = conflicting_groups.setdefault(
                eg,
                {
                    "evaluation_group_id": eg,
                    "detail": meta.get("conflict_detail", ""),
                    "publications": [],
                },
            )
            c_entry["publications"].append(pub)

    verified_multi = {
        eg: pubs for eg, pubs in eval_groups.items()
        if pubs and all(resolved_map[p]["family_verification_status"] == "VERIFIED" for p in pubs) and len(pubs) > 1
    }

    return {
        "total_publications": len(resolved_map),
        "verified_family_publications_count": len(verified_pubs),
        "verified_multi_patent_families_count": len(verified_multi),
        "verified_multi_patent_families": verified_multi,
        "suspected_unverified_clusters_count": len(suspected_clusters),
        "suspected_unverified_cluster_publications_count": sum(len(c["publications"]) for c in suspected_clusters.values()),
        "suspected_unverified_clusters": list(suspected_clusters.values()),
        "unknown_singleton_publications_count": len(unknown_pubs),
        "distinct_evaluation_groups_count": len(eval_groups),
        "conflicting_family_links_count": len(conflicting_groups),
        "conflicting_family_links": list(conflicting_groups.values()),
    }
