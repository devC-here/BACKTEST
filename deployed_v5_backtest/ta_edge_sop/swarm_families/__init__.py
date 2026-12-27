"""Modular strictly causal 10-year FX strategy families built by /swarm specialists."""
from __future__ import annotations

from typing import Dict

from ta_edge_sop.swarm_families.fam_antipod_10yr import (
    FAM_ANTIPOD_NAMES,
    build_fam_antipod_grid,
    compute_fam_antipod_signals,
    precompute_fam_antipod_indicators,
)
from ta_edge_sop.swarm_families.fam_crosses_10yr import (
    FAM_CROSSES_NAMES,
    build_fam_crosses_grid,
    compute_fam_crosses_signals,
    precompute_fam_crosses_indicators,
)
from ta_edge_sop.swarm_families.fam_eurochf_10yr import (
    FAM_EUROCHF_NAMES,
    build_fam_eurochf_grid,
    compute_fam_eurochf_signals,
    precompute_fam_eurochf_indicators,
)
from ta_edge_sop.swarm_families.fam_macroh4_10yr import (
    FAM_MACROH4_NAMES,
    build_fam_macroh4_grid,
    compute_fam_macroh4_signals,
    precompute_fam_macroh4_indicators,
)
from ta_edge_sop.swarm_families.fam_majors_10yr import (
    FAM_MAJORS_NAMES,
    build_fam_majors_grid,
    compute_fam_majors_signals,
    precompute_fam_majors_indicators,
)
from ta_edge_sop.swarm_families.fam_structural_10yr import (
    FAM_STRUCTURAL_NAMES,
    build_fam_structural_grid,
    compute_fam_structural_signals,
    precompute_fam_structural_indicators,
)

SWARM_FAMILY_NAMES: Dict[str, str] = {
    **FAM_MAJORS_NAMES,
    **FAM_CROSSES_NAMES,
    **FAM_STRUCTURAL_NAMES,
    **FAM_ANTIPOD_NAMES,
    **FAM_EUROCHF_NAMES,
    **FAM_MACROH4_NAMES,
}

__all__ = [
    "FAM_MAJORS_NAMES",
    "build_fam_majors_grid",
    "compute_fam_majors_signals",
    "precompute_fam_majors_indicators",
    "FAM_CROSSES_NAMES",
    "build_fam_crosses_grid",
    "compute_fam_crosses_signals",
    "precompute_fam_crosses_indicators",
    "FAM_STRUCTURAL_NAMES",
    "build_fam_structural_grid",
    "compute_fam_structural_signals",
    "precompute_fam_structural_indicators",
    "FAM_ANTIPOD_NAMES",
    "build_fam_antipod_grid",
    "compute_fam_antipod_signals",
    "precompute_fam_antipod_indicators",
    "FAM_EUROCHF_NAMES",
    "build_fam_eurochf_grid",
    "compute_fam_eurochf_signals",
    "precompute_fam_eurochf_indicators",
    "FAM_MACROH4_NAMES",
    "build_fam_macroh4_grid",
    "compute_fam_macroh4_signals",
    "precompute_fam_macroh4_indicators",
    "SWARM_FAMILY_NAMES",
]
