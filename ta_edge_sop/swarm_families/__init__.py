"""Modular strictly causal 10-year FX strategy families built by /swarm specialists."""
from __future__ import annotations

from typing import Dict

from ta_edge_sop.swarm_families.fam_adaptive_ma_10yr import (
    FAM_ADAPTIVE_MA_NAMES,
    build_fam_adaptive_ma_grid,
    compute_fam_adaptive_ma_signals,
    precompute_fam_adaptive_ma_indicators,
)
from ta_edge_sop.swarm_families.fam_anchored_vwap_10yr import (
    FAM_ANCHORED_VWAP_NAMES,
    build_fam_anchored_vwap_grid,
    compute_fam_anchored_vwap_signals,
    precompute_fam_anchored_vwap_indicators,
)
from ta_edge_sop.swarm_families.fam_antipod_10yr import (
    FAM_ANTIPOD_NAMES,
    build_fam_antipod_grid,
    compute_fam_antipod_signals,
    precompute_fam_antipod_indicators,
)
from ta_edge_sop.swarm_families.fam_asymmetric_ta_10yr import (
    FAM_ASYMMETRIC_TA_NAMES,
    build_fam_asymmetric_ta_grid,
    compute_fam_asymmetric_ta_signals,
    precompute_fam_asymmetric_ta_indicators,
)
from ta_edge_sop.swarm_families.fam_calendar_macro_10yr import (
    FAM_CALENDAR_MACRO_NAMES,
    build_fam_calendar_macro_grid,
    compute_fam_calendar_macro_signals,
    precompute_fam_calendar_macro_indicators,
)
from ta_edge_sop.swarm_families.fam_crosses_10yr import (
    FAM_CROSSES_NAMES,
    build_fam_crosses_grid,
    compute_fam_crosses_signals,
    precompute_fam_crosses_indicators,
)
from ta_edge_sop.swarm_families.fam_ehlers_dsp_10yr import (
    FAM_EHLERS_DSP_NAMES,
    build_fam_ehlers_dsp_grid,
    compute_fam_ehlers_dsp_signals,
    precompute_fam_ehlers_dsp_indicators,
)
from ta_edge_sop.swarm_families.fam_eurfranc_10yr import (
    FAM_EURFRANC_NAMES,
    build_fam_eurfranc_grid,
    compute_fam_eurfranc_signals,
    precompute_fam_eurfranc_indicators,
)
from ta_edge_sop.swarm_families.fam_eurochf_10yr import (
    FAM_EUROCHF_NAMES,
    build_fam_eurochf_grid,
    compute_fam_eurochf_signals,
    precompute_fam_eurochf_indicators,
)
from ta_edge_sop.swarm_families.fam_kalman_ou_10yr import (
    FAM_KALMAN_OU_NAMES,
    build_fam_kalman_ou_grid,
    compute_fam_kalman_ou_signals,
    precompute_fam_kalman_ou_indicators,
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
from ta_edge_sop.swarm_families.fam_nontime_bars_10yr import (
    FAM_NONTIME_BARS_NAMES,
    build_fam_nontime_bars_grid,
    compute_fam_nontime_bars_signals,
    precompute_fam_nontime_bars_indicators,
)
from ta_edge_sop.swarm_families.fam_oceania_10yr import (
    FAM_OCEANIA_NAMES,
    build_fam_oceania_grid,
    compute_fam_oceania_signals,
    precompute_fam_oceania_indicators,
)
from ta_edge_sop.swarm_families.fam_pending_entries_10yr import (
    FAM_PENDING_ENTRIES_NAMES,
    build_fam_pending_entries_grid,
    compute_fam_pending_entries_signals,
    precompute_fam_pending_entries_indicators,
)
from ta_edge_sop.swarm_families.fam_runner_exits_10yr import (
    FAM_RUNNER_EXITS_NAMES,
    build_fam_runner_exits_grid,
    compute_fam_runner_exits_signals,
    precompute_fam_runner_exits_indicators,
)
from ta_edge_sop.swarm_families.fam_structural_10yr import (
    FAM_STRUCTURAL_NAMES,
    build_fam_structural_grid,
    compute_fam_structural_signals,
    precompute_fam_structural_indicators,
)
from ta_edge_sop.swarm_families.fam_thinmajors_10yr import (
    FAM_THINMAJORS_NAMES,
    build_fam_thinmajors_grid,
    compute_fam_thinmajors_signals,
    precompute_fam_thinmajors_indicators,
)
from ta_edge_sop.swarm_families.fam_vol_asymmetry_10yr import (
    FAM_VOL_ASYMMETRY_NAMES,
    build_fam_vol_asymmetry_grid,
    compute_fam_vol_asymmetry_signals,
    precompute_fam_vol_asymmetry_indicators,
)
from ta_edge_sop.swarm_families.fam_vortex_aroon_10yr import (
    FAM_VORTEX_AROON_NAMES,
    build_fam_vortex_aroon_grid,
    compute_fam_vortex_aroon_signals,
    precompute_fam_vortex_aroon_indicators,
)

SWARM_FAMILY_NAMES: Dict[str, str] = {
    **FAM_MAJORS_NAMES,
    **FAM_CROSSES_NAMES,
    **FAM_STRUCTURAL_NAMES,
    **FAM_ANTIPOD_NAMES,
    **FAM_EUROCHF_NAMES,
    **FAM_MACROH4_NAMES,
    **FAM_OCEANIA_NAMES,
    **FAM_EURFRANC_NAMES,
    **FAM_THINMAJORS_NAMES,
    **FAM_KALMAN_OU_NAMES,
    **FAM_CALENDAR_MACRO_NAMES,
    **FAM_VOL_ASYMMETRY_NAMES,
    **FAM_ADAPTIVE_MA_NAMES,
    **FAM_VORTEX_AROON_NAMES,
    **FAM_EHLERS_DSP_NAMES,
    **FAM_ANCHORED_VWAP_NAMES,
    **FAM_NONTIME_BARS_NAMES,
    **FAM_ASYMMETRIC_TA_NAMES,
    **FAM_PENDING_ENTRIES_NAMES,
    **FAM_RUNNER_EXITS_NAMES,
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
    "FAM_OCEANIA_NAMES",
    "build_fam_oceania_grid",
    "compute_fam_oceania_signals",
    "precompute_fam_oceania_indicators",
    "FAM_EURFRANC_NAMES",
    "build_fam_eurfranc_grid",
    "compute_fam_eurfranc_signals",
    "precompute_fam_eurfranc_indicators",
    "FAM_THINMAJORS_NAMES",
    "build_fam_thinmajors_grid",
    "compute_fam_thinmajors_signals",
    "precompute_fam_thinmajors_indicators",
    "FAM_KALMAN_OU_NAMES",
    "build_fam_kalman_ou_grid",
    "compute_fam_kalman_ou_signals",
    "precompute_fam_kalman_ou_indicators",
    "FAM_CALENDAR_MACRO_NAMES",
    "build_fam_calendar_macro_grid",
    "compute_fam_calendar_macro_signals",
    "precompute_fam_calendar_macro_indicators",
    "FAM_VOL_ASYMMETRY_NAMES",
    "build_fam_vol_asymmetry_grid",
    "compute_fam_vol_asymmetry_signals",
    "precompute_fam_vol_asymmetry_indicators",
    "FAM_ADAPTIVE_MA_NAMES",
    "build_fam_adaptive_ma_grid",
    "compute_fam_adaptive_ma_signals",
    "precompute_fam_adaptive_ma_indicators",
    "FAM_VORTEX_AROON_NAMES",
    "build_fam_vortex_aroon_grid",
    "compute_fam_vortex_aroon_signals",
    "precompute_fam_vortex_aroon_indicators",
    "FAM_EHLERS_DSP_NAMES",
    "build_fam_ehlers_dsp_grid",
    "compute_fam_ehlers_dsp_signals",
    "precompute_fam_ehlers_dsp_indicators",
    "FAM_ANCHORED_VWAP_NAMES",
    "build_fam_anchored_vwap_grid",
    "compute_fam_anchored_vwap_signals",
    "precompute_fam_anchored_vwap_indicators",
    "FAM_NONTIME_BARS_NAMES",
    "build_fam_nontime_bars_grid",
    "compute_fam_nontime_bars_signals",
    "precompute_fam_nontime_bars_indicators",
    "FAM_ASYMMETRIC_TA_NAMES",
    "build_fam_asymmetric_ta_grid",
    "compute_fam_asymmetric_ta_signals",
    "precompute_fam_asymmetric_ta_indicators",
    "FAM_PENDING_ENTRIES_NAMES",
    "build_fam_pending_entries_grid",
    "compute_fam_pending_entries_signals",
    "precompute_fam_pending_entries_indicators",
    "FAM_RUNNER_EXITS_NAMES",
    "build_fam_runner_exits_grid",
    "compute_fam_runner_exits_signals",
    "precompute_fam_runner_exits_indicators",
    "SWARM_FAMILY_NAMES",
]
