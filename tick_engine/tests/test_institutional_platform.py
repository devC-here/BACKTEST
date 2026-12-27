"""
================================================================================
  INSTITUTIONAL STRATEGY VERIFICATION PLATFORM: INTEGRATION TEST SUITE
================================================================================
Implements Requirement 9 of the Institutional Verification Standard:
1. test_continuous_split_integrity: Zero random weeks, middle-100 Holdout (101..200), outer-200 Discovery (1..100 + 201..300).
2. test_data_quality_gate_rejections: Inverted quotes, non-positive prices, short span.
3. test_order_timing_contract: No pre-bar fills, fill_ts strictly after bar close.
4. test_causal_warmup_exclusion: Zero trade entries during warmup period.
5. test_broker_cost_deductions: Precise commission and entry slippage debit.
6. test_gap_through_stop_loss: Exit at actual market gap price when slippage active.
7. test_deterministic_fixture: Bit-for-bit reproducible trade log on fixed fixture.
================================================================================
"""

import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import json

from tick_engine.core.engine import (
    TICK_DTYPE,
    TRADE_DTYPE,
    run_matching_loop,
    run_matching_loop_signals,
    EXIT_REASON_SL,
    EXIT_REASON_TP,
    EXIT_REASON_SIGNAL,
    SIGNAL_HOLD,
    SIGNAL_LONG,
    SIGNAL_SHORT,
    SIGNAL_FORCE_EXIT,
    DEFAULT_COMMISSION_PIPS,
    DEFAULT_ENTRY_SLIPPAGE_PIPS
)
from tick_engine.quality.validator import validate_tick_stream
from tick_engine.core.dataloader import load_manifest, get_discovery_weeks, get_holdout_test_weeks
from tick_engine.core.config import SPLITS_FILE

class TestInstitutionalPlatform(unittest.TestCase):

    def setUp(self):
        self.pip_size = 0.0001

    def test_continuous_split_integrity(self):
        """Validates centered middle-100 Holdout (101..200) and outer-200 Discovery (1..100 + 201..300) across 14 active assets."""
        self.assertTrue(SPLITS_FILE.exists(), "Splits file must exist")
        with open(SPLITS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        assets = data["assets"]
        self.assertEqual(len(assets), 14, "Must cover all 14 active non-USDJPY assets")
        self.assertNotIn("USDJPY", assets, "USDJPY must remain permanently excluded")
        expected_disc = list(range(1, 101)) + list(range(201, 301))
        expected_hold = list(range(101, 201))

        for sym, d in assets.items():
            disc = d["discovery_70"]["weeks"]
            hold = d["holdout_test_30"]["weeks"]

            self.assertEqual(disc, expected_disc, f"{sym} discovery must be 1..100 + 201..300")
            self.assertEqual(hold, expected_hold, f"{sym} holdout must be unbroken middle 101..200")
            self.assertNotIn("embargo_purge", d, f"{sym} should keep all 300 weeks without embargo drops")

            self.assertEqual(len(set(disc).intersection(set(hold))), 0, f"{sym} discovery and holdout must have zero overlap")
            self.assertEqual(sorted(disc + hold), list(range(1, 301)), f"{sym} partition must cover all weeks 1..300")

    def test_data_quality_gate_rejections(self):
        """Validates that inverted quotes, non-positive prices, and short spans are rejected."""
        # 1. Inverted quote (ask < bid)
        bad_ticks = np.zeros(20000, dtype=TICK_DTYPE)
        bad_ticks['timestamp'] = np.arange(1000, 1000 + 20000 * 100, 100)
        bad_ticks['bid'] = 1.1000
        bad_ticks['ask'] = 1.1001
        bad_ticks['ask'][50] = 1.0990  # Inverted!

        rep = validate_tick_stream(bad_ticks, "EURUSD", 1, min_span_hours=0.1)
        self.assertFalse(rep.is_valid)
        self.assertGreater(rep.inverted_quote_count, 0)
        self.assertTrue(any("inverted quotes" in r for r in rep.rejection_reasons))

        # 2. Non-positive price
        bad_ticks2 = np.zeros(20000, dtype=TICK_DTYPE)
        bad_ticks2['timestamp'] = np.arange(1000, 1000 + 20000 * 100, 100)
        bad_ticks2['bid'] = 1.1000
        bad_ticks2['ask'] = 1.1001
        bad_ticks2['bid'][10] = -0.5  # Negative!

        rep2 = validate_tick_stream(bad_ticks2, "EURUSD", 1, min_span_hours=0.1)
        self.assertFalse(rep2.is_valid)
        self.assertGreater(rep2.non_positive_price_count, 0)

        # 3. Truncated span (< 80 hours)
        short_ticks = np.zeros(20000, dtype=TICK_DTYPE)
        # 23 hours span = 23 * 3600 * 1000 ms
        short_ticks['timestamp'] = np.linspace(0, 23 * 3600 * 1000, 20000).astype(np.int64)
        short_ticks['bid'] = 1.1000
        short_ticks['ask'] = 1.1001
        rep3 = validate_tick_stream(short_ticks, "EURUSD", 1, min_span_hours=80.0)
        self.assertFalse(rep3.is_valid)
        self.assertTrue(any("Truncated session span" in r for r in rep3.rejection_reasons))

    def test_broker_cost_deductions(self):
        """Validates exact deduction of commission and adverse entry slippage."""
        ticks = np.zeros(3, dtype=TICK_DTYPE)
        ticks['timestamp'] = [1000, 2000, 3000]
        # Spread is 1.0 pip (Bid: 1.1000, Ask: 1.1001)
        ticks['bid'] = [1.1000, 1.1005, 1.1005]
        ticks['ask'] = [1.1001, 1.1006, 1.1006]

        signals = np.array([SIGNAL_LONG, SIGNAL_HOLD, SIGNAL_FORCE_EXIT], dtype=np.int8)

        # Apply 0.40p commission and 0.20p slippage
        comm = 0.40
        slip = 0.20

        trades = run_matching_loop(
            ticks=ticks,
            signals=signals,
            pip_size=self.pip_size,
            sl_pips=50.0,
            tp_pips=50.0,
            close_at_end=False,
            commission_pips=comm,
            entry_slippage_pips=slip
        )

        self.assertEqual(len(trades), 1)
        tr = trades[0]

        # Raw Ask = 1.1001. With 0.20p slippage (+0.00002), entry price = 1.10012
        self.assertAlmostEqual(tr['entry_price'], 1.10012, places=6)
        # Exit at Bid = 1.1005
        self.assertAlmostEqual(tr['exit_price'], 1.10050, places=6)

        # Raw pips = (1.10050 - 1.10012) / 0.0001 = 3.80 pips
        # Net pips = 3.80 - 0.40 commission = 3.40 pips
        self.assertAlmostEqual(tr['pips'], 3.40, places=4)

    def test_gap_through_stop_loss(self):
        """Validates that price gapping past SL executes at actual gap price (adverse fill)."""
        ticks = np.zeros(3, dtype=TICK_DTYPE)
        ticks['timestamp'] = [1000, 2000, 3000]
        # Long entry at 1.1000. SL 10 pips -> nominal SL = 1.0990
        ticks['bid'] = [1.0999, 1.0975, 1.0975]  # Gaps down 15 pips past SL!
        ticks['ask'] = [1.1000, 1.0976, 1.0976]

        signals = np.array([SIGNAL_LONG, SIGNAL_HOLD, SIGNAL_HOLD], dtype=np.int8)

        trades = run_matching_loop(
            ticks=ticks,
            signals=signals,
            pip_size=self.pip_size,
            sl_pips=10.0,
            tp_pips=20.0,
            close_at_end=False,
            use_slippage=True,
            commission_pips=0.0,
            entry_slippage_pips=0.0
        )

        self.assertEqual(len(trades), 1)
        tr = trades[0]
        self.assertEqual(tr['exit_reason'], EXIT_REASON_SL)
        # MUST exit at actual gap bid price (1.0975), NOT the nominal SL (1.0990)
        self.assertAlmostEqual(tr['exit_price'], 1.0975, places=6)
        # Loss must be -25.0 pips (1.0975 - 1.1000), not -10.0 pips
        self.assertAlmostEqual(tr['pips'], -25.0, places=4)

    def test_deterministic_tick_fixture(self):
        """Validates that a fixed synthetic tick fixture produces bit-for-bit identical trade results."""
        np.random.seed(12345)
        n = 50
        ts = np.arange(1000, 1000 + n * 1000, 1000, dtype=np.int64)
        mids = 1.1000 + np.cumsum(np.random.choice([-0.0002, 0.0002], size=n))
        ticks = np.zeros(n, dtype=TICK_DTYPE)
        ticks['timestamp'] = ts
        ticks['bid'] = mids - 0.00005
        ticks['ask'] = mids + 0.00005

        signals = np.zeros(n, dtype=np.int8)
        signals[5] = SIGNAL_LONG
        signals[25] = SIGNAL_SHORT

        trades1 = run_matching_loop(ticks, signals, pip_size=0.0001, sl_pips=15.0, tp_pips=30.0, commission_pips=0.4, entry_slippage_pips=0.2)
        trades2 = run_matching_loop(ticks, signals, pip_size=0.0001, sl_pips=15.0, tp_pips=30.0, commission_pips=0.4, entry_slippage_pips=0.2)

        self.assertEqual(len(trades1), len(trades2))
        np.testing.assert_array_equal(trades1, trades2)

    def test_order_timing_contract_subsequent_tick(self):
        """Validates that orders NEVER fill on the same tick when enforce_subsequent_tick is active."""
        ticks = np.zeros(4, dtype=TICK_DTYPE)
        ticks['timestamp'] = [1000, 2000, 3000, 4000]
        ticks['bid'] = [1.1000, 1.1005, 1.1008, 1.1010]
        ticks['ask'] = [1.1001, 1.1006, 1.1009, 1.1011]

        signals = np.array([SIGNAL_LONG, SIGNAL_HOLD, SIGNAL_FORCE_EXIT, SIGNAL_HOLD], dtype=np.int8)

        # Enforce order timing contract: tick 0 signal MUST fill on tick 1, never tick 0
        trades = run_matching_loop(
            ticks=ticks,
            signals=signals,
            pip_size=self.pip_size,
            sl_pips=50.0,
            tp_pips=50.0,
            close_at_end=False,
            commission_pips=0.0,
            entry_slippage_pips=0.0,
            enforce_subsequent_tick=True
        )

        self.assertEqual(len(trades), 1)
        tr = trades[0]
        # Signal was generated at tick 0 (ts=1000)
        self.assertEqual(tr['signal_time'], 1000)
        # Entry MUST be at tick 1 (ts=2000), strictly subsequent to signal
        self.assertEqual(tr['entry_time'], 2000)
        self.assertGreater(tr['entry_time'], tr['signal_time'])
        # Entry price must be Ask at tick 1 (1.1006)
        self.assertAlmostEqual(tr['entry_price'], 1.1006, places=6)

    def test_causal_warmup_exclusion(self):
        """Validates that signals generated during the causal warmup window are prohibited from entering."""
        ticks = np.zeros(6, dtype=TICK_DTYPE)
        ticks['timestamp'] = [1000, 2000, 3000, 4000, 5000, 6000]
        ticks['bid'] = [1.1000, 1.1002, 1.1005, 1.1007, 1.1010, 1.1012]
        ticks['ask'] = [1.1001, 1.1003, 1.1006, 1.1008, 1.1011, 1.1013]

        # Signal at tick 1 (warmup), and signal at tick 4 (test window)
        signals = np.array([SIGNAL_HOLD, SIGNAL_LONG, SIGNAL_FORCE_EXIT, SIGNAL_HOLD, SIGNAL_LONG, SIGNAL_HOLD], dtype=np.int8)

        # Set min_entry_timestamp = 4000 (ticks 0..2 are warmup)
        trades = run_matching_loop(
            ticks=ticks,
            signals=signals,
            pip_size=self.pip_size,
            sl_pips=50.0,
            tp_pips=50.0,
            close_at_end=True,
            commission_pips=0.0,
            entry_slippage_pips=0.0,
            min_entry_timestamp=4000
        )

        # The warmup trade at tick 1 must be strictly excluded!
        self.assertEqual(len(trades), 1)
        tr = trades[0]
        self.assertGreaterEqual(tr['entry_time'], 4000)
        self.assertEqual(tr['entry_time'], 5000)

    def test_session_clock_dst_handling(self):
        """Validates that SessionClock converts UTC timestamps correctly across DST boundaries."""
        from tick_engine.core.session_time import SessionClock
        # 1. Summer EDT (July 1): UTC 12:00 = 08:00 AM EDT (UTC - 4)
        ts_summer = pd.to_datetime(['2024-07-01 12:00:00']).tz_localize('UTC')
        hours_ny_summer = SessionClock.get_market_hours(ts_summer, "America/New_York")
        self.assertEqual(hours_ny_summer[0], 8)

        # 2. Winter EST (January 15): UTC 13:00 = 08:00 AM EST (UTC - 5)
        ts_winter = pd.to_datetime(['2024-01-15 13:00:00']).tz_localize('UTC')
        hours_ny_winter = SessionClock.get_market_hours(ts_winter, "America/New_York")
        self.assertEqual(hours_ny_winter[0], 8)

        # Both dates correctly map to 08:00 AM New York opening bell!
        self.assertTrue(SessionClock.is_new_york_window(ts_summer, 8, 13)[0])
        self.assertTrue(SessionClock.is_new_york_window(ts_winter, 8, 13)[0])

    def test_broker_cost_stress_battery(self):
        """Validates that the 5 broker stress profiles evaluate correctly."""
        from tick_engine.stress.stress_suite import evaluate_stress_battery, STRESS_PROFILES
        ticks = np.zeros(10, dtype=TICK_DTYPE)
        ticks['timestamp'] = np.arange(1000, 1000 + 10 * 1000, 1000)
        ticks['bid'] = 1.1000 + np.sin(np.linspace(0, 3.14, 10)) * 0.0020
        ticks['ask'] = ticks['bid'] + 0.0001
        signals = np.zeros(10, dtype=np.int8)
        signals[2] = SIGNAL_LONG
        signals[7] = SIGNAL_FORCE_EXIT

        res = evaluate_stress_battery(ticks, signals, symbol="EURUSD", pip_size=0.0001, sl_pips=20.0, tp_pips=40.0)
        self.assertEqual(len(res["profiles"]), len(STRESS_PROFILES))
        self.assertIn("BASELINE", res["profiles"])
        self.assertIn("SEVERE_COMPOSITE", res["profiles"])
        # Composite severe must have less or equal pips than baseline
        self.assertLessEqual(res["profiles"]["SEVERE_COMPOSITE"]["net_pips"], res["profiles"]["BASELINE"]["net_pips"])

    def test_canonical_run_manifest_generation(self):
        """Validates that run manifest computes SHA256 hashes, CI 95%, bootstrap DD, and outlier sensitivity."""
        from tick_engine.reporting.run_manifest import generate_canonical_manifest
        dummy_trades = np.zeros(20, dtype=TRADE_DTYPE)
        dummy_trades['pips'] = [5.0, -3.0, 4.0, -2.0, 6.0, -1.0, 3.0, -2.5, 4.5, -1.5,
                                7.0, -2.0, 5.0, -3.0, 4.0, -2.0, 6.0, -1.0, 20.0, -2.0]
        dummy_trades['entry_time'] = np.arange(1000, 1000 + 20 * 86400 * 1000, 86400 * 1000)
        dummy_trades['exit_time'] = dummy_trades['entry_time'] + 3600 * 1000
        dummy_trades['signal_time'] = dummy_trades['entry_time'] - 100

        manifest = generate_canonical_manifest(
            strategy_name="Mock_Institutional_Strategy",
            strategy_file=Path(__file__),
            symbol="EURUSD",
            split_version="canonical_continuous_v1.0",
            start_week=211,
            end_week=300,
            pip_size=0.0001,
            commission_pips=0.40,
            entry_slippage_pips=0.20,
            spread_policy="Floating Raw Dukascopy",
            warmup_ticks=100000,
            trades=dummy_trades,
            candidates_screened=1
        )

        self.assertIn("strategy", manifest)
        self.assertIn("code_sha256", manifest["strategy"])
        self.assertIn("engine", manifest)
        self.assertIn("engine_code_sha256", manifest["engine"])
        self.assertIn("statistical_metrics", manifest)
        self.assertGreater(manifest["statistical_metrics"]["t_statistic"], 0)
        self.assertIn("expectancy_ci_95", manifest["statistical_metrics"])
        self.assertIn("pips_ex_top5", manifest["statistical_metrics"]["outlier_sensitivity"])

    def test_truncation_causality_gate(self):
        """Validates that Gate 0 catches unshifted resample('4h') lookahead and passes causal_bars."""
        from scripts.verify_strategy_candidate import verify_truncation_causality
        from tick_engine.core.causal_bars import build_causal_time_bars, resample_causal_bars, align_htf_to_ltf
        from tick_engine.core.dataloader import get_week_dataset

        # Use real holdout EURUSD week so H4 resampling behavior matches live data
        class LeakyHTFStrategy:
            sl_pips = 15.0
            tp_pips = 30.0

            def generate_signals(self, ticks):
                n = len(ticks)
                sigs = np.zeros(n, dtype=np.int8)
                sl = np.full(n, self.sl_pips, dtype=np.float64)
                tp = np.full(n, self.tp_pips, dtype=np.float64)
                if n < 500:
                    return sigs, sl, tp
                ts = pd.to_datetime(ticks["timestamp"], unit="ms")
                mid = 0.5 * (ticks["bid"] + ticks["ask"])
                df = pd.DataFrame({"mid": mid}, index=ts)
                m15 = df["mid"].resample("15min").ohlc().dropna()
                h4 = df["mid"].resample("4h").ohlc().dropna()  # Default label='left' LOOKAHEAD!
                h4["bias"] = np.where(h4["close"] > h4["open"], 1, -1)
                bias_m15 = h4["bias"].reindex(m15.index, method="ffill").fillna(0).values
                time_ms = m15.index.astype("datetime64[ms]").view("int64")
                dur_ms = 15 * 60 * 1000
                tick_ts = ticks["timestamp"]
                for i in range(10, len(m15)):
                    if m15.index[i].hour in (8, 9, 10) and bias_m15[i] != 0:
                        idx = int(np.searchsorted(tick_ts, time_ms[i] + dur_ms))
                        if idx < n and sigs[idx] == 0:
                            sigs[idx] = int(bias_m15[i])
                return sigs, sl, tp

        class StrictlyCausalHTFStrategy:
            sl_pips = 15.0
            tp_pips = 30.0

            def generate_signals(self, ticks):
                n = len(ticks)
                sigs = np.zeros(n, dtype=np.int8)
                sl = np.full(n, self.sl_pips, dtype=np.float64)
                tp = np.full(n, self.tp_pips, dtype=np.float64)
                if n < 500:
                    return sigs, sl, tp
                m15 = build_causal_time_bars(ticks, timeframe_min=15, pip_size=0.0001)
                h4 = resample_causal_bars(m15, timeframe_min=240, pip_size=0.0001)
                h4["bias"] = np.where(h4["close"] > h4["close"].ewm(span=10, adjust=False).mean(), 1, -1)
                merged = align_htf_to_ltf(m15, h4[["bias"]])
                bias_m15 = merged["bias"].fillna(0).values.astype(int)
                close_ms = m15["close_time_ms"].values
                tick_ts = ticks["timestamp"]
                for i in range(25, len(m15)):
                    if bias_m15[i] != 0:
                        idx = int(np.searchsorted(tick_ts, close_ms[i]))
                        if idx < n and sigs[idx] == 0:
                            sigs[idx] = int(bias_m15[i])
                return sigs, sl, tp

        res_leaky = verify_truncation_causality(LeakyHTFStrategy, "EURUSD", 0.0001, max_signals=6)
        self.assertFalse(res_leaky["pass"], "Unshifted H4 label='left' strategy MUST fail Gate 0!")
        self.assertGreater(res_leaky["violations"], 0)

        res_causal = verify_truncation_causality(StrictlyCausalHTFStrategy, "EURUSD", 0.0001, max_signals=6)
        self.assertTrue(res_causal["pass"], f"Causal strategy MUST pass Gate 0: {res_causal}")
        self.assertEqual(res_causal["violations"], 0)

    def test_resample_causal_bars_matches_raw_ticks(self):
        """Ensures resample_causal_bars(M15, 240) matches direct build_causal_time_bars(ticks, 240)."""
        from tick_engine.core.causal_bars import build_causal_time_bars, resample_causal_bars
        from tick_engine.core.dataloader import get_week_dataset

        ticks, _ = get_week_dataset(250, raw_dir="data/EURUSD", warmup_prev_weeks=0)
        m15 = build_causal_time_bars(ticks, timeframe_min=15, pip_size=0.0001)
        h4_direct = build_causal_time_bars(ticks, timeframe_min=240, pip_size=0.0001)
        h4_resampled = resample_causal_bars(m15, timeframe_min=240, pip_size=0.0001)

        self.assertEqual(len(h4_resampled), len(h4_direct))
        self.assertTrue(h4_resampled.index.equals(h4_direct.index))
        for col in ("open", "high", "low", "close"):
            np.testing.assert_allclose(h4_resampled[col].to_numpy(), h4_direct[col].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(h4_resampled["vol"].to_numpy(), h4_direct["vol"].to_numpy())

    def test_multipair_factor_causality(self):
        """Verifies Option B currency factors and multi-pair alignment are invariant to future truncation."""
        from tick_engine.core.multipair import compute_currency_factors_m15, ACTIVE_14_SYMBOLS

        idx = pd.date_range("2025-01-20 00:00:00+00:00", periods=700, freq="15min", unit="ms")
        rng = np.random.default_rng(42)
        panel_full = pd.DataFrame(
            {s: 1.1 + np.cumsum(rng.normal(0.0, 0.0005, len(idx))) for s in ACTIVE_14_SYMBOLS},
            index=idx,
        )
        fac_full = compute_currency_factors_m15(panel_full, lookback_bars=16, z_window=240)
        cut = 580
        fac_trunc = compute_currency_factors_m15(panel_full.iloc[: cut + 1], lookback_bars=16, z_window=240)
        for col in ("USD", "EUR", "GBP", "AUD", "JPY", "CAD", "NZD", "CHF", "z_EURUSD"):
            np.testing.assert_allclose(
                fac_full[col].iloc[300 : cut + 1].to_numpy(),
                fac_trunc[col].iloc[300 : cut + 1].to_numpy(),
                atol=1e-12,
                rtol=0.0,
            )

    def test_walkforward_refit_causality(self):
        """Walk-forward trailing refit selection and strategy prefix truncation must ignore future weeks."""
        import importlib.util

        root_dir = Path(__file__).resolve().parents[2]
        wf_path = root_dir / "edge_discovery" / "walkforward_engine.py"
        spec_wf = importlib.util.spec_from_file_location("wf_mod", wf_path)
        wf_mod = importlib.util.module_from_spec(spec_wf)
        assert spec_wf and spec_wf.loader
        spec_wf.loader.exec_module(wf_mod)

        # Synthetic pre-simulated arms covering weeks 1..250: mutate future weeks >= 211 severely
        rng = np.random.default_rng(7)
        wks = np.repeat(np.arange(1, 251, dtype=np.int16), 1)
        arm1_bp = np.where(wks <= 210, rng.normal(8.0, 12.0, len(wks)), 5.0)
        arm2_bp = np.where(wks <= 210, rng.normal(-4.0, 12.0, len(wks)), 250.0)
        arm1_dir = np.where(np.arange(len(wks)) % 2 == 0, 1, -1).astype(np.int8)
        arm2_dir = arm1_dir.copy()

        def select_arm_at(w_start: int, arms):
            tr_lo, tr_hi = max(1, w_start - 104), w_start - 1
            rec_lo = max(tr_lo, w_start - 52)
            best_name, best_sc = "CASH", -1e9
            for name, bwk, bp, bdir in arms:
                p_tr = bp[(bwk >= tr_lo) & (bwk <= tr_hi)]
                p_rec = bp[(bwk >= rec_lo) & (bwk <= tr_hi)]
                d_tr = bdir[(bwk >= tr_lo) & (bwk <= tr_hi)]
                if len(p_tr) < 20 or len(p_rec) < 8:
                    continue
                pf_tr, pf_rec, t_tr = wf_mod._pf(p_tr), wf_mod._pf(p_rec), wf_mod._t_stat(p_tr)
                if pf_tr < 1.25 or pf_rec < 1.12 or t_tr < 1.25:
                    continue
                lp, sp_d = p_tr[d_tr == 1], p_tr[d_tr == -1]
                if len(lp) < 6 or len(sp_d) < 6 or wf_mod._pf(lp) < 0.90 or wf_mod._pf(sp_d) < 0.90:
                    continue
                sc = min(pf_tr, pf_rec) * min(t_tr, 2.5) * np.sqrt(len(p_tr))
                if sc > best_sc:
                    best_sc, best_name = sc, name
            return best_name

        base_arms = [("ARM1", wks, arm1_bp, arm1_dir), ("ARM2", wks, arm2_bp, arm2_dir)]
        flipped_arms = [
            ("ARM1", wks, np.where(wks >= 211, -999.0, arm1_bp), arm1_dir),
            ("ARM2", wks, np.where(wks >= 211, 9999.0, arm2_bp), arm2_dir),
        ]
        self.assertEqual(select_arm_at(211, base_arms), select_arm_at(211, flipped_arms))

        # Verify V5UsdchfWfH4Bb generates identical signals under future prefix truncation
        strat_path = root_dir / "v5.0_production" / "strategy_05_usdchf_wf_h4_bb.py"
        spec_st = importlib.util.spec_from_file_location("wf_strat", strat_path)
        st_mod = importlib.util.module_from_spec(spec_st)
        assert spec_st and spec_st.loader
        spec_st.loader.exec_module(st_mod)

        strat = st_mod.Strategy()
        ts_start = int(pd.Timestamp("2024-09-25T00:00:00Z").timestamp() * 1000)
        n_ticks = 6000
        ticks_full = np.zeros(n_ticks, dtype=TICK_DTYPE)
        ticks_full["timestamp"] = ts_start + np.arange(n_ticks, dtype=np.int64) * 300_000
        mid = 0.88 + 0.015 * np.sin(np.linspace(0, 18.0 * np.pi, n_ticks))
        ticks_full["bid"] = mid - 0.00005
        ticks_full["ask"] = mid + 0.00005
        cut_tick = 4200
        ticks_trunc = ticks_full[: cut_tick + 1].copy()
        sig_full, sl_full, tp_full = strat.generate_signals(ticks_full)
        sig_tr, sl_tr, tp_tr = strat.generate_signals(ticks_trunc)
        np.testing.assert_array_equal(sig_full[: cut_tick + 1], sig_tr)
        np.testing.assert_allclose(sl_full[: cut_tick + 1], sl_tr, atol=1e-12)
        np.testing.assert_allclose(tp_full[: cut_tick + 1], tp_tr, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
