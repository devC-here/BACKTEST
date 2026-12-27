# TRD v5.0 Offline Backtest vs. Deployed v5.0.11 Fleet — Complete Technical Differences & Parameter Spec

This document provides the complete engineering diff between the **offline `v5.0` individual/unconstrained backtests** (recorded in `FLEET_MANIFEST.json` / `PORTFOLIO_10YR_REPORT.json` via `ta_edge_sop/intraday_families_10yr.py` and `ta_edge_sop/ta_core.py`) and the **live deployed `v5.0.11` production portfolio** running on Azure (`production_deploy/mt5_live_runner.py`, `v5_live_engine.py`, `trade_controller.py`, `correlation_guard.py`, `active_version.json` / `deployed_config.json`).

---

## 1. Chronological Deployment Changelog (`v5.0` → `v5.0.11`)

| Release | Key Changes Over Prior Build | Primary Modules / Config |
| --- | --- | --- |
| **Offline `v5.0` Baseline** | 30 independent strategy evaluations across 8 FX pairs (`USDJPY` excluded); next-bar-open fill; heterogeneous `atr_norm` / `fixed_0.20` sizing; zero inter-strategy concurrency limits, zero portfolio guards, zero correlation controls. | `ta_core.py`, `intraday_families_10yr.py`, `strategies/**`, `FLEET_MANIFEST.json` |
| **`v5.0.0`** | Live closed-bar `n - 1` immediate market entry; strict causal HTF partial-bar trimming (`<= t_now_close`); HTF close boundary gating (`_is_htf_bar_closed_now`); live dynamic exit state machine + persistent `loss_cd` tracking. | `v5_live_engine.py`, `mt5_live_runner.py` |
| **`v5.0.1`** | Cut sizing by `3x` (`V5_LOT_DIVISOR = 3.0`); capped concurrency at `20` slots via `TradeController` with `<50%` SL protection, `>=50%` SL room-making, and signal re-validation queue; restored Guards `1–8` (chop cutoffs, symbol cap, post-SL cooldown, daily/candle caps, component-level Clone Thesis Guard). | `v5_live_engine.py`, `trade_controller.py`, `mt5_live_runner.py` |
| **`v5.0.2`** | Replaced heterogeneous per-strategy sizing with **uniform EURUSD-referenced equal-1R lot calibration** (`0.25%` equity / `$25.00` target 1R per trade on `$10,000` baseline across all 30 models, neutralizing JPY/CHF/CAD quote-pip-value skew). | `v5_live_engine.py`, `deployed_config.json` |
| **`v5.0.3–v5.0.8`** | Motion Studio live monitoring UI iterations (`templates/bridge_dashboard.html`, `static/motion/*`) locked as permanent version-agnostic dashboard (`AGENTS.md` Rule 14). | Dashboard UI only (zero trading logic delta) |
| **`v5.0.9`** | Added causal `H1` `72`-bar Pearson log-return correlation engine (`M15` warmup fallback), **Guard 9** same-currency net (`±3`) & gross (`5`) caps with hedge exemption, and **Guard 10** (`CORR_ADVERSE_DRAWDOWN`, `CORR_TIMING_COOLDOWN`, `CORR_CLUSTER_CAP`). | `correlation_guard.py`, `mt5_live_runner.py` |
| **`v5.0.10`** | Upgraded binary blocks with **Smart Correlation Trade Placement**: two-phase same-bar out-of-sample conviction ranking (`enable_signal_ranking`), continuous `0.50x–1.00x` correlation & cap-edge lot tapering (`enable_lot_tapering`), and cluster-aware `>=50%` loss room-making (`enable_cluster_room_making`). | `correlation_guard.py`, `trade_controller.py`, `mt5_live_runner.py`, `v5_live_engine.py` |
| **`v5.0.11`** *(Active)* | Clean fresh-start baseline reset (`$10,000.00` equity basis, `1.00x` scaling) with all `v5.0.1`–`v5.0.10` guardrails, equal-1R calibration, and smart placement active from Trade #1. | `deployed_config.json` (`active_version.json`) |

---

## 2. Side-by-Side Architecture Comparison (Offline `v5.0` vs. Deployed `v5.0.11`)

| Dimension | Offline `v5.0` Individual Backtest | Deployed `v5.0.11` Live Fleet |
| --- | --- | --- |
| **Fleet Composition** | 30 strategies (`22` M15 composites `C01` + `8` single-family M120–M240) across 8 pairs (`EURJPY` 12, `EURUSD` 7, `GBPJPY` 4, `AUDJPY` 2, `USDCAD` 2, `AUDUSD` 1, `GBPUSD` 1, `USDCHF` 1); `USDJPY` excluded. | Identical 30-strategy certified roster and 8-pair scope (`USDJPY` permanently locked out). |
| **Signal & Entry Timing** | `build_dynamic_exit_signals_v3` and `_merge_composite_m15_kernel` suppress bar `n - 1` (`if i < n - 1`) and fill pending signals on bar `i + 1` open (`ao[i] + slip` / `bo[i] - slip`). | Evaluates just-closed bar `n - 1` directly (`_eval_single_entry`, `_eval_composite_entry`) and executes immediately at bar-close `Ask` (`ac`) for `BUY` / `Bid` (`bc`) for `SELL`. |
| **HTF Resampling & Causality** | Static full-segment resampling (`build_causal_time_bars` / `resample_causal_bars` + `align_htf_to_ltf` `direction='backward'`). | Per-bar `build_symbol_m15_bundle` trims every HTF frame (`bars_k[bars_k.index <= t_now_close]`) so forming HTF buckets can never leak; `_is_htf_bar_closed_now` gates single-family HTF triggers to `(t_prev_close_ms, t_now_close_ms]`. |
| **Position Sizing** | Heterogeneous `1x`: either per-strategy `atr_norm` (`$68–$95` risk) or `fixed 0.20` lots (`lot_divisor = 1.0`). | **Uniform Equal-1R `1/3x` sizing** (`V5_LOT_DIVISOR = 3.0`, `V5_BASE_EURUSD_RISK_1X_USD = 75.0` → `0.25%` equity / `$25.00` target 1R at `$10,000`, EURUSD-referenced normalization across quote currencies), multiplied by smart `lot_scale ∈ [0.50, 1.00]`. |
| **Concurrency Cap** | Unconstrained across strategies (up to `30` concurrent open positions; max `1` per strategy). | **Hard 20-slot portfolio cap** (`concurrency_cap = 20`) managed by `TradeController` (`default_timeout_hours=0.0`, `max_holding_hours=0.0`). |
| **Capacity-Full Handling** | Not applicable (each strategy runs standalone). | Winners (`> 0` pips) and `< 50%` SL drawdown losers are protected; `>= 50%` SL losers may be cut (`LOSS_50PCT_CUT_ROOM_MADE`), prioritized by cluster overload (`select_cluster_room_making_candidate`); otherwise incoming signal is queued (`QUEUED_UNDER_50PCT`) and re-validated on subsequent bars. |
| **Dispatch Order** | Independent per-strategy streams (order irrelevant). | **Two-phase bar evaluation**: collects signals across all 8 pairs on the M15 bar, ranks by out-of-sample `compute_signal_conviction_score`, and dispatches highest conviction first. |
| **Portfolio Overexposure Guards** | None (only per-strategy `loss_cd`, session/spread filters, and weekend flat). | **Guards 1–8** (Friday chop, London fade, 60m post-SL quarantine, max `3`/symbol, component-level Clone Thesis Guard, `1`/day/strategy, `1`-bar strategy & symbol cooldowns). |
| **Correlation & Currency Caps** | None. | **Guard 9** (`±3` net / `5` gross per currency with hedge exemption) + **Guard 10** (H1 `72`-bar log-return correlation drawdown, `30m` timing cooldown, `max 2` aligned cluster cap). |
| **Smart Lot Tapering** | None (`1.00x` static). | Continuous `lot_scale ∈ [0.50, 1.00]` scaling down linearly for aligned correlation `0.45 → 0.75` and at net currency cap edge (`0.75x`). |

---

## 3. Exact Mathematical & Algorithmic Specifications

### 3.1 Equal-1R Lot Calibration (`compute_v5_lot`, `v5.0.2+`)

Every strategy (including models originally tagged `fixed 0.20` or `$68–$95` `atr_norm`) is calibrated uniformly against the EURUSD 1R benchmark:

$$\text{scale} = \max\left(0.01,\; \frac{\text{account\_balance}}{10000.0}\right)$$

$$\text{target\_risk\_usd} = \left(\frac{\text{V5\_BASE\_EURUSD\_RISK\_1X\_USD}}{\text{lot\_divisor}}\right) \times \text{scale} = \left(\frac{75.0}{3.0}\right) \times \text{scale} = 25.0 \times \text{scale}$$

$$\text{eff\_sl} = \max(\text{sl\_pips},\; 5.0), \qquad \text{eurusd\_ref\_lot} = \frac{\text{target\_risk\_usd}}{\text{eff\_sl} \times 10.0}$$

$$\text{base\_lot\_1r} = \text{clip}\!\left(\text{round}\!\left(\text{eurusd\_ref\_lot} \times \frac{10.0}{\text{pip\_val\_usd}},\; 2\right),\; 0.01,\; 50.0\right)$$

When smart lot tapering is enabled (`v5.0.10+`), the effective order lot becomes:

$$\text{final\_lot} = \max\!\left(0.01,\; \text{round}(\text{base\_lot\_1r} \times \text{lot\_scale},\; 2)\right)$$

Canonical `pip_values_usd` per standard `1.00` lot (`deployed_config.json` & `tick_engine/core/config.py`):

| Symbol Group | Pairs | Pip Size | USD / Pip (1.00 Lot) |
| --- | --- | --- | --- |
| USD-Quoted Majors | `AUDUSD`, `EURUSD`, `GBPUSD` | `0.0001` | `10.00` |
| JPY Crosses | `AUDJPY`, `EURJPY`, `GBPJPY` | `0.01` | `6.34` |
| CAD Pair | `USDCAD` | `0.0001` | `7.12` |
| CHF Pair | `USDCHF` | `0.0001` | `12.25` |

*Note on Pip & R Reporting (`AGENTS.md` Rule 7):* While position sizing uses `base_risk_dollars` internally to maintain consistent `0.25%` 1R risk parity across mixed quote currencies and optional compounding, **all backtest scorecards, tables, CSV matrices, and Excel outputs report exclusively in Pips and R-Multiples** (zero `$` dollar figures). Each trade's realized risk-weighted R-multiple reflects both its pip trajectory relative to `sl_pips` and its smart taper scaling (`lot_scale`).

---

### 3.2 Causal Multi-TF Resampling & Bar `n - 1` Execution (`v5_live_engine.py`)

1. **Bid-to-Mid Reconstruction (`mt5_rates_to_causal_m15`)**:
   - Broker Bid OHLC bars indexed by bar-open UTC seconds are shifted to bar-**close** timestamps (`idx_open + 15m`, `datetime64[ms]`) and reconstructed to Mid OHLC via `mid = bid + 0.5 * spread_pips * pip_size`.
2. **Conservative Bid/Ask Band (`_compute_bid_ask_ohlc`)**:
   - From Mid OHLC (`o, h, l, c`) and `sp = max(spread_pips, 0.1)`, Bid/Ask arrays are derived with a `0.20x` spread wick pad on adverse highs/lows (`bl = l - 0.5*sp*ps - 0.20*sp*ps`, `ah = h + 0.5*sp*ps + 0.20*sp*ps`).
3. **Partial HTF Bucket Prevention (`build_symbol_m15_bundle` & `_get_tf_ctx`)**:
   - Resamples M15 into `H1` (`60m`), `H4` (`240m`), and strategy component timeframes (`60, 120, 180, 240`) with `closed="right", label="right"`.
   - Strictly filters `bars_k = bars_k[bars_k.index <= t_now_close]` so any incomplete HTF bar closing in the future is excluded.
   - Single-family HTF strategies (`M120`, `M180`, `M240`) return `WAIT_BOUNDARY` on intermediate M15 closes unless `t_prev_close_ms < ctx_k["cm"][-1] <= t_now_close_ms`.
   - Composite `C01` strategies iterate `components[0..K-1]` on every M15 close for entries (`tf_closed_now` per component: `int(ctx_k["cm"][-1]) == t_now_close_ms`) and run dynamic exit checks on every M15 bar.
4. **Stop-Loss & Take-Profit Clamping (`_compute_sl_tp_atr_last`)**:
   - `min_sl = 5.0` if `tf_min <= 10` else `7.0`.
   - `max_sl_p = 220.0` if `sizing_mode == "atr_norm"` else `max_sl_pips_for_symbol(symbol, risk_usd)` (recall some fixed-`0.20` composite components specify `risk_usd = 95.0`).
   - `sl_pips = clip(atr14_pips * sl_m, min_sl, max_sl_p)` and `tp_pips = clip(atr14_pips * tp_m, min_sl * 1.5, max_sl_p * 3.2)`.
5. **Dynamic Exit Engine (`_eval_single_open_trade`, `_eval_composite_open_trade`)**:
   - Evaluates idempotently per closed bar (`eval_bar_ms > last_exit_eval_bar`), checking in priority order:
     1. Weekend / Friday / Rollover Flat (`fri_close`, `week_end`, or `roll_flat == 1 and c_hr >= 20`).
     2. Indicator exit (`DYNAMIC_EXIT_INDICATOR` under `exit_mode == "ind_exit"`).
     3. Trailing ATR stop (`DYNAMIC_EXIT_TRAILING_ATR`: when `trail_m > 0`, `best_fav >= 1.00 * ent_atr` and `net_now <= best_fav - trail_m * ent_atr`).
     4. Profit / Breakeven Ratchet (`ratchet == 1`): if `best_fav >= 2.00 * ent_atr` and `net_now <= 0.55 * best_fav` → `DYNAMIC_EXIT_PROFIT_RATCHET`; else if `best_fav >= be_trig * ent_atr` and `net_now <= 0.12 * ent_atr` (`0.15 * ent_atr` & `be_trig=1.25` in composite kernel) → `DYNAMIC_EXIT_BE_RATCHET`.
     5. Progressive Lock (`DYNAMIC_EXIT_PROG_LOCK`, single-family `prog_lock == 1`): tiers at `0.85 / 0.10`, `1.50 / 0.45`, and `2.40 / 0.68` ATR.
     6. Adverse Cut (`DYNAMIC_EXIT_ADVERSE_CUT`, single-family `adv_cut > 0`): opposite candle & `net_now <= -adv_cut * ent_atr`.
     7. Stale Loser (`DYNAMIC_EXIT_STALE_LOSER`): `bars_held == stale`, `best_fav < 0.30 * ent_atr`, `net_now <= -0.15 * ent_atr`.
     8. Max Hold Expiration (`DYNAMIC_EXIT_MAX_HOLD`: `bars_held >= max_hold`).
   - *Note on `net_now`:* Dynamic exit evaluations subtract ECN commission (`comm_px = comm_p * ps`, from `get_friction_pips(symbol)`) from floating Bid/Ask close PnL, matching `ta_core.py`.
   - *Note on `loss_cd`:* Single-family strategies with `loss_cd > 0` track the last losing trade's bar timestamp (`strategy_last_loss_bar_ms`) and block re-entry until `loss_cd` HTF bars elapse (resetting across `week_end` boundaries).

---

### 3.3 Overexposure & Anti-Stacking Shield — Guards 1–8 (`mt5_live_runner.py`)

Pre-filters enforced before strategy/portfolio guards:
- **Permanent `USDJPY` Lockout**: Always excluded.
- **Strategy Uniqueness (`strategy_uniqueness = true`)**: Max `1` concurrent open position per strategy (`magic`).

| Guard ID | Code / Tag | Exact Rule in Deployed Production | Config Parameter(s) |
| --- | --- | --- | --- |
| **Guard 1** | `FRIDAY_CHOP_CUTOFF` | Blocks all new entries on Fridays at/after `12:00 UTC` (`weekday == 4 and hour >= 12`). | Built-in chop shield |
| **Guard 2B** | `LONDON_FADE_GUARD` | Blocks mean-reversion fade strategies (`FADE`, `REBOUND`, `BOUNCE`, `CAMARILLA`, `EXHAUSTION`, `PIVOT_WALL` in strategy `name`) during `08:00 <= hour < 10` UTC. | Built-in session shield |
| **Guard 3** | `POST_SL_SYMBOL_COOLDOWN` | `60`-minute quarantine on a clean symbol after any trade closes on `STOP_LOSS`. | `post_sl_symbol_cooldown_minutes: 60` |
| **Guard 4** | `SYMBOL_CAP` | Max `3` concurrent open positions on the same base symbol. | `symbol_max_concurrent: 3` |
| **Guard 5** | `CLONE_THESIS_GUARD` | Resolves concrete active TA family (`resolve_v5_active_family` maps `C01` composite's `active_component_idx` → `TA_xx` / `SE_xx` / etc.) and blocks if an open position on the **same symbol + same direction** shares that active family. | `clone_thesis_guard: true` |
| **Guard 6** | `DAILY_STRATEGY_CAP` | Max `1` executed trade per UTC calendar day per strategy (`magic`). | `daily_max_trades_per_strategy: 1` |
| **Guard 7** | `STRATEGY_CANDLE_COOLDOWN` | Min `1` M15 bar gap between consecutive placements of the same strategy. | `candle_cooldown_bars: 1` |
| **Guard 8** | `SYMBOL_CANDLE_COOLDOWN` | Min `1` M15 candle (`900s` in v5.0) gap between any two placements on the same symbol across strategies (`symbol_anti_clustering`). | `symbol_candle_cooldown_bars: 1`, `symbol_anti_clustering: true` |

---

### 3.4 Causal Currency Exposure & Correlation Guardrails — Guards 9 & 10 (`correlation_guard.py`)

#### Rolling Correlation Estimator
- Maintains up to `max_bar_cache = 500` closed M15 closes per symbol.
- Resamples to `corr_timeframe_minutes = 60` (`1h`, `closed="right", label="right"`), computes pairwise Pearson correlation on overlapping log returns `diff(log(close))` over up to `corr_lookback_bars = 72` bars (requiring `min_overlap_bars >= 24`).
- If any active pair lacks `min_overlap_bars + 1` aligned H1 closes (e.g., early warmup), gracefully falls back to `M15` (`eff_lookback = max(lookback_bars, 96)`).
- Effective directional correlation between candidate `(sym_c, sign_c)` and open trade `(sym_o, sign_o)`:
  $$\text{eff\_corr} = \text{raw\_corr}(\text{sym}_c, \text{sym}_o) \times \text{sign}_c \times \text{sign}_o$$

#### Guard 9 — Same-Currency Exposure Caps (with Hedge Exemption)
- Every pair `(BASE, QUOTE)` with sign `s ∈ {+1 BUY, -1 SELL}` adds `+s` to `BASE` net slots, `-s` to `QUOTE` net slots, and `+1` to both currencies' gross slots.
- **`CURRENCY_NET_CAP`**: Blocks if for either currency leg, `|new_net| > max_net_currency_slots` (`3`) **AND** `|new_net| > |cur_net|`. *Risk-reducing hedges (`|new_net| < |cur_net|`) are explicitly exempt!*
- **`CURRENCY_GROSS_CAP`**: Blocks if `cur_gross + 1 > max_gross_currency_slots` (`5`).

#### Guard 10 — Causal Correlation Protection (Distinct Symbols)
Evaluated across all open trades where `open_sym != cand_sym`:
1. **`CORR_ADVERSE_DRAWDOWN`**: Blocks if any open peer has `eff_corr >= 0.65` (`corr_adverse_threshold`) **and** `loss_depth_pct >= 25.0%` (`corr_adverse_loss_pct`).
2. **`CORR_TIMING_COOLDOWN`**: Blocks if any open peer has `eff_corr >= 0.70` (`corr_timing_threshold`) **and** was opened `< 30` minutes ago (`corr_timing_cooldown_minutes`).
3. **`CORR_CLUSTER_CAP`**: Blocks if the count of open peers with `eff_corr >= 0.75` (`corr_cluster_threshold`) is `>= 2` (`max_correlated_cluster_slots`).

---

### 3.5 Smart Correlation Trade Placement (`v5.0.10`, `correlation_guard.py` + `trade_controller.py`)

1. **Same-Bar Out-of-Sample Conviction Ranking (`enable_signal_ranking = true`)**:
   - Collects all valid entries across all 8 symbols on the current M15 bar before executing any order, scores each causally from out-of-sample holdout metadata + live spread/R:R:
     $$\text{score} = 25 \cdot \text{clip}(\text{Calmar}_{\text{HO}}, 0, 4) + 20 \cdot \text{clip}(\text{PF}_{\text{HO}}, 0, 3) + 0.8 \cdot \text{clip}(\text{AnnRet\%}_{\text{HO}}, 0, 30) + 12 \cdot \mathbb{1}_{\text{div8}} + 6 \cdot \mathbb{1}_{\text{nonov}} + 8 \cdot \text{clip}\!\left(1 - \frac{\text{sp}}{\text{max\_sp}}, 0, 1\right) + 3 \cdot \text{clip}\!\left(\frac{\text{TP}}{\text{SL}}, 0.5, 4\right)$$
   - Tie-breaker: `(conviction_score, in_diversified_8, holdout_calmar, -magic)` descending.
   - Ensures the highest-conviction setup claims Guard 8/9/10 and 20-slot capacity ahead of weaker simultaneous triggers. Also re-ranks `signal_queue` prior to queue dispatch.
2. **Correlation & Currency-Load Lot Tapering (`enable_lot_tapering = true`)**:
   - Computes `max_aligned_corr = max(0.0, max_{open_sym != cand_sym} eff_corr)`.
   - Correlation taper factor:
     $$\text{corr\_scale} = \begin{cases} 1.0 & r \le 0.45 \\ 0.50 & r \ge 0.75 \\ 1.0 - \frac{r - 0.45}{0.75 - 0.45}(1.0 - 0.50) & 0.45 < r < 0.75 \end{cases}$$
   - Currency cap-edge factor: `ccy_scale = 0.75` (`ccy_cap_edge_scale`) if either currency leg pushes `|new_net| >= max_net_currency_slots` (`3`) while increasing net load (`|new_net| > |cur_net|`); otherwise `1.0`.
   - Combined multiplier: `lot_scale = round(max(corr_taper_min_scale, min(corr_scale, ccy_scale)), 4)`.
3. **20-Slot `TradeController` & Cluster-Aware Room-Making (`enable_cluster_room_making = true`)**:
   - When `open == 20`:
     - All winners (`unrealized_pips > 0`) and `< 50%` SL drawdown losers (`loss_depth_ratio < 0.50`) are **strictly protected**.
     - Eligible `>= 50%` SL losers are sorted by `(cluster_tier, helps_incoming, loss_depth_ratio, -unrealized_pips, -idx)`:
       - `cluster_tier = 2`: trade leg contributes to an `AT_CAP` currency OR has `ALIGNED_RISK` conflict with `eff_corr >= 0.75`.
       - `cluster_tier = 1`: trade leg contributes to a `WARN` currency OR has `ALIGNED_RISK` conflict with `eff_corr >= 0.65`.
       - `cluster_tier = 0`: isolated loser (falls back to deepest loss).
     - `helps_incoming = 1` if cutting the candidate relieves a `WARN`/`AT_CAP` currency leg matching the incoming trade or aligns (`eff_corr >= 0.65` / same symbol+direction) with the incoming trade.
     - If no active trade is `>= 50%` SL loss, incoming signal enters `signal_queue` (`QUEUED_UNDER_50PCT`) and re-evaluates on subsequent bars.

---

## 4. Built-In Ablation Modes (`--mode` & `--ablation`)

| Mode Flag | Sizing (`lot_divisor`) | Concurrency Cap | Guards 1–8 | Guards 9–10 | Smart Placement (Rank / Taper / Cluster Cut) | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| `deployed` *(default)* | `3.0` (`0.25%` 1R equalized) | `20` (`50%` room-making) | **ON** | **ON** | **ON** (`v5.0.11` full production) | Exact live `v5.0.11` behavior |
| `v509-binary` | `3.0` (`0.25%` 1R equalized) | `20` (`50%` room-making) | **ON** | **ON** | **OFF** (`enable_signal_ranking=False`, `enable_lot_tapering=False`, `enable_cluster_room_making=False`) | Measures value of `v5.0.10` smart placement over `v5.0.9` binary blocks |
| `v502-shield` | `3.0` (`0.25%` 1R equalized) | `20` (`50%` room-making) | **ON** | **OFF** | **OFF** | Measures value of `v5.0.9/10` correlation & currency guardrails over `v5.0.2` shield |
| `v500-raw` | `1.0` (`1x` baseline risk) | `30` (1/strategy, unconstrained) | **OFF** | **OFF** | **OFF** | Unconstrained raw 30-strategy portfolio benchmark |

---

## 5. Complete `--override` Parameter Reference (Sensitivity Sweeps)

Pass repeatable `--override key=value` flags to `run_deployed_backtest.py` (values are parsed cleanly as `bool`, `int`, `float`, or `str` and deep-merged into `deployed_config.json` -> `risk_model` / `correlation_guardrails` / top-level keys):

| Override Key | Default (`v5.0.11`) | Type | Scope | Effect When Modified |
| --- | --- | --- | --- | --- |
| `concurrency_cap` | `20` | `int` | Portfolio | Maximum simultaneous open positions across all 30 strategies. |
| `lot_divisor` | `3.0` | `float` | Sizing | Divides `base_1x_risk` (`$75.00`); `1.0` = 1x (`0.75%`/trade), `3.0` = 1/3x (`0.25%`/trade). |
| `base_risk_dollars` | `25.0` | `float` | Sizing | Target 1R risk reference at `$10,000` balance (when overridden cleanly alongside `lot_divisor`). |
| `symbol_max_concurrent` | `3` | `int` | Guard 4 | Max concurrent open positions on any single currency pair. |
| `post_sl_symbol_cooldown_minutes` | `60` | `int` | Guard 3 | Minutes a pair is quarantined after a `STOP_LOSS` exit. |
| `daily_max_trades_per_strategy` | `1` | `int` | Guard 6 | Max trades per UTC calendar day per strategy (`0` disables daily cap). |
| `candle_cooldown_bars` | `1` | `int` | Guard 7 | Minimum bar gap between consecutive placements of the same strategy. |
| `symbol_candle_cooldown_bars` | `1` | `int` | Guard 8 | Minimum bar gap between placements on the same symbol (`symbol_anti_clustering`). |
| `symbol_anti_clustering` | `true` | `bool` | Guard 8 | Toggles symbol-level 1-candle anti-clustering cooldown. |
| `clone_thesis_guard` | `true` | `bool` | Guard 5 | Toggles component-level active TA family dedup per symbol+direction. |
| `room_making_loss_50pct` | `true` | `bool` | Controller | Toggles `>=50%` SL loss room-making when `concurrency_cap` is full. |
| `enabled` | `true` | `bool` | Guard 9–10 | Master switch for `correlation_guardrails` (`false` disables Guards 9–10 + smart placement). |
| `corr_timeframe_minutes` | `60` | `int` | Guard 10 | Correlation return bar size in minutes (`60` = H1). |
| `corr_lookback_bars` | `72` | `int` | Guard 10 | Rolling lookback window in `corr_timeframe_minutes` bars (`72` H1 bars = 3 trading days). |
| `min_overlap_bars` | `24` | `int` | Guard 10 | Minimum overlapping log-return observations before H1 correlation goes `LIVE`. |
| `max_bar_cache` | `500` | `int` | Guard 10 | Max M15 closes cached per symbol for correlation resampling. |
| `max_net_currency_slots` | `3` | `int` | Guard 9 | Maximum net directional exposure per currency (`±3`, hedge-exempt). |
| `max_gross_currency_slots` | `5` | `int` | Guard 9 | Maximum total gross slots touching a single currency. |
| `corr_adverse_threshold` | `0.65` | `float` | Guard 10 | Minimum `eff_corr` to trigger `CORR_ADVERSE_DRAWDOWN` check. |
| `corr_adverse_loss_pct` | `25.0` | `float` | Guard 10 | Peer SL drawdown depth (`%`) that blocks aligned correlated entries. |
| `corr_timing_threshold` | `0.70` | `float` | Guard 10 | Minimum `eff_corr` to trigger entry timing spacing cooldown. |
| `corr_timing_cooldown_minutes` | `30` | `int` | Guard 10 | Cooldown minutes after a correlated peer opens (`CORR_TIMING_COOLDOWN`). |
| `corr_cluster_threshold` | `0.75` | `float` | Guard 10 | Minimum `eff_corr` defining a tight correlated cluster. |
| `max_correlated_cluster_slots` | `2` | `int` | Guard 10 | Max open aligned peers allowed at `>= corr_cluster_threshold` (`CORR_CLUSTER_CAP`). |
| `enable_signal_ranking` | `true` | `bool` | Smart Rank | Toggles same-bar & queue out-of-sample conviction ranking. |
| `enable_lot_tapering` | `true` | `bool` | Smart Taper | Toggles continuous correlation & cap-edge lot scaling. |
| `corr_taper_start` | `0.45` | `float` | Smart Taper | Aligned correlation threshold where tapering begins (`1.00x`). |
| `corr_taper_full` | `0.75` | `float` | Smart Taper | Aligned correlation threshold reaching `corr_taper_min_scale`. |
| `corr_taper_min_scale` | `0.50` | `float` | Smart Taper | Floor lot scale multiplier under maximum correlation load. |
| `ccy_cap_edge_scale` | `0.75` | `float` | Smart Taper | Lot multiplier applied when entry reaches `max_net_currency_slots` (non-hedge). |
| `enable_cluster_room_making` | `true` | `bool` | Smart Cut | Toggles cluster-aware priority when selecting `>=50%` SL losers to cut. |
