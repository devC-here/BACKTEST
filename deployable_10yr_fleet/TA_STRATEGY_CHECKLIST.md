# Master TA & Price Action Strategy Checklist (14 FX Pairs × 24 Waves)

> [!IMPORTANT]
> Every strategy is evaluated strictly causally at **0.20 fixed lot on a $10,000 account** (max `1` open position per strategy), reported in **% account return/yr** and **Max DD %** independently across `era_2015_2019` and `era_2021_2026`.
> - **Standard Deployable**: `>= +7.50%/yr` combined (`>= +5.00%/yr` each era), **`Calmar >= 1.50`** in both eras, `PF >= 1.20`, `>= 48` Holdout trades/era, positive `1.30x` spread stress.
> - **High-Freq Exception**: `>= 90` avg trades/yr (`>= 75`/yr each era), `>= +6.00%/yr` combined (`>= +4.50%/yr` each era), **`Calmar >= 1.25`** in both eras (`worst >= 1.30`), `PF >= 1.14`.

| Wave ID | Strategy / Price Action Archetype | Status | Hope Seeds | Refined Disc Surv | Certified (14 Pairs) | Best Pair / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `TA_01` | Daily & Weekly Floor (`PP/S1/R1`) + Camarilla (`H3/L3`, `H4/L4`) Pivots | Done (V4.1) | 69 | 0 | 0 | `EURJPY M240` (`+8.69%/+12.48%/yr`, `Cal=1.00/1.43`), `GBPJPY` (`+11.3%/+9.7%/yr`) |
| `TA_02` | Price Action: Engulfing, Pinbar & 3-Bar FVG Retest | Done | 34 | 0 | 0 | `GBPJPY M240` (`+3.48%/+2.90%/yr`, `DD=1.83%/3.18%`) |
| `TA_03` | Donchian Structure Breakout + Impulse Body Ratio | Done (V4.1) | 35 | 10 (`EURUSD`, `GBPJPY`) | 0 | `GBPJPY M240 REF198` (`+11.7%/+7.8%/yr`, `Cal=2.40/2.06`), `EURUSD M60 REF088` |
| `TA_04` | Asian Range Liquidity Sweep (Judas Swing) & London Break | Done | 15 | 0 | 0 | `GBPUSD M120` (`+4.40%/+4.21%/yr`, `DD=10.2%/8.4%`) |
| `TA_05` | London & NY Opening Range Breakout (ORB) + Narrow Box | Done | 1 | 0 | 0 | `AUDJPY M120` (`+2.57%/+1.42%/yr`, `Cal=0.39/0.24`) |
| `TA_06` | Prior-Day High/Low (PDH/PDL) Sweep & Inside-Day / NR4 Break | Done | 35 | 0 | 0 | `GBPJPY M240 REF185` (`+8.23%/+6.05%/yr`, `Cal=1.74/0.96`) |
| `TA_07` | Swing High/Low Sweep + High-Volume Pinbar Wick Climax | Done | 44 | 0 | 0 | `USDCAD M180 REF088` (`+3.11%/+2.29%/yr`, `Cal=1.43/1.38`) |
| `TA_08` | Donchian Turtle-Soup False-Breakout Trap | Done | 7 | 0 | 0 | `GBPUSD M180 REF039` (`+5.78%/+7.05%/yr`, `Cal=1.10/1.37`) |
| `TA_09` | Fibonacci `38.2%–61.8%` Golden-Pocket Pullback | Done | 12 | 0 | 0 | `GBPJPY M240 REF212` (`+7.26%/+6.38%/yr`), `EURJPY M240` (`+5.87%/+5.17%/yr`) |
| `TA_10` | `RSI(14)` & `MACD` Bullish/Bearish Swing Divergence | Done | 19 | 0 | 0 | `EURJPY M180 REF112` (`+2.83%/+3.22%/yr`), `GBPCHF M180` (`+2.99%/+3.87%/yr`) |
| `TA_11` | `MACD(12,26,9)` Zero-Line Cross & Histogram Hook | Done | 47 | 1 (`AUDJPY`) | 0 | `AUDJPY M180 REF063` (`+5.69%/+5.53%/yr`, `Cal=1.77/1.31`) |
| `TA_12` | Ichimoku Kumo Cloud Breakout & Kijun-Sen Bounce | Done | 48 | 0 | 0 | `EURUSD M180 REF160` (`+5.19%/+5.41%/yr`, `Cal=1.01/0.95`) |
| `TA_13` | `ADX(14)` + `+DI / -DI` Directional Movement Ignition | Done | 39 | 0 | 0 | `EURUSD M240 REF064` (`+3.02%/+2.73%/yr`, `Cal=1.75/0.80`) |
| `TA_14` | Stacked EMA Ribbons (`8/21/55` & `13/34/89`) Pullback | Done | 71 | 0 | 0 | `GBPJPY M120 REF064` (`+4.31%/+4.45%/yr`, `Cal=1.58/2.13`) |
| `TA_15` | Supertrend + ADX + Chandelier Trailing Flip | Done | 25 | 0 | 0 | `EURGBP M180 REF034` (`+2.89%/+2.63%/yr`, `Cal=1.62/1.58`) |
| `TA_16` | Bollinger-Inside-Keltner (TTM Squeeze) Release | Done | 21 | 0 | 0 | `EURUSD M120 REF044` (`+2.60%/+3.35%/yr`, `Cal=0.92/1.44`) |
| `TA_17` | Bollinger `%B` / Z-Score Extremes + RSI Confluence | Done | 41 | 0 | 0 | `GBPUSD M240` (`+3.75%/+5.05%/yr`), `USDCAD M120` (`+3.03%/+2.79%/yr`) |
| `TA_18` | Connors `RSI(2/3)` Pullback in EMA Trend | Done | 14 | 0 | 0 | `GBPCHF M180 REF083` (`+3.51%/+3.35%/yr`, `Cal=0.54/0.84`) |
| `TA_19` | Session-Anchored VWAP Deviation + IBS Snapback | Done | 16 | 0 | 0 | `GBPJPY M60 REF092` (`+3.54%/+3.78%/yr`, `Cal=1.15/1.06`) |
| `TA_20` | `CCI(+/-100)` & `Williams %R(-80/-20)` Exhaustion Hook | Done | 15 | 0 | 0 | `GBPUSD M180 REF207` (`+9.05%/+6.17%/yr`), `EURJPY M60` (`+6.88%/+5.75%/yr`) |
| `TA_21` | Elder Triple-Screen Multi-Timeframe (`H4` + `LTF` + Trigger) | Done | 15 | 0 | 0 | `AUDUSD M180 0061` (`+3.28%/+3.16%/yr`, `Cal=0.67/0.62`) |
| `TA_22` | Asian Quiet-Channel Range Fade + Weekly Pivot | Done | 25 | 0 | 0 | `GBPCHF M240 REF202` (`+4.17%/+3.28%/yr`, `Cal=1.38/1.18`) |
| `TA_23` | London & WMR `16:00` Fix Overextension Exhaustion | Done | 27 | 0 | 0 | `AUDUSD M60 REF144` (`+3.19%/+2.36%/yr`, `Cal=1.39/0.80`) |
| `TA_24` | Per-Symbol Single-Position Multi-TA Composite (`C01`) | Done | 0 | 127 | 1 (`EURJPY`) | `EURJPY_COMP_3X` (`+11.85%/+15.50%/yr` Holdout, `Calmar=1.48`, `372t`) |
| `TA_R2` | Round-2 Surgical TA Entry/Exit Refiner (`loss_cd`, `adv_cut`, `prog_lock`, `D1`) | Done | 351 | 7 (`EURUSD`, `GBPJPY`) | 0 | `GBPJPY TA_03 M240` (`+5.48%/+7.17%/yr`, `Cal=2.01/1.87`), `EURUSD TA_03 M60` (`+6.02%/+5.24%/yr`) |
| `TA_25` | Composite V2 (`2X–5X` + Chandelier + Surgical Exit Meta) | Done | 0 | 1917 | 0 | `GBPJPY_C2_5X` (`+17.14%/+15.01%/yr` Disc, `Cal=3.70/3.73`), `AUDJPY_C2_5X` (`+9.95%/+12.07%/yr` Disc) |
| `TA_26` | `M10/M15` High-Frequency TA Scalpers (8 Liquid Pairs) | Done | 96 | 0 | 0 | Friction-negative at `M10/M15`; confirms FX TA edge lives on `M60–M240` |
| `TA_27` | Double Top / Double Bottom (`W`/`M`) & Market Structure Break (`BOS`) | Done | 25 | 0 | 0 | `EURJPY M240 REF139` (`+3.23%/+2.83%/yr`, `Cal=1.84/1.20`) |
| `TA_28` | Keltner Channel (`EMA20 ± k·ATR`) Fade & Slow Stochastic Pullback | Done | 27 | 0 | 0 | `GBPCHF M180 REF215` (`+3.89%/+3.95%/yr`), `EURJPY M60` (`+4.07%/+3.41%/yr`) |
| `TA_29` | Prior-Week High/Low (`PWH/PWL`) Sweep/Break & `00/50` Big-Figure Pinbar | Done | 56 | 0 | 0 | `GBPUSD M240 REF154` (`+4.41%/+4.80%/yr`, `Cal=2.03/1.20`) |
| `TA_30` | Nial Fuller `Fakey` Inside-Bar Trap & Heikin-Ashi Impulse | Done | 38 | 0 | 0 | `USDCHF M120` (`Cal=1.70/1.76`), `EURUSD M180` (`+3.45%/+4.52%/yr`, `Cal=1.84/1.60`) |
| `TA_31` | Volatility Contraction (`VCP`) Breakout & `EMA(200)` Bounce/Stretch | Done | 28 | 0 | 0 | `GBPUSD M60 REF189` (`+5.16%/+2.65%/yr`, `Cal=1.98/1.55`) |
| `TA_32` | Regime-Balanced `2X/3X` TA Triad (`Trend + Level/PA + Mean-Rev`) | Done | 0 | 913 | 0 | `GBPJPY_TRD_3X` (`+16.15%/+12.08%/yr` Disc, `Cal=4.75/2.92`) |
