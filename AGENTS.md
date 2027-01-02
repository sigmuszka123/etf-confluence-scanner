# AGENTS.md — etf-confluence-scanner

## Architektura projektu
- **Skaner główny (`scanner.py`, `indicators.py`, `main.py`, `config.yaml`)**: 1D Mean Reversion na akcjach USA oraz ETF/akcjach EU. Twarde filtry ryzyka w `config.yaml`: `require_uptrend_sma200: true`, `use_atr_sl: true` (`2.0 * ATR_14`), `max_sl_distance_pct: 6.5`, `max_candle_change_pct: 3.0`, `min_rr_to_tp1: 1.00`, `min_rr_to_tp2: 1.40`, `min_criteria_required: 3`.
  - Dwa poprawne tryby: `pullback` (`Close < SMA20 -> TP1 = SMA20`) oraz `continuation` (`Close >= SMA20 -> TP1 = BB_Upper`).
  - `evaluate_ticker()` przekazuje do promptu AI metryki liczbowe: `setup_mode`, `score`, `rr_tp1`, `close_vs_sma20_pct`, `upper_wick_pct`, `lower_wick_pct`, `sma200_slope_20d`.
- **Audyt wizyjny AI (`ai_auditor.py`, `chart_generator.py`)**: ocena wykresów mplfinance przez `gemini-4-hydrogen` (`thinking_level=HIGH`), werdykty `PASS` / `WATCHLIST` / `REJECT`, aktywne twarde reguły VETO (`BROKEN_MACRO`, `NEWS_SHOCK`, `OVERHEAD_SUPPLY`; `REJECTION_WICK` wycofany, zachowana kompatybilność wsteczna w `normalize_verdict()`). Wszystkie audytowane setupy zapisywane są do `ai_audit_log.jsonl`.
- **Powiadomienia i harmonogram**: Telegram (`notifier.py`), GitHub Actions (`run_scanner.yml` pn–pt `37 22 * * 1-5` UTC, `GEMINI_MODEL=gemini-4-hydrogen`, `GEMINI_THINKING_LEVEL=HIGH`; `weekly_heartbeat.yml` nd `18:00` UTC).
- **Egzekucja Alpaca Paper Trading (`execution/`)**:
  - izolowany pakiet (`models.py`, `risk_engine.py`, `alpaca_broker.py`, `runner.py`), sterowany flagą `paper_trading.enabled` w `config.yaml`,
  - tylko akcje USA (bez sufiksów `.DE/.PA/.L/.WA/.AS/.SW`; normalizacja `BF-B` -> `BF.B`),
  - **bramka AI (`paper_trading.ai_gate_mode`)**: obsługuje `"strict_pass_conf"`, `"news_shock_only"` (aktywna przed testem 30-dniowym) oraz `"off"`. W trybie `"news_shock_only"` blokuje wyłącznie `veto_rule` z `blocked_veto_rules` (`["NEWS_SHOCK"]`), bez odcinania `WATCHLIST` czy `confidence_score < 8`; `allow_on_ai_error: false` (fail-closed dla `BYPASS`/`ERROR`),
  - twarde warunki wejścia: `rr_tp1 >= 1.0`, `sl_pct <= 6.5%`,
  - **ranking kandydatów (`execution/risk_engine.py`)**: `(-ai_confidence, -score, +rr_tp1, ticker)`,
  - zlecenie: `LimitOrderRequest` BRACKET GTC (`limit_price = round(close * 1.015, 2)`), 100% wyjścia na `TP1` (`tp1_only`) i czysty Stop Market na `SL` (wyłącznie `stop_price`),
  - Step 0 anuluje niewypełnione „zombie” zlecenia BUY (`new`/`accepted`/`pending_new`) bez ruszania nóg SELL,
  - TimeStop = 20 sesji giełdowych USA,
  - sizing i limity: `1%` ryzyka na SL, max `20%` equity na spółkę, `int qty`, `max_open_positions=5`, `max_daily_entries=2`, `max_per_sector=1` (z `sectors_cache.json`).
- **Backtester i skrypty badawcze**: `backtest.py` (cache 2y w śledzonym `data_cache/`, 8y w nieśledzonym `data_cache_8y/`), `research_strategies.py`, `research_filters.py`, `blind_ai_test.py`.
- **Testy**: `python -m unittest test_scanner.py test_execution.py`.

## Wnioski z 8-letniego backtestu (`2018–2026`, `us_equity_only`, po kosztach, bez ETF-ów)
Badano **893/898** spółek USA (`809–811` po filtrze `max_daily_jump <= 40%`; `N=4,294` dla `split_tp1_tp2`, `N=4,314` dla `tp1_only`; rozgrzewka od 2017).

> **Uwaga metodologiczna:** `tickers.csv` zawiera spółki istniejące w 2026 r. (**survivorship bias** zawyża bezwzględne EV w latach 2018–2025, szczególnie w skoncentrowanym Momentum Top 5). Przy wnioskach liczą się przede wszystkim spójne różnice względne między bessą 2022 a hossą 2023–2026.

### Co działa spójnie w bessie (2022) i hossie (2023–2026)
1. **NIE sortuj po najwyższym `rr_tp1`.** W portfelu `5/1/2` (`score>=3`) sortowanie `(-rr_tp1, -score)` przegrywa zarówno z `legacy (-score, -rvol)`, jak i z odwrotnym `rr_tp1` (`+rr_tp1`) w obu trybach wyjścia i obu reżimach.
2. **Cała przewaga `rr_tp1` skupia się w `1.0–1.5`** (`PF 1.14–1.24` w 2018–2026; w `2022` przedział `1.25–1.50` był wyraźnie odporniejszy niż `1.50–2.00`).
3. **ETF-y konsekwentnie tracą** (w 14-miesięcznym przekroju `PF 0.78–0.81`) — egzekucja wyłącznie na `us_equity_only`.
4. **Niski `rvol <= 1.0` bije środkowe `(1.4, 2.0]`** w obu reżimach (`2022`: `+0.055R` vs `-0.288R`; `2023–2026`: `+0.108R` vs `+0.082R`).

### Wyniki pozostałych badań ilościowych (`blind_ai_test`, `research_strategies.py`, `research_filters.py`)
- **Ślepy test AI (`blind_ai_test.py`, `gemini-4-hydrogen HIGH`, zanonimizowane wykresy 2022 & 2024, po deduplikacji `N=135` na `113` unikalnych dniach):**
  - `NON-REJECT` (`N=126`, 93.3%): `WR 50.0%`, `-0.028R`, `PF 0.95`; `WATCHLIST` (`N=50`): `WR 50.0%`, `+0.002R`; `PASS<=7` (`N=57`): `WR 50.9%`, `-0.040R`; **`PASS>=8` (`N=19`, 14.1%): `WR 47.4%`, `-0.070R`, `PF 0.86`**; `REJECT` (`N=9`, 6.7%): `WR 33.3%`, `-0.145R` (`6/9` strat, **`p=0.2690`**).
  - Korelacja `corr(confidence_score, R)`: **`+0.047` (ALL) / `+0.027` (NON-REJECT)** — próg `>= 8` odrzucał ~86% sygnałów bez mierzalnego liftu.
  - Reguły VETO: **`NEWS_SHOCK` `3/3` straty (`-0.767R`)**, `OVERHEAD_SUPPLY` `1W/1L` (`+0.011R`), `REJECTION_WICK` `2W/2L` (`+0.243R` — usunięty z twardych VETO).
  - Wstępne porównanie `helium HIGH` vs `hydrogen HIGH` na `N=21` wspólnych wykresów: zgodność `17/21 (81%)`, brak przełomu (`corr=+0.079` vs `-0.026`).
- **Porównanie 6 niestrojonych strategii (`research_strategies.py`, `809` akcji USA, `5×20%` mark-to-market, koszt `0.05%/stronę`, `2018–2026`):**
  - `SPY B&H`: `+13.69% CAGR`, `MaxDD 33.72%`, `Calmar 0.41`.
  - `Mean Reversion (tp1_only)`: `+4.20% CAGR`, `MaxDD 26.18%` (najniższy DD ze wszystkich; w 2022 tylko `10.87%` DD, `-1.85%`), `N=887`, korelacja miesięczna z `Mom12_1 = 0.171`.
  - `Trend Pullback`: `+8.27% CAGR`, `MaxDD 53.18%`; `Donchian 20/10`: `-2.42% CAGR`, `MaxDD 46.52%`; `Liquidity Sweep`: `+7.74% CAGR`, `MaxDD 37.88%`.
  - `Cross-Sec Momentum 12-1M`: `+49.92% CAGR`, `MaxDD 59.69%` (**silnie zawyżone przez survivorship bias** — Top 5 z dzisiejszych `2026` spółek, bez delistingów!).
  - **Wyjaśnienie różnicy `2023–2026 AvgR` między `research_strategies.py` (`-0.048R`, portfel `5×20%`, `N=420`) a `research_filters.py` (`+0.089R`, unconstrained, `N=1,894`):** przewaga unconstrained w `2023–2026` koncentruje się w szerokich dniach wyprzedaży (średnio `8.5` sygnałów/dzień), podczas gdy portfel 5-slotowy zapełnia się w spokojne dni (średnio `2.9–3.5` sygnałów/dzień), tracąc większość szerokich odbić.
- **Test filtrów strukturalnych (`research_filters.py`, `N=4,314`, zamrożone kwartyle `IS 2018–2022 → OOS 2023–2026`, date-cluster bootstrap `B=5,000`):**
  - **`0/7 PASS`** — żaden z filtrów (`SMA200_slope_20d`, `SMA200_slope_60d`, `ADX_14`, `range_to_atr_20d`, `upper_wick_pct`, `RSI_14`, `Close>=SMA20`) nie przeszedł kryterium spójności IS/OOS + monotoniczności + `p_cl < 0.05`.
  - `SMA200_slope_20d/60d` traci istotność po klasteryzacji dat (`p_cl=0.206–0.680`) i **odwraca znak w 2022** (`Q4 = -0.465R / -0.496R`).
  - `ADX_14` i `range_to_atr_20d` odwracają znak między IS a OOS.
  - `upper_wick_pct` nie wspiera `REJECTION_WICK` (`OOS Q4 = +0.153R` vs `Q1 = +0.035R`), a `Close >= SMA20` wypada spójnie numerycznie wyżej (`+0.121R` vs `+0.065R`, `TimeStop 11.4%` vs `20.9%`, choć `p_cl=0.499 / 0.765`).

### Czego NIE wprowadzać ponownie bez nowych dowodów
- Binarnego filtra reżimu `SPY > SMA50` ani `SPY > SMA200` (ani odwróconego `SPY <= SMA200`).
- Sortowania kandydatów po najwyższym `rr_tp1`.
- Progu `min_ai_confidence >= 8` jako rzekomej gwarancji wyższego EV (do potwierdzenia w żywym `ai_audit_log.jsonl`).
- Reguły `REJECTION_WICK` jako twardego VETO w Mean Reversion.
- Filtrów `SMA200_slope`, `ADX_14`, `range_to_atr_20d` ani `RSI_14`.
- Założenia, że `split_tp1_tp2` zawsze bije `tp1_only` (`tp1_only` lepiej broni się w 2020 i 2022).
