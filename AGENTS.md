# AGENTS.md — etf-confluence-scanner

## Architektura projektu
- **Skaner główny (`scanner.py`, `indicators.py`, `main.py`, `config.yaml`)**: 1D Mean Reversion na akcjach USA oraz ETF/akcjach EU. Twarde filtry ryzyka w `config.yaml`: `require_uptrend_sma200: true`, `use_atr_sl: true` (`2.0 * ATR_14`), `max_sl_distance_pct: 6.5`, `max_candle_change_pct: 3.0`, `min_rr_to_tp1: 1.00`, `min_rr_to_tp2: 1.40`, `min_criteria_required: 3`.
- **Audyt wizyjny AI (`ai_auditor.py`, `chart_generator.py`)**: ocena wykresów mplfinance przez `gemini-4-hydrogen` (`thinking_level=HIGH`), werdykty `PASS` / `WATCHLIST` / `REJECT`, twarde reguły VETO (`BROKEN_MACRO`, `NEWS_SHOCK`, `OVERHEAD_SUPPLY`, `REJECTION_WICK`) oraz kalibracja `confidence_score` (1–10).
- **Powiadomienia i harmonogram**: Telegram (`notifier.py`), GitHub Actions (`run_scanner.yml` pn–pt 22:30/22:37 UTC, `weekly_heartbeat.yml` nd 18:00 UTC).
- **Egzekucja Alpaca Paper Trading (`execution/`)**:
  - izolowany pakiet (`models.py`, `risk_engine.py`, `alpaca_broker.py`, `runner.py`), sterowany flagą `paper_trading.enabled` w `config.yaml`,
  - tylko akcje USA (bez sufiksów `.DE/.PA/.L/.WA/.AS/.SW`; normalizacja `BF-B` -> `BF.B`),
  - warunki wejścia: `verdict == "PASS"`, `confidence_score >= 8`, `rr_tp1 >= 1.0`, `sl_pct <= 6.5%`,
  - **ranking kandydatów (`execution/risk_engine.py`)**: `(-ai_confidence, -score, +rr_tp1, ticker)` — najpierw wyższa pewność AI, potem wyższy `score` konfluencji, a przy remisie **niższe** `rr_tp1`,
  - zlecenie: `LimitOrderRequest` BRACKET GTC (`limit_price = round(close * 1.015, 2)`), 100% wyjścia na `TP1` (`tp1_only`) i czysty Stop Market na `SL` (wyłącznie `stop_price`),
  - Step 0 anuluje niewypełnione „zombie” zlecenia BUY (`new`/`accepted`/`pending_new`) bez ruszania nóg SELL,
  - TimeStop = 20 sesji giełdowych USA,
  - sizing i limity: `1%` ryzyka na SL, max `20%` equity na spółkę, `int qty`, `max_open_positions=5`, `max_daily_entries=2`, `max_per_sector=1` (z `sectors_cache.json`).
- **Backtester (`backtest.py`)**: lokalny cache 2y w śledzonym `data_cache/` (1111 plików CSV); testy długoterminowe w osobnym, nieśledzonym `data_cache_8y/`. Flagi CLI m.in.: `--exit-mode`, `--sort-mode`, `--asset-filter`, `--regime-filter`, `--regime-ticker`, `--min-score` / `--respect-min-score`.
- **Testy**: `python -m unittest test_scanner.py test_execution.py`.

## Wnioski z 8-letniego backtestu (2018–2026, `us_equity_only`, po kosztach, bez ETF-ów)
Badano **893/898** spółek USA (rozgrzewka `SMA200` od 2017; `N=4,294` dla `split_tp1_tp2`, `N=4,314` dla `tp1_only` po filtrze `max_daily_jump <= 40%`; test wrażliwości do `100%` dał praktycznie ten sam PF `1.11` vs `1.12`).

> **Uwaga metodologiczna:** `tickers.csv` zawiera spółki istniejące w 2026 r. (**survivorship bias** zawyża bezwzględne EV w latach 2018–2025). Przy wnioskach liczą się przede wszystkim spójne różnice względne między bessą 2022 a hossą 2023–2026.

### Co działa spójnie w bessie (2022) i hossie (2023–2026)
1. **NIE sortuj po najwyższym `rr_tp1`.** W portfelu `5/1/2` (`score>=3`) sortowanie `(-rr_tp1, -score)` przegrywa zarówno z `legacy (-score, -rvol)`, jak i z odwrotnym `rr_tp1` (`+rr_tp1`) w obu trybach wyjścia i w obu reżimach (`2022` i `2023–2026`):
   - `tp1_only`: `legacy` `+0.049R` (`PF 1.10`, `MaxDD 22.64%`) vs `rr_score` `-0.017R` (`PF 0.97`, `MaxDD 43.13%`),
   - `split_tp1_tp2`: `legacy` `+0.061R` (`PF 1.12`, `MaxDD 23.80%`) vs `rr_score` `-0.014R` (`PF 0.97`, `MaxDD 30.51%`).
2. **Cała przewaga `rr_tp1` skupia się w `1.0–1.5`** (`PF 1.14–1.24` w 2018–2026; w `2022` przedział `1.25–1.50` był wyraźnie odporniejszy niż `1.50–2.00`). Wyższe `rr_tp1` oznacza dalej oddaloną `SMA20` względem `ATR(14)` („łapanie spadającego noża”).
3. **ETF-y konsekwentnie tracą** (w 14-miesięcznym przekroju `PF 0.78–0.81` w obu trybach wyjścia) — pozostawiamy egzekucję na `us_equity_only`.
4. **Niski `rvol <= 1.0` bije środkowe `(1.4, 2.0]`** w obu reżimach (`2022`: `+0.055R` vs `-0.288R`; `2023–2026`: `+0.108R` vs `+0.082R`).

### Czego NIE wprowadzać ponownie bez nowych dowodów (nieprzechodzące próby cyklu)
- **Nie proponować binarnego filtra reżimu `SPY > SMA50` ani `SPY > SMA200` (ani odwróconego `SPY <= SMA200`).** Na samym 2026 `SPY <= SMA200` wyglądał na anomalię (`PF 6.25`), ale w **2020 COVID** stracił `-0.770R` (`PF 0.22`, `-$4,604`), a w **2023–2025** przegrał z `SPY > SMA200` (`-0.030R` vs `+0.129R`). Łącznie 2018–2026: `SPY > SMA200` `+0.075R` (`PF 1.15`) vs `SPY <= SMA200` `-0.027R` (`PF 0.95`).
- **Nie zakładać, że `split_tp1_tp2` zawsze bije `tp1_only`.** W hossie 2023–2026 wygrywa `split_tp1_tp2` (`+0.098R` vs `+0.066R`), ale w krachu **2020** (`-0.254R` vs `-0.334R`) i bessie **2022** (`-0.151R` vs `-0.187R`) lepiej broni się `tp1_only` (w portfelu `5/1/2` 2018–2026 `tp1_only` dał `+$2,291` vs `+$1,845`).
- **`score >= 4` nie był spójnie lepszy w 2022**: poprawia hossę (`PF 1.59`) i obniża `MaxDD` portfela (`9.02%`), ale w `2022` przegrał ze `score == 3` (`-0.280R`, `N=31` vs `-0.161R`, `N=256`). `score == 5` jest zbyt rzadki (`N=23` w 8 lat).
