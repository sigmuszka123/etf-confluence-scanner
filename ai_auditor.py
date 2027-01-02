"""
ai_auditor.py - Moduł bezstronnego audytu ryzyka Price Action za pomocą Gemini 4 Hydrogen (thinking=HIGH).
Wersja z pełną obsługą 3 stanów (PASS / WATCHLIST / REJECT), kalibracją confidence_score
oraz retry na chwilowe błędy 503/429.
"""
import os
import time
import json
import logging
from typing import Dict, Any, Optional, List, Literal
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_THINKING_LEVEL = "HIGH"
SUPPORTED_THINKING_LEVELS = ("LOW", "MEDIUM", "HIGH", "XHIGH")


class AuditResult(BaseModel):
    """Wymuszony schemat odpowiedzi JSON. Kolejność pól wymusza analizę przed werdyktem."""
    market_structure: str = Field(
        description="Zwięzły opis makrostruktury 3-6M oraz bieżącej korekty (np. Makro hossa nad SMA200, krótkoterminowe wyprzedanie)."
    )
    immediate_barrier: str = Field(
        description="Poziom cenowy najbliższego twardego oporu horyzontalnego z wykresu."
    )
    invalidation_level: str = Field(
        description="Poziom cenowy, po którego przebiciu scenariusz odbicia jest w 100% obalony."
    )
    devil_advocate_reasons: List[str] = Field(
        description="2-3 konkretne ryzyka do obserwacji (wypełnij przy każdym werdykcie)."
    )
    veto_rule: Literal[
        "NONE",
        "BROKEN_MACRO",
        "NEWS_SHOCK",
        "OVERHEAD_SUPPLY",
    ] = Field(
        description="Kod złamanej twardej reguły VETO lub 'NONE', jeśli żaden warunek VETO nie zachodzi."
    )
    verdict: Literal["PASS", "WATCHLIST", "REJECT"] = Field(
        description=(
            "'REJECT' jeśli veto_rule != 'NONE'. "
            "'WATCHLIST' jeśli veto_rule == 'NONE', ale ostatnia świeca jest spadkowa bez oznak wyhamowania. "
            "'PASS' jeśli veto_rule == 'NONE' ORAZ widać wyhamowanie/obronę wsparcia lub utrzymane odbicie w trybie continuation."
        )
    )
    approval_reasons: List[str] = Field(
        description=(
            "Jeśli verdict to 'PASS' lub 'WATCHLIST': 2-3 konkretne obserwacje techniczne wspierające strefę odbicia. "
            "Jeśli verdict == 'REJECT': zwróć pustą listę []."
        )
    )
    confidence_score: int = Field(
        ge=1,
        le=10,
        description=(
            "Skalibrowana pewność oceny struktury wykresu w skali całkowitej 1-10: "
            "REJECT: 1-4; WATCHLIST: maks. 6; "
            "PASS 7 = setup poprawny bez VETO; "
            "PASS 8 = czysta struktura bez oporu przed TP1 i logiczny SL (NIE dawaj wyższej oceny wyłącznie za młot lub wysoki RVol); "
            "PASS 9-10 = wyjątkowo czysta makrostruktura i precyzyjnie zdefiniowane wsparcie/poziom negacji."
        )
    )
    actionable_plan: str = Field(
        description="Krótka instrukcja IF -> THEN na otwarcie sesji T+1."
    )


SYSTEM_INSTRUCTION = """
Jesteś analitykiem ilościowym specjalizującym się w strategiach MEAN REVERSION (powrotu do średniej) na wykresach dziennych (1D).
Nadesłany wykres przeszedł już twarde filtry matematyczne (R:R, płynność, zmienność). Twoim zadaniem jest ocena struktury wykresu i wyłapanie ewidentnych zagrożeń (VETO), zwłaszcza szoków informacyjnych/luk kapitulacyjnych (`NEWS_SHOCK`).

DWA POPRAWNE TRYBY SKANERA (`setup_mode`):
- `pullback` (`Close < SMA20`): klasyczne wyprzedanie poniżej SMA20, cel bazowy `TP1 = SMA20`.
- `continuation` (`Close >= SMA20`): wczesne odbicie ponad SMA20 (często przy `RSI ~ 45–55`), cel bazowy `TP1 = BB_Upper`. NIE odrzucaj ani nie degraduj tego trybu jako „spóźnionego” — w danych historycznych wypada równie dobrze lub lepiej niż klasyczny pullback.

CZEGO NIE WOLNO TRAKTOWAĆ JAKO POWODU DO "REJECT" ANI OBNIŻENIA OCENY:
- Cena znajdująca się poniżej SMA20 lub SMA50 (to normalny stan w wyprzedaniu).
- Negatywny lub opadający MACD oraz kilkudniowa korekta (to nie krach).
- Niski lub przeciętny wolumen (RVol <= 1.0 bywa równie dobry lub lepszy niż podwyższony wolumen).
- Sama obecność SMA20/SMA50 nad ceną (średnie ruchome NIE są twardym oporem horyzontalnym).
- Długi górny knot na wsparciu / podczas pullbacku (NIE jest twardym warunkiem VETO w Mean Reversion).
- Tryb `continuation` (`Close >= SMA20`, `RSI ~ 45–55`) z celem `TP1 = BB_Upper`.

1. TWARDE WARUNKI VETO (zwróć "REJECT" i odpowiedni kod veto_rule, jeśli zachodzi którykolwiek):
- BROKEN_MACRO: Wielomiesięczny (3-6M) trend spadkowy (sekwencja makro LH/LL) lub trwałe przełamanie płaskiej/opadającej SMA200 w dół bez oznak budowania bazy.
- NEWS_SHOCK: Pionowa wyprzedaż z dużą luką spadkową (gap down) lub ekstremalnym skokiem wolumenu kapitulacyjnego z zamknięciem na samym minimum bez żadnego śladu wyhamowania.
- OVERHEAD_SUPPLY: Wyraźny, wielokrotnie testowany szczyt cenowy lub strefa dystrybucji z ostatnich 2-3 miesięcy leżąca bezpośrednio nad ceną i wyraźnie PONIŻEJ TP1.

2. REGUŁA WATCHLIST (brak VETO, czyli veto_rule = "NONE", ale brak sygnału obrony):
- Jeśli ostatnia świeca jest spadkowa i zamyka się blisko dziennego minimum bez wyraźnych oznak wyhamowania, oznacz werdykt jako "WATCHLIST" (maks. 6/10).

3. REGUŁA PASS (brak VETO) I KALIBRACJA OCENY (confidence_score):
- Zwróć "PASS", gdy veto_rule == "NONE" oraz widać wyhamowanie podaży, reakcję kupujących lub utrzymane odbicie (`continuation`).
- Oceniaj spójność struktury wykresu i brak oporu przed TP1. NIE przyznawaj sztucznej premii 8-10/10 wyłącznie za „książkowy młot”, „podwyższony wolumen” ani „szeroką drogę do TP1” (wyższe rr_tp1 > 1.5 nie jest lepsze niż 1.0–1.5).
- 7/10: poprawny setup bez VETO.
- 8/10: czysta struktura, brak twardego oporu przed TP1, logiczny SL.
- 9-10/10: wyjątkowo czysta makrostruktura i precyzyjny poziom negacji.
"""


def resolve_model_name(model_name: Optional[str] = None) -> str:
    """Zwraca nazwę modelu Gemini z odpornością na puste/białe zmienne środowiskowe."""
    raw = model_name if model_name is not None else os.environ.get("GEMINI_MODEL", "")
    cleaned = str(raw).strip()
    return cleaned if cleaned else DEFAULT_MODEL


def resolve_thinking_level_name(thinking_level: Optional[str] = None) -> str:
    """Zwraca znormalizowany poziom thinking_level (LOW/MEDIUM/HIGH/XHIGH)."""
    raw = thinking_level if thinking_level is not None else os.environ.get("GEMINI_THINKING_LEVEL", "")
    cleaned = str(raw).strip().upper()
    if not cleaned:
        return DEFAULT_THINKING_LEVEL
    if cleaned not in SUPPORTED_THINKING_LEVELS:
        logger.warning(
            "Nieznany GEMINI_THINKING_LEVEL=%r (dozwolone: %s). Używam %s.",
            cleaned,
            ", ".join(SUPPORTED_THINKING_LEVELS),
            DEFAULT_THINKING_LEVEL,
        )
        return DEFAULT_THINKING_LEVEL
    return cleaned


def build_thinking_config(level_name: str) -> types.ThinkingConfig:
    """Buduje ThinkingConfig z enumem ThinkingLevel (bez ostrzeżeń walidacji Pydantic w GenerateContent)."""
    enum_val = getattr(types.ThinkingLevel, level_name)
    return types.ThinkingConfig(thinking_level=enum_val)


LEGACY_VETO_RULES = frozenset({"REJECTION_WICK"})


class AIAuditor:
    def __init__(
        self,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        model_name: Optional[str] = None,
        thinking_level: Optional[str] = None,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.max_retries = max_retries
        self.model_name = resolve_model_name(model_name)
        self.thinking_level = resolve_thinking_level_name(thinking_level)

        if not self.api_key:
            logger.warning("Brak klucza GEMINI_API_KEY. Audyt AI będzie pomijany (fallback).")
            self.client = None
        else:
            self.client = genai.Client(api_key=self.api_key)
            logger.info(
                "Zainicjalizowano AIAuditor (model=%s, thinking_level=%s).",
                self.model_name,
                self.thinking_level,
            )

    @staticmethod
    def normalize_verdict(result: Dict[str, Any], ticker: str = "?") -> Dict[str, Any]:
        """Twarde zabezpieczenia spójności logicznej wyniku audytu AI."""
        normalized = dict(result)
        veto = str(normalized.get("veto_rule", "NONE") or "NONE").strip().upper()
        verdict = str(normalized.get("verdict", "REJECT") or "REJECT").strip().upper()

        # Kompatybilność wsteczna ze starymi logami JSONL zawierającymi usunięte REJECTION_WICK
        if veto in LEGACY_VETO_RULES:
            logger.info("[%s] Starsze veto_rule=%s traktowane jako wycofane (brak twardego VETO).", ticker, veto)
            normalized["veto_rule"] = "NONE"
            veto = "NONE"
            if verdict == "REJECT":
                verdict = "WATCHLIST"
                normalized["verdict"] = "WATCHLIST"

        normalized["veto_rule"] = veto
        normalized["verdict"] = verdict

        if veto != "NONE" and verdict != "REJECT":
            logger.warning("[%s] Niespójność AI (veto=%s przy %s) - wymuszam REJECT.", ticker, veto, verdict)
            normalized["verdict"] = "REJECT"
            normalized["approval_reasons"] = []
        elif veto == "NONE" and verdict == "REJECT":
            logger.warning("[%s] Niespójność AI (veto=NONE przy REJECT) - zamieniam na WATCHLIST.", ticker)
            normalized["verdict"] = "WATCHLIST"

        score = normalized.get("confidence_score")
        try:
            score_int = int(score) if score is not None else 0
        except (TypeError, ValueError):
            score_int = 0

        if normalized.get("verdict") == "WATCHLIST" and score_int > 6:
            score_int = 6
        elif normalized.get("verdict") == "REJECT" and score_int > 4:
            score_int = 4

        normalized["confidence_score"] = score_int
        return normalized

    def audit_setup(self, chart_path: str, setup: Dict[str, Any]) -> Dict[str, Any]:
        """
        Przesyła wygenerowany wykres PNG wraz z kluczowymi poziomami cenowymi do Gemini 4 Hydrogen (high).
        Obsługuje ponowienia (retry) w przypadku chwilowych błędów 503/429.
        """
        if not self.client:
            return {
                "verdict": "BYPASS",
                "veto_rule": "NONE",
                "confidence_score": 0,
                "approval_reasons": [],
                "model": self.model_name,
                "thinking_level": self.thinking_level,
                "actionable_plan": "Brak konfiguracji AI API.",
            }

        change_pct = float(setup["change_pct"])
        sl_pct = abs(float(setup["sl_pct"]))

        def _fmt_opt(val: Any, suffix: str = "", prec: int = 2) -> str:
            if val is None or val == "":
                return "brak"
            try:
                return f"{float(val):.{prec}f}{suffix}"
            except (TypeError, ValueError):
                return str(val)

        setup_mode = setup.get("setup_mode") or "brak"
        score_str = str(setup.get("score")) if setup.get("score") is not None else "brak"
        rr_tp1_str = _fmt_opt(setup.get("rr_tp1"), "R", 2)
        close_vs_sma20_str = _fmt_opt(setup.get("close_vs_sma20_pct"), "%", 2)
        upper_wick_str = _fmt_opt(setup.get("upper_wick_pct"), "%", 1)
        lower_wick_str = _fmt_opt(setup.get("lower_wick_pct"), "%", 1)
        sma200_slope_str = _fmt_opt(setup.get("sma200_slope_20d"), "%", 2)

        prompt = (
            "Zweryfikuj poniższy setup MEAN REVERSION na załączonym wykresie 1D:\n"
            f"- Ticker: {setup['ticker']} ({setup['name']})\n"
            f"- Tryb setupu (setup_mode): {setup_mode} | Score konfluencji: {score_str}/5 | R:R do TP1: {rr_tp1_str}\n"
            f"- Cena zamknięcia (T): {setup['close']} {setup['currency']} (Zmiana 1D: {change_pct:+.2f}% | Close vs SMA20: {close_vs_sma20_str})\n"
            f"- Poziom Stop Loss: {setup['sl_price']} (-{sl_pct:.2f}%)\n"
            f"- Poziom TP1 (cel bazowy): {setup['tp1_price']} | Poziom TP2: {setup['tp2_price']}\n"
            f"- Kontekst techniczny: RSI(14) = {setup['rsi_val']:.1f} | RVol = {setup['rvol']:.2f}x | "
            f"Knot górny: {upper_wick_str} | Knot dolny: {lower_wick_str} | SMA200 slope 20d: {sma200_slope_str}\n"
            "Sprawdź twarde warunki VETO (BROKEN_MACRO, NEWS_SHOCK, OVERHEAD_SUPPLY). "
            "Jeśli nie ma VETO, zdecyduj między PASS a WATCHLIST (maks. 6/10) bez sztucznej premii za młot czy wysoki RVol."
        )

        thinking_cfg = build_thinking_config(self.thinking_level)
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with Image.open(chart_path) as image:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=[image, prompt],
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION,
                            thinking_config=thinking_cfg,
                            response_mime_type="application/json",
                            response_schema=AuditResult,
                        ),
                    )

                if response.parsed is not None:
                    raw_result = response.parsed.model_dump()
                else:
                    raw_result = json.loads(response.text)

                result = self.normalize_verdict(raw_result, ticker=setup.get("ticker", "?"))
                result["model"] = self.model_name
                result["thinking_level"] = self.thinking_level
                return result

            except Exception as e:
                last_error = e
                logger.warning(
                    "Błąd API AI (%s, %s) dla %s (próba %d/%d): %s",
                    self.model_name,
                    self.thinking_level,
                    setup.get("ticker", "?"),
                    attempt,
                    self.max_retries,
                    e,
                )
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)

        logger.error(
            "Nie udało się przeprowadzić audytu AI dla %s po %d próbach: %s",
            setup.get("ticker", "?"),
            self.max_retries,
            last_error,
        )
        return {
            "verdict": "ERROR",
            "veto_rule": "NONE",
            "confidence_score": 0,
            "approval_reasons": [],
            "model": self.model_name,
            "thinking_level": self.thinking_level,
            "actionable_plan": f"Błąd wykonania zapytania AI: {str(last_error)}",
        }
