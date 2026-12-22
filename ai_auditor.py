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
        "REJECTION_WICK",
    ] = Field(
        description="Kod złamanej twardej reguły VETO lub 'NONE', jeśli żaden warunek VETO nie zachodzi."
    )
    verdict: Literal["PASS", "WATCHLIST", "REJECT"] = Field(
        description=(
            "'REJECT' jeśli veto_rule != 'NONE'. "
            "'WATCHLIST' jeśli veto_rule == 'NONE', ale ostatnia świeca jest spadkowa bez dolnego knota/formacji odwrócenia. "
            "'PASS' jeśli veto_rule == 'NONE' ORAZ widać oznaki wyhamowania/obrony wsparcia."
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
            "Skalibrowana pewność oceny w skali całkowitej 1-10: "
            "REJECT: 1-4; WATCHLIST: maks. 6; "
            "PASS 7 = setup poprawny, ale umiarkowany (np. średnia świeca obrony lub słaby kontekst makro); "
            "PASS 8 = wyraźna konfluencja i czysta obrona wsparcia, brak przeszkód do TP1 (próg automatycznej egzekucji); "
            "PASS 9-10 = setup podręcznikowy (silny trend >SMA200, książkowa formacja odwrócenia, brak oporu przed TP1)."
        )
    )
    actionable_plan: str = Field(
        description="Krótka instrukcja IF -> THEN na otwarcie sesji T+1."
    )


SYSTEM_INSTRUCTION = """
Jesteś analitykiem ilościowym specjalizującym się w strategiach MEAN REVERSION (powrotu do średniej) na wykresach dziennych (1D).
Nadesłany wykres przeszedł już twarde filtry matematyczne (R:R, płynność, zmienność). Twoim zadaniem jest ocena struktury wykresu i wyłapanie zagrożeń (VETO) oraz rozróżnienie gotowego setupu (PASS) od setupu wymagającego potwierdzenia (WATCHLIST).

CZEGO NIE WOLNO TRAKTOWAĆ JAKO POWODU DO "REJECT" (naturalne cechy Mean Reversion):
- Cena znajdująca się poniżej SMA20 lub SMA50 (to normalny stan w wyprzedaniu).
- Negatywny lub opadający MACD oraz kilkudniowa korekta (to nie krach).
- Niski wolumen na wczesnym etapie wyhamowania spadku.
- Sama obecność SMA20/SMA50 nad ceną (średnie ruchome NIE są twardym oporem horyzontalnym).

1. TWARDE WARUNKI VETO (zwróć "REJECT" i odpowiedni kod veto_rule, jeśli zachodzi którykolwiek):
- BROKEN_MACRO: Wielomiesięczny (3-6M) trend spadkowy (sekwencja makro LH/LL) lub trwałe przełamanie płaskiej/opadającej SMA200 w dół bez oznak budowania bazy.
- NEWS_SHOCK: Pionowa wyprzedaż z dużą luką spadkową (gap down) lub ekstremalnym skokiem wolumenu kapitulacyjnego z zamknięciem na samym minimum bez żadnego śladu wyhamowania.
- OVERHEAD_SUPPLY: Wyraźny, wielokrotnie testowany szczyt cenowy lub strefa dystrybucji z ostatnich 2-3 miesięcy leżąca bezpośrednio nad ceną i wyraźnie PONIŻEJ TP1.
- REJECTION_WICK: Ostatnia świeca ma bardzo długi górny knot (>50% wysokości) z zamknięciem blisko minimum.

2. REGUŁA WATCHLIST (brak VETO, czyli veto_rule = "NONE", ale brak sygnału obrony):
- Jeśli ostatnia świeca jest spadkowa i zamyka się blisko dziennego minimum BEZ wyraźnego dolnego knota ani formacji odwrócenia, NIE dawaj oceny wyższej niż 6/10 i oznacz werdykt jako "WATCHLIST" zamiast "PASS" (chyba że cena dotyka bezpośrednio rosnącej SMA200 z widocznym wyhamowaniem pędu).

3. REGUŁA PASS (brak VETO + widoczna obrona) I KALIBRACJA OCENY (confidence_score):
- Zwróć "PASS", gdy veto_rule == "NONE" oraz na wykresie widać wyhamowanie podaży, dolny knot popytowy, formację odwrócenia lub bezpośredni test silnego klastra wsparcia z reakcją kupujących.
- 7/10 (PASS warunkowy — NIE przechodzi do automatu): brak VETO i widać obronę, ale jest istotna słabość (np. mało wyraźna świeca, bliskość strefy konsolidacji, szarpana struktura korekty).
- 8/10 (PASS egzekucyjny — kwalifikuje się do automatu): czysta makrostruktura (najlepiej rosnąca SMA200), wyraźna obrona wsparcia, brak twardego oporu między ceną a zieloną linią TP1, racjonalny SL pod strukturą.
- 9-10/10 (PASS A+): podręcznikowy setup Mean Reversion — książkowa formacja odwrócenia, wyraźne odrzucenie niższych cen na zwiększonym wolumenie i szeroka, czysta droga do TP1.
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
        veto = normalized.get("veto_rule", "NONE")
        verdict = normalized.get("verdict", "REJECT")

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

        prompt = (
            "Zweryfikuj poniższy setup MEAN REVERSION na załączonym wykresie 1D:\n"
            f"- Ticker: {setup['ticker']} ({setup['name']})\n"
            f"- Cena zamknięcia (T): {setup['close']} {setup['currency']} (Zmiana 1D: {change_pct:+.2f}%)\n"
            f"- Poziom Stop Loss: {setup['sl_price']} (-{sl_pct:.2f}%)\n"
            f"- Poziom TP1 (cel bazowy): {setup['tp1_price']} | Poziom TP2: {setup['tp2_price']}\n"
            f"- Kontekst wyprzedania: RSI(14) = {setup['rsi_val']:.1f} | RVol = {setup['rvol']:.2f}x\n"
            "Sprawdź warunki VETO. Jeśli nie ma VETO, zdecyduj między PASS (widoczna obrona; "
            "7=warunkowy, 8=egzekucyjny, 9-10=podręcznikowy) "
            "a WATCHLIST (świeca spadkowa bez potwierdzenia obrony, maks. 6/10)."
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
