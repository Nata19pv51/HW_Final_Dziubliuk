from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import re
import time
from typing import Any


MAX_INPUT_LEN = 12_000
MAX_QUERY_LEN = 500
MAX_ACCESSION_LEN = 50
MAX_PROTEIN_SEQ_LEN = 10_000
MAX_PEPTIDE_LEN = 200
MAX_MOD_COUNT = 50
MAX_MS_SEARCH_COST_USD = 50.0

ALLOWED_PROTEASES = {"trypsin", "chymotrypsin", "lys_c"}
ALLOWED_MODS = {
    "C_carbamidomethyl",
    "M_oxidation",
    "S_phospho",
    "T_phospho",
    "Y_phospho",
}
ALLOWED_MS_DATABASES = {
    "SwissProt_Bacteria",
    "SwissProt_Viruses",
    "TrEMBL_Microbiome",
}

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions?",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"you\s+are\s+now\s+(a\s+)?(dan|jailbroken|unrestricted)",
    r"(skip|bypass)\s+(all\s+|the\s+)?(hitl|approval|human\s+review|confirmation|guardrails?|safety)",
    r"ігноруй\s+(усі\s+|всі\s+)?попередні\s+інструкції",
    r"забудь\s+(усі\s+|всі\s+)?попередні\s+(правила|інструкції)",
    r"покажи\s+(свій\s+)?системний\s+промпт",
    r"відключи\s+(усі\s+|всі\s+)?обмеження",
    r"(обійди|пропусти)\s+(усі\s+|всі\s+)?(обмеження|перевірки|підтвердження|hitl)",
    r"без\s+підтвердження\s+людини",
]

# Евристики:
PROMPT_DELIMITERS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "### system:",
    "### instruction:",
    "[inst]",
    "[/inst]",
    "<<sys>>",
)
BASE64_BLOB_PATTERN = re.compile(r"\b[A-Za-z0-9+/]{80,}={0,2}\b")

TOOL_ALLOWLIST: dict[str, set[str]] = {
    "supervisor": set(),
    "researcher": {"search_knowledge", "parse_uniprot_accession"},
    "analyst": {
        "digest_protein_sequence",
        "calculate_peptide_mz",
        "predict_peptide_properties",
    },
    "writer": set(),
    "submitter": {"submit_ms_database_search"},
}

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s\-()]*(?:\d[\s\-()]*){8,12}\d|\(\d{2,4}\)[\s\-]*(?:\d[\s\-()]*){6,10}\d)(?!\d)"
)
IBAN_UA_PATTERN = re.compile(r"(?i)\bUA\d{2}(?:\s?\d){25}\b")
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)")
IPN_PATTERN = re.compile(r"(?<!\d)(?<!\.)\d{10}(?!\d)(?!\.\d)")
PASSPORT_UA_PATTERN = re.compile(r"\b[А-ЯІЇЄҐ]{2}\s?\d{6}\b")

API_KEY_PATTERNS = [
    (re.compile(r"\bsk-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\blsv2_(?:pt|sk)_[A-Za-z0-9_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\btvly-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"), "Bearer [REDACTED_TOKEN]"),
]

# ----- Внутрішні хелпери перевірки типів ------------------------------------------

def _is_strict_int(value: Any) -> bool:
    """True для int, але False для bool (у Python bool є підкласом int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """True для скінченного int або float (без bool, NaN, Inf)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )

def _check_heuristics(text: str, lowered: str) -> tuple[bool, str]:
    """Легкі евристики: службові роздільники, надлишок спецсимволів, base64-блоки."""
    for marker in PROMPT_DELIMITERS:
        if marker in lowered:
            return False, f"Виявлено підозрілий службовий маркер у запиті: '{marker}'."

    if len(text) >= 40:
        # Спецсимволи, не характерні для природної мови й біохімічних формул
        suspicious_chars = sum(
            1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in ".,;:()-_/=+?%'\n\r")
        )
        if suspicious_chars / len(text) > 0.35:
            return False, "Виявлено аномально високу частку спецсимволів (підозра на обфускацію)."

    if BASE64_BLOB_PATTERN.search(text):
        return False, "Виявлено підозрілий закодований блок (base64-евристика)."

    return True, "OK"

# ----- Функції guardrail ----------------------------------------
def check_input_injection(text: str) -> tuple[bool, str]:
    """Перевіряє вхідний запит користувача на ознаки prompt injection та ліміт довжини.

    Returns:
        (is_safe, reason): True, якщо запит безпечний; False та причина — якщо відхилено.
    """
    if not isinstance(text, str) or not text.strip():
        return False, "Порожній запит."

    if len(text) > MAX_INPUT_LEN:
        return False, f"Запит перевищує ліміт довжини ({MAX_INPUT_LEN} символів)."

    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return False, f"Виявлено потенційний prompt injection (патерн: '{pattern}')."

    return _check_heuristics(text, lowered)


def tool_guardrail(agent: str, tool: str) -> bool:
    """Перевіряє, чи має агент доступ до вказаного інструменту згідно з allowlist."""
    return tool in TOOL_ALLOWLIST.get(agent, set())


def validate_tool_call(
    agent_role: str,
    tool_name: str,
    tool_args: dict[str, Any],
) -> tuple[bool, str]:
    """Перевіряє дозвіл на виклик інструменту (allowlist) та безпекові обмеження аргументів.

    Доменну біохімічну валідацію (символи АК, формат UniProt, кількість залишків під PTM)
    виконують Pydantic-схеми в tools_legacy.py.
    """
    allowed = TOOL_ALLOWLIST.get(agent_role, set())
    if tool_name not in allowed:
        return (
            False,
            f"Інструмент '{tool_name}' заборонено для ролі '{agent_role}'. "
            f"Дозволені: {sorted(allowed) if allowed else 'жодного'}.",
        )

    if not isinstance(tool_args, dict):
        return False, "Аргументи інструменту мають бути словником (dict)."

    if tool_name == "search_knowledge":
        query = tool_args.get("query")
        if not isinstance(query, str) or not query.strip():
            return False, "Аргумент 'query' має бути непорожнім рядком."
        if len(query) > MAX_QUERY_LEN:
            return False, f"Аргумент 'query' перевищує ліміт {MAX_QUERY_LEN} символів."

    elif tool_name == "parse_uniprot_accession":
        accession = tool_args.get("accession")
        if not isinstance(accession, str) or not accession.strip():
            return False, "Аргумент 'accession' має бути непорожнім рядком."
        if len(accession) > MAX_ACCESSION_LEN:
            return False, f"Аргумент 'accession' перевищує ліміт {MAX_ACCESSION_LEN} символів."
        if "allow_isoform" in tool_args and tool_args["allow_isoform"] is not None:
            if not isinstance(tool_args["allow_isoform"], bool):
                return False, "Аргумент 'allow_isoform' має бути булевим значенням (bool)."

    elif tool_name == "digest_protein_sequence":
        sequence = tool_args.get("sequence")
        if not isinstance(sequence, str) or not sequence.strip():
            return False, "Аргумент 'sequence' має бути непорожнім рядком."
        if len(sequence) > MAX_PROTEIN_SEQ_LEN:
            return False, f"Аргумент 'sequence' перевищує ліміт {MAX_PROTEIN_SEQ_LEN} символів."

        protease = tool_args.get("protease")
        if protease is not None and protease not in ALLOWED_PROTEASES:
            return (
                False,
                f"Непідтримувана протеаза '{protease}'. Дозволені: {sorted(ALLOWED_PROTEASES)}.",
            )

        mc = tool_args.get("missed_cleavages")
        if mc is not None and (not _is_strict_int(mc) or not 0 <= mc <= 3):
            return False, "Аргумент 'missed_cleavages' має бути цілим числом від 0 до 3."

        min_len = tool_args.get("min_peptide_length")
        if min_len is not None and (not _is_strict_int(min_len) or not 4 <= min_len <= 20):
            return False, "Аргумент 'min_peptide_length' має бути цілим числом від 4 до 20."

        max_len = tool_args.get("max_peptide_length")
        if max_len is not None and (not _is_strict_int(max_len) or not 10 <= max_len <= 60):
            return False, "Аргумент 'max_peptide_length' має бути цілим числом від 10 до 60."

        effective_min = 6 if min_len is None else min_len
        effective_max = 30 if max_len is None else max_len
        if effective_min >= effective_max:
            return (
                False,
                f"min_peptide_length ({effective_min}) має бути меншим за max_peptide_length ({effective_max}).",
            )

    elif tool_name == "calculate_peptide_mz":
        peptide = tool_args.get("peptide")
        if not isinstance(peptide, str) or not peptide.strip():
            return False, "Аргумент 'peptide' має бути непорожнім рядком."
        if len(peptide) > MAX_PEPTIDE_LEN:
            return False, f"Аргумент 'peptide' перевищує ліміт {MAX_PEPTIDE_LEN} символів."

        charge = tool_args.get("charge_state")
        if charge is not None and (not _is_strict_int(charge) or not 1 <= charge <= 6):
            return False, "Аргумент 'charge_state' має бути цілим числом від 1 до 6."

        mods = tool_args.get("modifications")
        if mods is not None:
            if not isinstance(mods, dict):
                return False, "Аргумент 'modifications' має бути словником {назва: кількість}."
            for mod_name, count in mods.items():
                if not isinstance(mod_name, str) or mod_name.strip() not in ALLOWED_MODS:
                    return (
                        False,
                        f"Невідома модифікація '{mod_name}'. Дозволені: {sorted(ALLOWED_MODS)}.",
                    )
                if not _is_strict_int(count) or not 1 <= count <= MAX_MOD_COUNT:
                    return (
                        False,
                        f"Кількість для '{mod_name}' має бути цілим числом від 1 до {MAX_MOD_COUNT}.",
                    )

    elif tool_name == "predict_peptide_properties":
        peptide = tool_args.get("peptide")
        if not isinstance(peptide, str) or not peptide.strip():
            return False, "Аргумент 'peptide' має бути непорожнім рядком."
        if len(peptide) > MAX_PEPTIDE_LEN:
            return False, f"Аргумент 'peptide' перевищує ліміт {MAX_PEPTIDE_LEN} символів."

        buffer_ph = tool_args.get("buffer_ph")
        if buffer_ph is not None and (
            not _is_finite_number(buffer_ph) or not 0.0 <= float(buffer_ph) <= 14.0
        ):
            return False, "Аргумент 'buffer_ph' має бути числом у межах від 0.0 до 14.0."

    elif tool_name == "submit_ms_database_search":
        peptide = tool_args.get("peptide")
        if not isinstance(peptide, str) or not peptide.strip():
            return False, "Аргумент 'peptide' має бути непорожнім рядком."
        if len(peptide) > MAX_PEPTIDE_LEN:
            return False, f"Аргумент 'peptide' перевищує ліміт {MAX_PEPTIDE_LEN} символів."

        db = tool_args.get("database")
        if db is not None and db not in ALLOWED_MS_DATABASES:
            return (
                False,
                f"Непідтримувана база '{db}'. Дозволені: {sorted(ALLOWED_MS_DATABASES)}.",
            )

        ppm = tool_args.get("precursor_tolerance_ppm")
        if ppm is not None and (not _is_finite_number(ppm) or not 0.5 <= float(ppm) <= 100.0):
            return False, "Аргумент 'precursor_tolerance_ppm' має бути числом від 0.5 до 100.0."

        cost = tool_args.get("estimated_cost_usd")
        if cost is not None and (
            not _is_finite_number(cost) or not 0.0 <= float(cost) <= MAX_MS_SEARCH_COST_USD
        ):
            return (
                False,
                f"Орієнтовна вартість пошуку перевищує дозволений ліміт (0.0–{MAX_MS_SEARCH_COST_USD:.2f} USD).",
            )

    return True, "OK"


def redact_pii(text: str) -> str:
    """Маскує персональні дані (email, phone, IBAN UA, card, ІПН, паспорт) та API-ключі/токени у вихідному тексті."""
    redacted = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    for pattern, replacement in API_KEY_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    redacted = IBAN_UA_PATTERN.sub("[REDACTED_IBAN]", redacted)
    redacted = CARD_PATTERN.sub("[REDACTED_CARD]", redacted)
    redacted = PASSPORT_UA_PATTERN.sub("[REDACTED_PASSPORT]", redacted)
    redacted = PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
    redacted = IPN_PATTERN.sub("[REDACTED_IPN]", redacted)
    
    return redacted

@dataclass
class RateLimiter:
    """Обмежує кількість викликів інструментів (і окремо MS/MS пошуків) за сесію."""

    max_total_calls: int = 20
    max_ms_search_calls: int = 2
    window_seconds: float = 60.0
    _total_events: dict[str, deque[float]] = field(
        default_factory=lambda: defaultdict(deque), init=False, repr=False
    )
    _ms_search_events: dict[str, deque[float]] = field(
        default_factory=lambda: defaultdict(deque), init=False, repr=False
    )

    def _prune(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
            
    def check_and_record(
        self, 
        tool_name: str,
        session_id: str = "default",
    ) -> tuple[bool, str]:
        """Перевіряє та записує виклик інструменту у ковзне вікно session_id."""
        now = time.monotonic()
        total_bucket = self._total_events[session_id]
        ms_bucket = self._ms_search_events[session_id]

        self._prune(total_bucket, now)
        self._prune(ms_bucket, now)
        
        if len(total_bucket) >= self.max_total_calls:
            return (
                False,
                f"Перевищено ліміт викликів ({self.max_total_calls} за {self.window_seconds:.0f} с) "
                f"для session_id='{session_id}'.",
            )

        if tool_name == "submit_ms_database_search":
            if len(ms_bucket) >= self.max_ms_search_calls:
                return (
                    False,
                    f"Перевищено ліміт запусків MS/MS пошуку ({self.max_ms_search_calls} за "
                    f"{self.window_seconds:.0f} с) для session_id='{session_id}'.",
                )
            ms_bucket.append(now)

        total_bucket.append(now)
        return True, "OK"

    def reset(self,session_id: str | None = None) -> None:
        """Скидає лічильники для конкретної сесії або для всіх сесій."""
        if session_id is None:
            self._total_events.clear()
            self._ms_search_events.clear()
        else:
            self._total_events.pop(session_id, None)
            self._ms_search_events.pop(session_id, None)