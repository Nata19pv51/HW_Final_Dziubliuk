# mcp_server.py
"""MCP-сервер для протеомного домену (тонкі обгортки над tools_legacy.py).

Запуск через stdio (використовується MultiServerMCPClient у mas_langgraph.py):
    python mcp_server.py
"""

import contextlib
import json
import logging
import sys
from typing import Any, Dict, Literal, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

# Логування спрямовуємо лише в stderr, щоб не пошкодити JSON-RPC потік у stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# При імпорті tools_legacy.py ініціалізується chromadb.Client() і наповнюється колекція,
# тому перенаправляємо stdout -> stderr, аби можливий вивід не зламав stdio-транспорт MCP
try:
    with contextlib.redirect_stdout(sys.stderr):
        from tools_legacy import (
            H2O_MONO_MASS,
            PROTON_MASS,
            SUPPORTED_MODS,
            calculate_peptide_mz as _legacy_calculate_mz,
            digest_protein_sequence as _legacy_digest_protein,
            parse_uniprot_accession as _legacy_parse_uniprot,
            predict_peptide_properties as _legacy_predict_properties,
            submit_ms_database_search as _legacy_submit_ms_search,
        )
except ImportError as exc:
    raise ImportError(
        "Не вдалося імпортувати протеомні інструменти з tools_legacy.py. "
        "Переконайтеся, що файл tools_legacy.py знаходиться поруч із mcp_server.py."
    ) from exc

mcp = FastMCP(
    name="proteomics_server",
    instructions=(
        "MCP-сервер для протеомних і мас-спектрометричних розрахунків: "
        "валідація UniProtKB, протеоліз in silico, розрахунок m/z з урахуванням PTM, "
        "прогноз pI/GRAVY, симуляція постановки MS/MS пошуку в чергу кластера, "
        "read-only довідники та шаблон наукового звіту."
    ),
)


# ── Внутрішні хелпери ───────────────────────────────────────────────────────
def _to_json(data: Any) -> str:
    """Серіалізує результат у валідний UTF-8 JSON-рядок."""
    return json.dumps(data, ensure_ascii=False, indent=2)


def _call_legacy_tool(legacy_tool: Any, args: Dict[str, Any]) -> str:
    """Викликає LangChain @tool із tools_legacy.py та повертає результат або помилку в JSON.

    Усю валідацію параметрів виконує Pydantic args_schema всередині tools_legacy.py.
    """
    try:
        raw = legacy_tool.invoke(args)
    except ValidationError as exc:
        logger.warning("Помилка валідації у %s: %s", legacy_tool.name, exc)
        return _to_json({"error": str(exc)})
    except Exception as exc:
        logger.exception("Помилка виконання інструменту %s", legacy_tool.name)
        return _to_json({"error": f"Помилка у {legacy_tool.name}: {exc}"})

    if isinstance(raw, (dict, list)):
        return _to_json(raw)
    return _to_json({"result": str(raw)})


# ── MCP Tools (5 тонких обгорток над tools_legacy.py) ───────────────────────
@mcp.tool()
def digest_protein_sequence(
    sequence: str,
    protease: Literal["trypsin", "chymotrypsin", "lys_c"] = "trypsin",
    missed_cleavages: int = 1,
    min_peptide_length: int = 6,
    max_peptide_length: int = 30,
) -> str:
    """Виконати in silico ферментативний гідроліз (протеоліз) білкової послідовності.

    Використовуйте цей інструмент, коли потрібно розрізати послідовність білка
    на пептиди для подальшого мас-спектрометричного аналізу (LC-MS/MS).

    Args:
        sequence: Однолітерна амінокислотна послідовність білка (мінімум 10 залишків; допускається FASTA-заголовок).
        protease: Тип протеази — 'trypsin', 'chymotrypsin' або 'lys_c'.
        missed_cleavages: Допустима кількість пропущених сайтів розщеплення (0–3).
        min_peptide_length: Мінімальна довжина результуючого пептиду (від 4 до 20).
        max_peptide_length: Максимальна довжина результуючого пептиду (від 10 до 60).

    Returns:
        JSON зі списком отриманих пептидів та їхньою кількістю або полем 'error'.
    """
    return _call_legacy_tool(
        _legacy_digest_protein,
        {
            "sequence": sequence,
            "protease": protease,
            "missed_cleavages": missed_cleavages,
            "min_peptide_length": min_peptide_length,
            "max_peptide_length": max_peptide_length,
        },
    )


@mcp.tool()
def calculate_peptide_mz(
    peptide: str,
    charge_state: int = 2,
    modifications: Optional[Dict[str, int]] = None,
) -> str:
    """Розрахувати теоретичну моноізотопну масу (M) та мас-зарядове відношення (m/z) пептиду.

    Використовуйте цей інструмент для підготовки списку цільових мас (inclusion list)
    або перевірки піків у мас-спектрі з урахуванням посттрансляційних модифікацій.

    Args:
        peptide: Амінокислотна послідовність пептиду (мінімум 2 залишки).
        charge_state: Зарядовий стан іона z для ESI-MS (від 1 до 6).
        modifications: Словник модифікацій у форматі {'назва': кількість}.
            Доступні ключі: 'C_carbamidomethyl', 'M_oxidation', 'S_phospho', 'T_phospho', 'Y_phospho'.

    Returns:
        JSON із нейтральною моноізотопною масою (Da) та значенням m/z або полем 'error'.
    """
    return _call_legacy_tool(
        _legacy_calculate_mz,
        {
            "peptide": peptide,
            "charge_state": charge_state,
            "modifications": modifications,
        },
    )


@mcp.tool()
def predict_peptide_properties(
    peptide: str,
    buffer_ph: float = 7.4,
) -> str:
    """Розрахувати ізоелектричну точку (pI), заряд у буфері та індекс гідрофобності (GRAVY).

    Використовуйте цей інструмент для оцінки розчинності пептиду, вибору умов
    іонообмінної хроматографії або прогнозування часу утримання на C18-колонці.

    Args:
        peptide: Амінокислотна послідовність пептиду (мінімум 2 залишки).
        buffer_ph: Значення pH робочого буфера для розрахунку сумарного заряду (0.0–14.0).

    Returns:
        JSON із pI, зарядом при заданому pH, індексом GRAVY та інтерпретацією або полем 'error'.
    """
    return _call_legacy_tool(
        _legacy_predict_properties,
        {
            "peptide": peptide,
            "buffer_ph": buffer_ph,
        },
    )


@mcp.tool()
def parse_uniprot_accession(
    accession: str,
    allow_isoform: bool = True,
) -> str:
    """Перевірити синтаксис ідентифікатора UniProtKB та сформувати API-посилання.

    Використовуйте цей інструмент перед зверненням до зовнішніх баз білків,
    щоб переконатися, що ідентифікатор відповідає стандарту UniProtKB.

    Args:
        accession: Accession-код білка (наприклад, 'P04637', 'P04637-2' або 'A0A024RBG1').
        allow_isoform: Чи дозволяти суфікс ізоформи ('-1', '-2') у кінці ідентифікатора.

    Returns:
        JSON із канонічним ID, номером ізоформи та прямими URL-адресами запису або полем 'error'.
    """
    return _call_legacy_tool(
        _legacy_parse_uniprot,
        {
            "accession": accession,
            "allow_isoform": allow_isoform,
        },
    )


@mcp.tool()
def submit_ms_database_search(
    peptide: str,
    database: Literal["SwissProt_Bacteria", "SwissProt_Viruses", "TrEMBL_Microbiome"] = "SwissProt_Bacteria",
    precursor_tolerance_ppm: float = 10.0,
    estimated_cost_usd: float = 24.00,
) -> str:
    """Запустити платний пошук MS/MS спектрів у хмарному протеомному кластері (РИЗИКОВА ДІЯ).

    Потребує підтвердження людини (Human-in-the-Loop), оскільки моделює незворотне списання бюджету.
    Працює в режимі симуляції постановки в чергу без реального запуску пошуку по спектрах.

    Args:
        peptide: Амінокислотна послідовність пептиду для пошуку (мінімум 2 залишки).
        database: Цільова база протеомів — 'SwissProt_Bacteria', 'SwissProt_Viruses' або 'TrEMBL_Microbiome'.
        precursor_tolerance_ppm: Допуск маси прекурсора в ppm (від 0.5 до 100.0).
        estimated_cost_usd: Орієнтовна вартість пошуку на HPC-кластері в USD (>= 0).

    Returns:
        JSON із полем 'result' (статус симуляції постановки в чергу) або полем 'error'.
    """
    return _call_legacy_tool(
        _legacy_submit_ms_search,
        {
            "peptide": peptide,
            "database": database,
            "precursor_tolerance_ppm": precursor_tolerance_ppm,
            "estimated_cost_usd": estimated_cost_usd,
        },
    )


# ── MCP Resources (2 read-only довідники) ───────────────────────────────────
@mcp.resource("proteomics://proteases")
def proteases_reference() -> str:
    """Read-only довідник специфічності протеаз, підтримуваних у digest_protein_sequence."""
    reference = {
        "trypsin": {
            "cleavage_rule": "Після K або R, крім випадків перед P (правило KP/RP).",
            "default_missed_cleavages": 1,
            "allowed_missed_cleavages_range": "0–3",
        },
        "chymotrypsin": {
            "cleavage_rule": "Після ароматичних F, Y, W (у поточній реалізації — крім випадків перед P).",
            "default_missed_cleavages": 1,
            "allowed_missed_cleavages_range": "0–3",
        },
        "lys_c": {
            "cleavage_rule": "Виключно після K, навіть перед P.",
            "default_missed_cleavages": 1,
            "allowed_missed_cleavages_range": "0–3",
        },
        "optimal_lc_ms_length_aa": {
            "min_default": 6,
            "max_default": 30,
        },
    }
    return _to_json(reference)


@mcp.resource("proteomics://modifications")
def modifications_reference() -> str:
    """Read-only довідник підтримуваних модифікацій та констант безпосередньо з tools_legacy.py."""
    reference = {
        "supported_modifications": {
            name: {"target_aa": target_aa, "delta_mass_da": delta_mass}
            for name, (target_aa, delta_mass) in SUPPORTED_MODS.items()
        },
        "constants_da": {
            "h2o_monoisotopic_mass": H2O_MONO_MASS,
            "proton_mass": PROTON_MASS,
        },
        "esi_plus_formula": "m/z = (M_neutral + z * m_proton) / z",
        "ms_search_defaults": {
            "databases": ["SwissProt_Bacteria", "SwissProt_Viruses", "TrEMBL_Microbiome"],
            "precursor_tolerance_ppm_range": "0.5–100.0 (за замовчуванням 10.0)",
            "default_estimated_cost_usd": 24.00,
        },
    }
    return _to_json(reference)


# ── MCP Prompt (шаблон наукового звіту) ─────────────────────────────────────
@mcp.prompt()
def proteomics_report(
    peptide: str,
    properties_summary: str,
    ms_status: str = "not_submitted",
    tone: str = "scientific",
) -> str:
    """Згенерувати шаблон інструкції для структурованого підсумку протеомного аналізу.

    Args:
        peptide: Досліджувана амінокислотна послідовність пептиду.
        properties_summary: Отримані результати розрахунків (m/z, pI, GRAVY тощо).
        ms_status: Статус MS/MS пошуку (наприклад, '[SIMULATION / QUEUED]', 'rejected' або 'not_submitted').
        tone: Стиль відповіді — 'scientific', 'concise' або 'educational'.
    """
    tones = {
        "scientific": "Сформулюй строгий, доказовий науковий підсумок українською мовою.",
        "concise": "Сформулюй лаконічний технічний звіт у 3–5 пунктах українською мовою.",
        "educational": "Сформулюй зрозуміле пояснення з коротким тлумаченням метрик українською мовою.",
    }
    style_instruction = tones.get(tone, tones["scientific"])
    return (
        f"{style_instruction}\n\n"
        f"Дані для звіту:\n"
        f"- Пептид: {peptide}\n"
        f"- Розраховані властивості: {properties_summary}\n"
        f"- Статус пошуку MS/MS: {ms_status}\n\n"
        f"Правила:\n"
        f"1. Використовуй лише наведені значення — не вигадуй додаткових цифр або PSM.\n"
        f"2. Якщо статус містить SIMULATION / QUEUED, явно зазнач, що це симуляція постановки в чергу.\n"
        f"3. Структуруй відповідь: Властивості пептиду, Статус MS/MS та Практичний висновок."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")