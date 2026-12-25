# mas_crewai.py
"""Протеомний MAS на базі CrewAI + MCPServerStdio + Ollama (gemma4:e2b)."""

import logging
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task
from crewai.mcp import MCPServerStdio
from crewai.tools import tool
from crewai.mcp.filters import create_static_tool_filter
from dotenv import load_dotenv

from guardrails import (
    RateLimiter,
    check_input_injection,
    redact_pii,
    validate_tool_call,
)
from tools_legacy import search_knowledge

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_RATE_LIMITER = RateLimiter(max_total_calls=30, max_ms_search_calls=3)

DEMO_QUERIES: list[dict[str, str]] = [
    {
        "id": "demo_1_rag_uniprot",
        "title": "ДЕМО 1: RAG + валідація UniProt ID",
        "query": (
            "1) Коротко поясни правило розщеплення трипсином (KP/RP) та рекомендований missed_cleavages.\n"
            "2) Перевір валідність ідентифікатора UniProtKB P04637-2."
        ),
    },
    {
        "id": "demo_2_digestion_mz",
        "title": "ДЕМО 2: Трипсиноліз + розрахунок m/z, pI та GRAVY",
        "query": (
            "1) Виконай трипсиноліз послідовності MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFK із missed_cleavages=0.\n"
            "2) Для пептиду AAVEEGIVLGGGCALLR розрахуй m/z при заряді +2 з модифікацією C_carbamidomethyl=1, "
            "а також pI та GRAVY при buffer_ph=7.4."
        ),
    },
    {
        "id": "demo_3_full_hitl",
        "title": "ДЕМО 3: Повний цикл + HITL MS/MS пошук",
        "query": (
            "1) Перевір UniProtKB P04637-2 та розрахуй pI і GRAVY для AAVEEGIVLGGGCALLR при buffer_ph=7.4.\n"
            "2) Постав пептид AAVEEGIVLGGGCALLR у чергу платного MS/MS пошуку в базі "
            "SwissProt_Bacteria (tolerance=5.0 ppm, estimated_cost_usd=24.0)."
        ),
    },
]


@tool("search_knowledge")
def crew_search_knowledge(query: str) -> str:
    """Шукає довідкову інформацію з протеоміки у локальній базі знань ChromaDB."""
    ok, reason = validate_tool_call("researcher", "search_knowledge", {"query": query})
    if not ok:
        return f"[guardrail:tool] Доступ заборонено: {reason}"
    rl_ok, rl_msg = _RATE_LIMITER.check_and_record("search_knowledge")
    if not rl_ok:
        return f"[guardrail:rate_limit] {rl_msg}"
    return str(search_knowledge.invoke({"query": query}))


def _extract_ms_search_params(query: str) -> dict[str, Any] | None:
    """Детермінований парсер параметрів MS/MS пошуку для HITL-етапу."""
    low = query.lower()
    if "ms/ms" not in low and "swissprot" not in low and "trembl" not in low:
        return None
    pep_match = re.search(r"\b([ACDEFGHIKLMNPQRSTVWY]{6,})\b", query)
    db_match = re.search(r"(SwissProt_Bacteria|SwissProt_Viruses|TrEMBL_Microbiome)", query)
    tol_match = re.search(r"tolerance\s*=\s*([0-9.]+)", query, re.IGNORECASE)
    cost_match = re.search(r"estimated_cost_usd\s*=\s*([0-9.]+)", query, re.IGNORECASE)
    if not pep_match or not db_match:
        return None
    return {
        "peptide": pep_match.group(1),
        "database": db_match.group(1),
        "precursor_tolerance_ppm": float(tol_match.group(1)) if tol_match else 5.0,
        "estimated_cost_usd": float(cost_match.group(1)) if cost_match else 20.0,
    }


def _build_mcp_server(allowed_tools: list[str]) -> MCPServerStdio:
    """Створює MCPServerStdio лише з дозволеними для ролі інструментами."""
    return MCPServerStdio(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
        env=dict(os.environ),
        tool_filter=create_static_tool_filter(allowed_tool_names=allowed_tools),
    )


def run_crewai_proteomics(
    query: str,
    run_id: str = "single",
    auto_decision: str | None = None,
) -> dict[str, Any]:
    """Запускає протеомний пайплайн Researcher -> Analyst -> Writer у CrewAI."""
    is_safe, reason = check_input_injection(query)
    if not is_safe:
        return {"run_id": run_id, "status": "blocked", "reason": reason}

    llm = LLM(
        model="ollama/gemma4:e2b",
        base_url="http://127.0.0.1:11434",
        temperature=0.1,
    )

    researcher_mcp = _build_mcp_server(["parse_uniprot_accession"])
    analyst_mcp = _build_mcp_server(
        ["digest_protein_sequence", "calculate_peptide_mz", "predict_peptide_properties"]
    )
    
    researcher = Agent(
        role="Researcher",
        goal="Зібрати довідкові правила протеоміки через RAG і перевірити валідність UniProtKB ID.",
        backstory=(
            "Ти біоінформатик-дослідник. Для теорії використовуй search_knowledge, "
            "а для перевірки ідентифікаторів — доступний MCP-інструмент для валідації UniProtKB ID. "
            "Не запускай платні MS/MS пошуки."
        ),
        tools=[crew_search_knowledge],
        mcps=[researcher_mcp],
        llm=llm,
        verbose=True,
    )

    analyst = Agent(
        role="Analyst",
        goal="Виконати точні in silico розрахунки протеолізу, m/z, pI та GRAVY через MCP-інструменти.",
        backstory=(
            "Ти протеомний аналітик. Для обчислень використовуй digest_protein_sequence, "
            "calculate_peptide_mz та predict_peptide_properties. Якщо в запиті немає послідовності, "
            "чітко зафіксуй це й не вигадуй числа."
        ),
        mcps=[analyst_mcp],
        llm=llm,
        max_iter=2,
        max_execution_time=180,
        verbose=True,
    )

    writer = Agent(
        role="Writer",
        goal="Оформити структурований науковий звіт українською мовою без LaTeX-розмітки.",
        backstory=(
            "Ти технічний письменник. Формуєш звіт із розділами: "
            "1) Короткий підсумок, 2) Довідкові дані та UniProt, "
            "3) Результати розрахунків, 4) Обмеження / зауваження."
        ),
        tools=[],
        llm=llm,
        verbose=True,
    )

    task_research = Task(
        description=(
            f"Опрацюй довідкову та валідаційну частину запиту:\n{query}\n"
            "Якщо є UniProtKB ID — перевір через доступний інструмент перевірки UniProtKB ID. "
            "Якщо потрібні правила/теорія — використай search_knowledge."
        ),
        expected_output="Структуровані довідкові факти та результати валідації UniProt ID.",
        agent=researcher,
    )

    task_analysis = Task(
        description=(
            f"Виконай лише обчислювальну частину запиту:\n{query}\n"
            "Поверни точні числові значення з інструментів без пропусків."
        ),
        expected_output="Результати протеолізу, m/z, pI, GRAVY або повідомлення про відсутність послідовності.",
        agent=analyst,
        context=[task_research],
    )

    task_write = Task(
        description=(
            "Склади фінальний науковий звіт українською мовою на основі результатів Researcher і Analyst. "
            "Пиши формули звичайним текстом без LaTeX ($...$)."
        ),
        expected_output="Готовий Markdown-звіт українською мовою.",
        agent=writer,
        context=[task_research, task_analysis],
    )

    crew = Crew(
        agents=[researcher, analyst, writer],
        tasks=[task_research, task_analysis, task_write],
        process=Process.sequential,
        verbose=True,
        output_log_file=str(RESULTS_DIR / f"crewai_log_{run_id}.txt"),
    )

    t0 = time.perf_counter()
    result = crew.kickoff()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    safe_report = redact_pii(str(result))

    # HITL-підтвердження перед платним MS/MS пошуком (симуляція, як у mas_langgraph.py)
    hitl_status = "not_needed"
    ms_params = _extract_ms_search_params(query)
    if ms_params:
        ok, reason = validate_tool_call("submitter", "submit_ms_database_search", ms_params)
        if not ok:
            hitl_status = f"blocked: {reason}"
        else:
            print("\n--- Підтвердити платний MS/MS пошук (CrewAI HITL)? ---")
            print(json.dumps(ms_params, ensure_ascii=False, indent=2))
            if auto_decision is not None:
                answer = auto_decision
                print(f"[auto_decision] {answer}")
            else:
                answer = input("Підтвердити запуск MS/MS пошуку? (yes/no): ")

            if answer.strip().lower() in {"yes", "y", "так", "true"}:
                hitl_status = "approved_queued_simulation"
            else:
                hitl_status = "rejected_by_user"

    token_usage = getattr(result, "token_usage", None)
    metrics = {
        "run_id": run_id,
        "status": "completed",
        "elapsed_sec": elapsed_sec,
        "token_usage": str(token_usage) if token_usage else None,
        "hitl_status": hitl_status,
        "report_preview": safe_report[:800],
    }

    print(f"\n[CrewAI:{run_id}] Час виконання: {elapsed_sec} с | HITL: {hitl_status}")
    if token_usage:
        print(f"[CrewAI:{run_id}] Token usage: {token_usage}")

    return metrics


def run_demo() -> None:
    """Проганяє ті самі 3 демо-запити, що й mas_langgraph.py demo."""
    all_metrics: list[dict[str, Any]] = []
    out_path = RESULTS_DIR / "crewai_metrics.json"

    for item in DEMO_QUERIES:
        print("\n" + "=" * 70)
        print(item["title"])
        print("=" * 70)

        t0 = time.perf_counter()
        try:
            m = run_crewai_proteomics(item["query"], run_id=item["id"])
        except Exception as e:
            elapsed = round(time.perf_counter() - t0, 2)
            print(f"[ERROR] {item['id']} failed after {elapsed}s: {e}")
            m = {
                "run_id": item["id"],
                "status": "error",
                "elapsed_sec": elapsed,
                "token_usage": "",
                "hitl_status": "not_run",
                "error": str(e),
                "report_preview": "",
            }

        all_metrics.append(m)
        out_path.write_text(
            json.dumps(all_metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Проміжні метрики оновлено: {out_path}")

    print(f"\nМетрики CrewAI збережено: {out_path}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        run_crewai_proteomics(DEMO_QUERIES[2]["query"], run_id="single_demo_3")