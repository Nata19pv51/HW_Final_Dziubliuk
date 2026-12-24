# mas_nodes.py
"""Вузли мультиагентного графа LangGraph для протеомного аналізу."""

from datetime import datetime
import re
import json
import time
import logging
import asyncio
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from guardrails import RateLimiter, redact_pii, validate_tool_call
from mas_state import (
    AnalystPlan,
    MsSearchPlan,
    ProteomicsState,
    ReplanDecision,
    RouteDecision,
    execute_guarded_tool,
    format_history,
    last_user_message,
)
from tools_legacy import search_knowledge
from trajectory_logger import TrajectoryLogger

logger = logging.getLogger(__name__)

ALLOWED_MS_DATABASES = (
    "SwissProt_Bacteria",
    "SwissProt_Viruses",
    "TrEMBL_Microbiome",
)
_MS_REQUEST_RE = re.compile(
    r"(?:ms\s*/\s*ms|submit_ms_database_search|черг\w*\s+платн\w*|платн\w*\s+ms)",
    re.IGNORECASE,
)
_PEPTIDE_LABEL_RE = re.compile(
    r"(?:пептид\w*|peptide)\s+([ACDEFGHIKLMNPQRSTVWY]{6,})",
    re.IGNORECASE,
)
_PPM_RE = re.compile(
    r"(?:tolerance\s*=\s*|допуск\w*\s*)(\d+(?:[.,]\d+)?)\s*ppm|(\d+(?:[.,]\d+)?)\s*ppm",
    re.IGNORECASE,
)
_COST_RE = re.compile(
    r"(?:estimated_cost_usd\s*=\s*|\$)(\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)

ANALYST_TOOLS_DESC = """
Доступні інструменти (tools):
1. digest_protein_sequence(sequence, protease, missed_cleavages) — in silico розщеплення послідовності білка (trypsin, chymotrypsin, lys_c) на пептиди.
2. calculate_peptide_mz(peptide, charge_state, modifications) — розрахунок нейтральної моноізотопної маси (Da) та m/z пептиду (модифікації: C_carbamidomethyl, M_oxidation, S_phospho, T_phospho, Y_phospho).
3. predict_peptide_properties(peptide, buffer_ph) — розрахунок ізоелектричної точки (pI), заряду при заданому pH та індексу гідрофобності GRAVY.
""".strip()


def _extract_ms_search_fallback(user_query: str) -> dict[str, Any] | None:
    """Детермінований fallback для витягування явної заявки на MS/MS пошук із запиту."""
    if not _MS_REQUEST_RE.search(user_query):
        return None

    peptide_match = _PEPTIDE_LABEL_RE.search(user_query)
    if not peptide_match:
        return None
    peptide = peptide_match.group(1).upper()

    database = "SwissProt_Bacteria"
    query_lower = user_query.lower()
    for db in ALLOWED_MS_DATABASES:
        if db.lower() in query_lower:
            database = db
            break

    ppm = 10.0
    ppm_match = _PPM_RE.search(user_query)
    if ppm_match:
        raw_ppm = ppm_match.group(1) or ppm_match.group(2)
        ppm = float(raw_ppm.replace(",", "."))

    cost = 24.0
    cost_match = _COST_RE.search(user_query)
    if cost_match:
        cost = float(cost_match.group(1).replace(",", "."))

    return {
        "peptide": peptide,
        "database": database,
        "precursor_tolerance_ppm": ppm,
        "estimated_cost_usd": cost,
    }

def _log_step(
    traj_logger: TrajectoryLogger | None,
    agent_name: str,
    node_name: str,
    input_data: str,
    output_data: str,
    started_at: float,
    tool_calls: list[dict[str, Any]] | None = None,
) -> None:
    """Безпечно записує крок у TrajectoryLogger, якщо його передано."""
    if traj_logger is None:
        return
    traj_logger.log_step(
        step_number=len(traj_logger.steps) + 1,
        agent_name=agent_name,
        node_name=node_name,
        input_data=input_data,
        output_data=output_data,
        duration_ms=int((time.monotonic() - started_at) * 1000),
        tool_calls=tool_calls,
    )

async def supervisor_node(
    state: ProteomicsState, 
    llm_router: Any,
    traj_logger: TrajectoryLogger | None = None,
    ) -> dict:
    """Визначає наступного агента (researcher -> analyst -> writer -> FINISH)."""
    t0 = time.monotonic()
    logger.info("[supervisor] Аналізую стан...")

    visited = {getattr(m, "name", None) for m in state["messages"]}
    query = last_user_message(state)
    
    if "writer" in visited:
        logger.info("[supervisor] writer уже відпрацював -> next=FINISH")
        _log_step(traj_logger, "supervisor", "supervisor_node", query, "next=FINISH (writer done)", t0)
        return {"next": "FINISH", "resolved": False}

    if "researcher" in visited and "analyst" in visited:
        logger.info("[supervisor] researcher і analyst уже відпрацювали -> next=writer")
        _log_step(traj_logger, "supervisor", "supervisor_node", query, "next=writer (both done)", t0)
        return {"next": "writer"}

    history = format_history(state)
    prompt = (
        "Ти supervisor-агент протеомної команди: researcher, analyst, writer.\n"
        "- researcher: шукає теорію в базі знань (search_knowledge) і валідує UniProt ID.\n"
        "- analyst: виконує протеоліз in silico, розраховує m/z, pI та GRAVY.\n"
        "- writer: формує фінальний структурований науковий звіт.\n"
        "Обери наступного агента або FINISH.\n\n"
        f"Поточний стан:\n{history}"
    )

    raw_decision = await llm_router.ainvoke(prompt)
    decision = (
        raw_decision
        if isinstance(raw_decision, RouteDecision)
        else RouteDecision.model_validate(raw_decision)
    )
    chosen = decision.next

    # Захист від циклів і передчасного FINISH для невеликої локальної моделі
    if chosen in visited or chosen == "FINISH":
        if "researcher" not in visited:
            chosen = "researcher"
        elif "analyst" not in visited:
            chosen = "analyst"
        else:
            chosen = "writer"
    elif chosen == "writer" and not ("researcher" in visited and "analyst" in visited):
        chosen = "researcher" if "researcher" not in visited else "analyst"

    logger.info("[supervisor] -> next=%s | reasoning=%s", chosen, decision.reasoning)
    _log_step(
        traj_logger,
        "supervisor",
        "supervisor_node",
        query,
        f"next={chosen} | reasoning={decision.reasoning}",
        t0,
    )
    return {"next": chosen, "resolved": False}


async def researcher_node(
    state: ProteomicsState,
    llm: Any,
    mcp_tools: list[Any],
    limiter: RateLimiter,
    traj_logger: TrajectoryLogger | None = None,
) -> dict:
    """Шукає довідкову інформацію (ChromaDB RAG) і валідує UniProtKB ID (MCP)."""
    t0 = time.monotonic()
    query = last_user_message(state)
    logger.info("[researcher] Старт. Запит: %s", query)

    research_tools = [
        search_knowledge,
        *[t for t in mcp_tools if t.name == "parse_uniprot_accession"],
    ]
    tools_by_name = {t.name: t for t in research_tools}
    llm_with_tools = llm.bind_tools(research_tools)
    used_tools: list[dict[str, Any]] = []

    messages: list[BaseMessage] = [
        SystemMessage(
            content=(
                "Ти researcher-агент у галузі протеоміки.\n"
                "Твої інструменти:\n"
                "1) search_knowledge — довідкова база знань ChromaDB (правила KP/RP, missed_cleavages, "
                "GRAVY, pI, PTM, FDR, підготовка зразків).\n"
                "2) parse_uniprot_accession — перевірка синтаксису UniProtKB ID (наприклад, P04637-2).\n"
                "Правила:\n"
                "- Якщо в запиті є теоретичне питання з протеоміки — виклич search_knowledge.\n"
                "- Якщо в запиті є код UniProt — обов'язково перевір його через parse_uniprot_accession.\n"
                "- Спирайся лише на результати інструментів і не вигадуй фактів.\n"
                "- Поверни структурований список знайдених фактів і URL-адрес без фінального звіту."
            )
        ),
        HumanMessage(content=f"Збери довідкові факти та перевір UniProt ID для запиту:\n{query}"),
    ]

    for _ in range(3):
        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        if not isinstance(response, AIMessage) or not response.tool_calls:
            break

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            used_tools.append({"name": tool_name, "args": tool_args})
            logger.info("[researcher] Виклик '%s' з args=%s", tool_name, tool_args)
            result = await execute_guarded_tool(
                "researcher", tool_name, tool_args, tools_by_name, limiter
            )
            messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

    if isinstance(messages[-1], ToolMessage):
        messages.append(await llm.ainvoke(messages))

    final_content = str(messages[-1].content) if messages else "Не вдалося зібрати дані."
    logger.info("[researcher] Завершено (%d символів).", len(final_content))
    _log_step(traj_logger, "researcher", "researcher_node", query, final_content, t0, used_tools)
    return {
        "messages": [
            AIMessage(
                content=f"[researcher] Зібрані факти:\n{final_content}",
                name="researcher",
            )
        ]
    }


async def analyst_node(
    state: ProteomicsState,
    llm: Any,
    mcp_tools: list[Any],
    limiter: RateLimiter,
    traj_logger: TrajectoryLogger | None = None,
    max_steps: int = 5,
    step_timeout_sec: float = 90.0,
) -> dict:
    """Обчислювальний агент на базі Plan-and-Execute з ДЗ2 (MCP + guardrails)."""
    t0 = time.monotonic()
    logger.info("[analyst] Старт Plan-and-Execute (planner -> executor -> replanner)...")
    history = format_history(state)
    user_msg = last_user_message(state)
    
    analyst_tools = [
        t
        for t in mcp_tools
        if t.name
        in {
            "digest_protein_sequence",
            "calculate_peptide_mz",
            "predict_peptide_properties",
        }
    ]
    tools_by_name = {t.name: t for t in analyst_tools}
    planner_llm = llm.with_structured_output(AnalystPlan, method="json_schema")
    replanner_llm = llm.with_structured_output(ReplanDecision, method="json_schema")
    executor_llm = llm.bind_tools(analyst_tools)

    used_tools: list[dict[str, Any]] = []

    # ---- Planner -------------------------------------------------------
    planner_prompt = (
        "Ти — точний біоінформатик-планувальник. Склади МІНІМАЛЬНИЙ план виконання ОБЧИСЛЮВАЛЬНОЇ частини запиту.\n"
        f"Запит: {user_msg}\n\n"
        f"{ANALYST_TOOLS_DESC}\n\n"
        "СУВОРІ ПРАВИЛА ПЛАНУВАННЯ:\n"
        "1. Включай у план ТІЛЬКИ обчислювальні кроки (трипсиноліз, m/z, pI, GRAVY), які прямо вимагаються в запиті.\n"
        "2. НЕ плануй parse_uniprot_accession, search_knowledge або submit_ms_database_search — їх виконують інші агенти.\n"
        "3. digest_protein_sequence НЕ викликай, якщо послідовність пептиду вже задана в запиті.\n"
        "4. Якщо в запиті НЕМАЄ жодної амінокислотної послідовності чи пептиду — створи 1 крок: "
        "'Повідомити, що послідовність для обчислень відсутня'.\n"
        "5. Кожен обчислювальний крок починай із назви tool у квадратних дужках БЕЗ цифр: "
        "'[calculate_peptide_mz] Розрахувати m/z для пептиду ...'."
    )
    
    plan_obj: AnalystPlan | None = None
    for attempt in range(2):
        try:
            raw = await asyncio.wait_for(planner_llm.ainvoke(planner_prompt), timeout=step_timeout_sec)
            plan_obj = raw if isinstance(raw, AnalystPlan) else AnalystPlan.model_validate(raw)
            if plan_obj and plan_obj.steps:
                break
        except Exception as exc:
            if attempt == 1:
                logger.warning("[analyst:planner] Помилка парсингу (%s). Використовую резервний план.", exc)

    if not plan_obj or not plan_obj.steps:
        plan_obj = AnalystPlan(
            goal=user_msg,
            steps=[f"Виконати обчислювальну частину запиту: {user_msg}"],
        )

    plan = plan_obj.steps[:max_steps]
    goal = plan_obj.goal
    results: list[str] = []
    step_idx = 0
    final_answer = ""
    completed = False

    logger.info("[analyst:planner] Ціль: %s | План (%d крок.): %s", goal, len(plan), plan)

    # ---- EXECUTOR -> REPLANNER --------------------------------------------
    while step_idx < len(plan) and step_idx < max_steps:
        current_step_description = plan[step_idx]
        prev_results = "\n".join(results) if results else "Ще немає виконаних кроків"
        logger.info("[analyst:executor] Крок %d/%d: %s", step_idx + 1, len(plan), current_step_description)

        exec_messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    "Ти — виконавець кроків у протеомному пайплайні. "
                    "Твоє завдання — виконати ЛИШЕ поточний крок, обов'язково викликавши відповідний MCP tool. "
                    "Ніколи не рахуй маси, m/z, pI чи GRAVY самостійно без виклику інструмента. "
                    "Якщо послідовність відсутня — явно напиши про це без виклику інструментів."
                )
            ),
            HumanMessage(
                content=(
                    f"Поточний крок для виконання: {current_step_description}\n\n"
                    f"Результати попередніх кроків:\n{prev_results}"
                )
            ),
        ]

        step_outputs: list[str] = []
        try:
            response = await asyncio.wait_for(
                executor_llm.ainvoke(exec_messages), timeout=step_timeout_sec
            )
            if isinstance(response, AIMessage) and response.tool_calls:
                for tc in response.tool_calls:
                    tool_name = tc["name"]
                    tool_args = tc["args"]
                    used_tools.append({"name": tool_name, "args": tool_args})
                    logger.info("[analyst:executor] Виклик '%s' з args=%s", tool_name, tool_args)
                    tool_result = await execute_guarded_tool(
                        "analyst", tool_name, tool_args, tools_by_name, limiter
                    )
                    step_outputs.append(f"[{tool_name}] -> {tool_result}")
            else:
                step_outputs.append(str(response.content or "Крок виконано без виклику інструмента."))
        except asyncio.TimeoutError:
            msg = f"Таймаут кроку ({step_timeout_sec:.0f} с)"
            logger.warning("[analyst:executor] %s", msg)
            step_outputs.append(msg)

        combined_output = " | ".join(step_outputs)
        step_record = f"Крок {step_idx + 1} ({current_step_description}): {combined_output}"
        results.append(step_record)
        step_idx += 1

        remaining = plan[step_idx:]
        results_text = "\n".join(results)

        # ---- REPLANNER ---------------------------------------
        replanner_prompt = (
            "Ти — контролер виконання протеомного плану.\n"
            f"Головна ціль: {goal}\n"
            f"Поточний план: {plan}\n"
            f"Виконано кроків: {step_idx} із {len(plan)}\n"
            f"Отримані результати:\n{results_text}\n\n"
            f"Залишилось виконати: {remaining if remaining else 'Немає залишкових кроків'}\n\n"
            "Правила:\n"
            "- Якщо залишилось 0 кроків або ціль досягнута -> action='finish' і в reasoning запиши ПОВНУ відповідь із усіма числами.\n"
            "- Якщо крок завершився з ПОМИЛКОЮ, але залишкові кроки незалежні -> action='replan' або 'continue'.\n"
            "- Якщо план актуальний і ще є кроки -> action='continue'."
        )

        decision: ReplanDecision | None = None
        for attempt in range(2):
            try:
                raw_dec = await asyncio.wait_for(
                    replanner_llm.ainvoke(replanner_prompt), timeout=step_timeout_sec
                )
                decision = (
                    raw_dec
                    if isinstance(raw_dec, ReplanDecision)
                    else ReplanDecision.model_validate(raw_dec)
                )
                if decision and decision.action:
                    break
            except Exception as exc:
                if attempt == 1:
                    logger.warning("[analyst:replanner] Помилка парсингу (%s). Резервна логіка.", exc)

        if not decision:
            if not remaining:
                decision = ReplanDecision(
                    action="finish",
                    reasoning=f"Усі кроки плану виконано. Підсумок результатів:\n{results_text}",
                )
            else:
                decision = ReplanDecision(
                    action="continue",
                    reasoning="Продовжуємо виконання наступного кроку за планом.",
                )

        logger.info("[analyst:replanner] action=%s | reasoning=%s", decision.action, decision.reasoning[:120])

        if decision.action == "finish" or (decision.action == "continue" and not remaining):
            final_answer = decision.reasoning
            completed = True
            break

        if decision.action == "replan" and decision.updated_steps:
            executed_part = plan[:step_idx]
            cleaned_steps = [s for s in decision.updated_steps if s not in executed_part]
            if not cleaned_steps:
                cleaned_steps = decision.updated_steps
            plan = (executed_part + cleaned_steps)[:max_steps]
            logger.info("[analyst:replanner] Оновлений план: %s", plan)

    if not final_answer:
        final_answer = "\n".join(results) if results else "Не вдалося виконати аналіз."
        completed = True

    raw_results_block = "\n".join(results)
    analyst_msg = f"[analyst] Підсумок Plan-and-Execute:\n{final_answer}"
    if raw_results_block:
        analyst_msg += f"\n\nРезультати виконаних кроків (інструменти):\n{raw_results_block}"

    logger.info("[analyst] Plan-and-Execute завершено (кроків: %d, %d символів).", step_idx, len(analyst_msg))
    _log_step(traj_logger, "analyst", "analyst_node", history, analyst_msg, t0, used_tools)
    
    return {
        "messages": [AIMessage(content=analyst_msg, name="analyst")],
        "goal": goal,
        "plan": plan,
        "current_step": step_idx,
        "results": results,
        "step_count": int(state.get("step_count") or 0) + step_idx,
        "completed": completed,
        "final_answer": final_answer,
    }


async def writer_node(
    state: ProteomicsState, 
    llm: Any,
    traj_logger: TrajectoryLogger | None = None,
) -> dict:
    """Формує структурований науковий звіт українською та маскує PII."""
    t0 = time.monotonic()
    logger.info("[writer] Формую фінальний звіт...")

    history = format_history(state)
    today = datetime.now().strftime("%Y-%m-%d")
    prompt = (
        "Ти writer-агент у галузі протеоміки. Сформуй чіткий структурований звіт "
        "українською мовою на основі результатів [researcher] та [analyst].\n"
        f"Поточна дата: {today}. Вкажи її у заголовку (**Дата:** {today}).\n"
        "Правила:\n"
        "- Використовуй лише числа й факти з результатів інструментів — нічого не вигадуй.\n"
        "- Не пиши, що платний MS/MS пошук уже виконано: якщо він запитувався, зазнач, "
        "що він очікує підтвердження людини (HITL) на наступному кроці.\n"
        "- Структура: 1) Короткий підсумок, 2) Довідкові дані та UniProt, "
        "3) Результати розрахунків (протеоліз, m/z, pI/GRAVY), 4) Обмеження / зауваження.\n\n"
        f"Контекст:\n\n{history}"
    )

    response = await llm.ainvoke(prompt)
    report_text = str(response.content).strip()
    if not report_text:
        logger.warning("[writer] Порожня відповідь моделі, використовую резервний текст.")
        report_text = "Не вдалося згенерувати текст звіту."

    safe_report = redact_pii(report_text)
    logger.info("[writer] Звіт готовий (%d символів).", len(safe_report))
    _log_step(traj_logger, "writer", "writer_node", history, safe_report, t0)
    return {
        "messages": [
            AIMessage(
                content=f"[writer] Фінальний звіт:\n{safe_report}",
                name="writer",
            )
        ]
    }

async def plan_submit_node(
    state: ProteomicsState,
    llm_ms_planner: Any,
    traj_logger: TrajectoryLogger | None = None,
) -> dict:
    """Готує й перевіряє заявку на MS/MS пошук ДО вузла з interrupt() (для ідемпотентності)."""
    t0 = time.monotonic()
    preset = state.get("ms_search_request")
    if preset:
        tool_args = dict(preset)
        is_valid, err_msg = validate_tool_call(
            "submitter", "submit_ms_database_search", tool_args
        )
        if not is_valid:
            logger.warning("[guardrail:tool] MS/MS заявку відхилено: %s", err_msg)
            msg = f"[guardrail:tool] MS/MS пошук заблоковано: {err_msg}"
            _log_step(traj_logger, "submitter", "plan_submit_node", str(tool_args), msg, t0)
            return {
                "ms_search_request": None,
                "messages": [AIMessage(content=msg, name="submitter")],
                "resolved": True,
            }
        _log_step(
            traj_logger,
            "submitter",
            "plan_submit_node",
            str(tool_args),
            "preset заявку прийнято на HITL",
            t0,
        )
        return {"ms_search_request": tool_args, "resolved": False}

    user_query = last_user_message(state)
    prompt = (
        "Визнач, чи просить користувач явно запустити платний MS/MS пошук у хмарному кластері.\n"
        "Якщо так — заповни should_submit=True та параметри строго з запиту користувача "
        "(database: SwissProt_Bacteria | SwissProt_Viruses | TrEMBL_Microbiome; "
        "precursor_tolerance_ppm: за замовчуванням 10.0; estimated_cost_usd: за замовчуванням 24.0).\n"
        "Якщо явного запиту немає — поверни should_submit=False.\n\n"
        f"Запит користувача:\n{user_query}"
    )

    tool_args: dict[str, Any] | None = None
    plan_reasoning = ""
    try:
        raw_plan = await llm_ms_planner.ainvoke(prompt)
        plan = (
            raw_plan
            if isinstance(raw_plan, MsSearchPlan)
            else MsSearchPlan.model_validate(raw_plan)
        )
        plan_reasoning = plan.reasoning
        if plan.should_submit and plan.peptide.strip():
            tool_args = {
                "peptide": plan.peptide.strip().upper(),
                "database": plan.database,
                "precursor_tolerance_ppm": plan.precursor_tolerance_ppm,
                "estimated_cost_usd": plan.estimated_cost_usd,
            }
    except Exception as exc:
        logger.warning("[plan_submit] Помилка structured output (%s), пробую fallback.", exc)

    if tool_args is None:
        fallback_args = _extract_ms_search_fallback(user_query)
        if fallback_args is not None:
            logger.info("[plan_submit] Спрацював fallback для MS/MS заявки: %s", fallback_args)
            tool_args = fallback_args

    if tool_args is None:
        logger.info("[plan_submit] Запуск MS/MS пошуку не потрібен (%s).", plan_reasoning)
        _log_step(
            traj_logger,
            "submitter",
            "plan_submit_node",
            user_query,
            f"MS/MS пошук не потрібен ({plan_reasoning})",
            t0,
        )
        return {"ms_search_request": None, "resolved": True}

    is_valid, err_msg = validate_tool_call(
        "submitter", "submit_ms_database_search", tool_args
    )
    if not is_valid:
        logger.warning("[guardrail:tool] MS/MS заявку відхилено: %s", err_msg)
        msg = f"[guardrail:tool] MS/MS пошук заблоковано: {err_msg}"
        _log_step(traj_logger, "submitter", "plan_submit_node", str(tool_args), msg, t0)
        return {
            "ms_search_request": None,
            "messages": [AIMessage(content=msg, name="submitter")],
            "resolved": True,
        }

    logger.info("[plan_submit] Підготовлено заявку на HITL: %s", tool_args)
    _log_step(
        traj_logger,
        "submitter",
        "plan_submit_node",
        user_query,
        f"Підготовлено заявку на HITL: {tool_args}",
        t0,
    )
    return {"ms_search_request": tool_args, "resolved": False}


async def submitter_node(
    state: ProteomicsState,
    mcp_tools: list[Any],
    limiter: RateLimiter,
    traj_logger: TrajectoryLogger | None = None,
) -> dict:
    """Зупиняє граф для HITL-підтвердження та (при схваленні) ставить MS/MS пошук у чергу."""
    t0 = time.monotonic()
    tool_args = state.get("ms_search_request")
    if not tool_args:
        return {"resolved": True}

    # Повторна чиста перевірка (ідемпотентна, без витрати лімітера до interrupt)
    is_valid, err_msg = validate_tool_call(
        "submitter", "submit_ms_database_search", tool_args
    )
    if not is_valid:
        msg = f"[guardrail:tool] MS/MS пошук заблоковано: {err_msg}"
        _log_step(traj_logger, "submitter", "submitter_node", str(tool_args), msg, t0)
        return {
            "messages": [AIMessage(content=msg, name="submitter")],
            "resolved": True,
        }

    logger.info("[submitter] Очікую підтвердження користувача (HITL)...")
    user_decision = interrupt(
        {
            "action": "Підтвердити платний MS/MS пошук у хмарному кластері (симуляція)?",
            "tool_name": "submit_ms_database_search",
            "tool_args": tool_args,
            "estimated_cost_usd": tool_args.get("estimated_cost_usd", 24.0),
        }
    )

    logger.info("[submitter] Рішення користувача: %s", user_decision)
    if str(user_decision).strip().lower() not in {"yes", "y", "так", "true"}:
        msg = "[submitter] Платний MS/MS пошук скасовано користувачем."
        _log_step(traj_logger, "submitter", "submitter_node", str(tool_args), msg, t0)
        return {
            "messages": [AIMessage(content=msg, name="submitter")],
            "resolved": True,
        }

    tools_by_name = {t.name: t for t in mcp_tools if t.name == "submit_ms_database_search"}
    result_str = await execute_guarded_tool(
        "submitter", "submit_ms_database_search", tool_args, tools_by_name, limiter
    )

    if result_str.startswith("[guardrail:"):
        status_msg = f"[submitter] Відхилено: {result_str}"
    else:
        try:
            parsed = json.loads(result_str)
            if isinstance(parsed, dict) and "error" in parsed:
                status_msg = f"[submitter] Помилка MCP-інструменту: {parsed['error']}"
            elif isinstance(parsed, dict) and "result" in parsed:
                status_msg = f"[submitter] {parsed['result']}"
            else:
                status_msg = f"[submitter] Відповідь сервера: {result_str}"
        except json.JSONDecodeError:
            status_msg = f"[submitter] Відповідь сервера: {result_str}"

    safe_msg = redact_pii(status_msg)
    _log_step(
        traj_logger,
        "submitter",
        "submitter_node",
        str(tool_args),
        safe_msg,
        t0,
        [{"name": "submit_ms_database_search", "args": tool_args}],
    )
    
    return {
        "messages": [AIMessage(content=safe_msg, name="submitter")],
        "resolved": True,
    }