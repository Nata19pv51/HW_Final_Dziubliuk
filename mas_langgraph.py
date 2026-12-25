# mas_langgraph.py
"""Точка входу мультиагентної протеомної системи на LangGraph (MCP + RAG + HITL)."""

import asyncio
from datetime import datetime
from functools import partial
import json
import logging
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from observability import configure_observability
from guardrails import RateLimiter, check_input_injection, redact_pii
from mas_nodes import (
    analyst_node,
    plan_submit_node,
    researcher_node,
    submitter_node,
    supervisor_node,
    writer_node,
)
from mas_state import MsSearchPlan, ProteomicsState, RouteDecision
from trajectory_logger import TrajectoryLogger

load_dotenv()
configure_observability()

BASE_DIR = Path(__file__).resolve().parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"
CHECKPOINT_DB_PATH = BASE_DIR / "mas_checkpoints.sqlite"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
PERSIST_THREAD_ID = "persist-demo-01"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_llm() -> ChatOllama:
    """Створює екземпляр локальної моделі Ollama."""
    return ChatOllama(
        model="gemma4:e2b",
        temperature=0.1,
        num_ctx=8192,
        num_predict=2048,
    )


def build_graph(
    mcp_tools: list[Any],
    limiter: RateLimiter,
    checkpointer: Any,
    llm: Any,
    traj_logger: TrajectoryLogger,
):
    """Збирає та компілює LangGraph-граф із чекпоінтером."""
    llm_router = llm.with_structured_output(RouteDecision)
    llm_ms_planner = llm.with_structured_output(MsSearchPlan)

    graph = StateGraph(ProteomicsState)

    graph.add_node("supervisor", partial(supervisor_node, llm_router=llm_router, traj_logger=traj_logger))
    graph.add_node("researcher", partial(researcher_node, llm=llm, mcp_tools=mcp_tools, limiter=limiter, traj_logger=traj_logger))
    graph.add_node("analyst", partial(analyst_node, llm=llm, mcp_tools=mcp_tools, limiter=limiter, traj_logger=traj_logger))
    graph.add_node("writer", partial(writer_node, llm=llm, traj_logger=traj_logger))
    graph.add_node("plan_submit", partial(plan_submit_node, llm_ms_planner=llm_ms_planner, traj_logger=traj_logger))
    graph.add_node("submitter", partial(submitter_node, mcp_tools=mcp_tools, limiter=limiter, traj_logger=traj_logger))

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "writer",
            "FINISH": "plan_submit",
        },
    )
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("writer", "supervisor")
    graph.add_conditional_edges(
        "plan_submit",
        lambda state: "submitter" if state.get("ms_search_request") else END,
        {
            "submitter": "submitter",
            END: END,
        },
    )
    graph.add_edge("submitter", END)

    return graph.compile(checkpointer=checkpointer)

def print_result(result: dict[str, Any], title: str = "") -> None:
    if title:
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print("\n=== ФІНАЛЬНИЙ ЗВІТ (writer) ===")
    for msg in result.get("messages", []):
        if getattr(msg, "name", None) == "writer":
            print(redact_pii(str(msg.content)))

    print("\n=== ОСТАННЄ ПОВІДОМЛЕННЯ (статус) ===")
    if result.get("messages"):
        print(redact_pii(str(result["messages"][-1].content)))

async def run_proteomics_mas(
    app: Any,
    query: str,
    limiter: RateLimiter,
    traj_logger: TrajectoryLogger,
    thread_id: str = "proteomics-run-1",
    ms_search_request: dict[str, Any] | None = None,
    auto_decision: str | None = None,
    trajectory_path: str | Path = "trajectory.json",
    simulate_crash_on_interrupt: bool = False,
) -> dict[str, Any]:
    """Запускає протеомний MAS з вхідним гардом, rate-лімітером та HITL-підтвердженням."""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 20,
    }

    traj_logger.reset()
    
    is_safe, reason = check_input_injection(query)
    if not is_safe:
        logger.warning("[guardrail:input] Запит заблоковано: %s", reason)
        traj_logger.log_step(
            step_number=1,
            agent_name="guardrail",
            node_name="input_guardrail",
            input_data=query,
            output_data=f"BLOCKED: {reason}",
            duration_ms=0,
        )
        traj_logger.save(trajectory_path, stop_reason="blocked_input", thread_id=thread_id)
        return {"messages": [AIMessage(content=f"Запит заблоковано: {reason}")]}

    limiter.reset(thread_id)

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content=query)],
            "next": "",
            "resolved": False,
            "ms_search_request": ms_search_request,
            "goal": "",
            "plan": [],
            "current_step": 0,
            "results": [],
            "step_count": 0,
            "completed": False,
            "final_answer": "",
        },
        config=config,
    )

    snapshot = await app.aget_state(config)
    if snapshot.next:
        if snapshot.tasks and snapshot.tasks[0].interrupts:
            payload = snapshot.tasks[0].interrupts[0].value
            print(f"\n--- {payload.get('action', 'Підтвердження дії')} ---")
            print(f"Інструмент: {payload.get('tool_name')}")
            print(f"Параметри: {json.dumps(payload.get('tool_args', {}), ensure_ascii=False, indent=2)}")
            print(f"Орієнтовна вартість (симуляція): ${payload.get('estimated_cost_usd', 0):.2f}")
        
        if simulate_crash_on_interrupt:
            logger.warning(
                "[persistence] Імітація зупинки/краху процесу. "
                "Стан збережено у %s (thread_id='%s', next=%s).",
                CHECKPOINT_DB_PATH.name,
                thread_id,
                snapshot.next,
            )
            traj_logger.save(
                trajectory_path, stop_reason="interrupted_for_resume", thread_id=thread_id
            )
            return result
        answer = (
            auto_decision
            if auto_decision is not None
            else input("\nПідтвердити запуск MS/MS пошуку? (yes/no): "))
        result = await app.ainvoke(Command(resume=answer), config=config)

    traj_logger.save(trajectory_path, stop_reason="completed", thread_id=thread_id)
    return result

async def resume_persisted_run(
    app: Any,
    traj_logger: TrajectoryLogger,
    thread_id: str = PERSIST_THREAD_ID,
    auto_decision: str | None = None,
    trajectory_path: str | Path = "trajectory_resumed.json",
) -> dict[str, Any]:
    """Відновлює перерваний запуск із AsyncSqliteSaver за thread_id."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    snapshot = await app.aget_state(config)

    if not snapshot.next:
        logger.warning(
            "[persistence] Для thread_id='%s' немає незавершених кроків.", thread_id
        )
        return dict(snapshot.values) if snapshot.values else {"messages": []}

    logger.info(
        "[persistence] Знайдено збережений стан для thread_id='%s'. Наступний вузол: %s",
        thread_id,
        snapshot.next,
    )
    if snapshot.tasks and snapshot.tasks[0].interrupts:
        payload = snapshot.tasks[0].interrupts[0].value
        print(f"\n--- Відновлення HITL для thread_id='{thread_id}' ---")
        print(f"Інструмент: {payload.get('tool_name')}")
        print(
            f"Параметри: {json.dumps(payload.get('tool_args', {}), ensure_ascii=False, indent=2)}"
        )

    traj_logger.reset()
    answer = (
        auto_decision
        if auto_decision is not None
        else input("\nПідтвердити відновлений запуск MS/MS пошуку? (yes/no): ")
    )
    result = await app.ainvoke(Command(resume=answer), config=config)
    traj_logger.save(trajectory_path, stop_reason="resumed_completed", thread_id=thread_id)
    return result

async def main() -> None:
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "single"
    mcp_config: dict[str, Connection] = {
        "proteomics_server": {
            "command": sys.executable,
            "args": [str(MCP_SERVER_PATH)],
            "transport": "stdio",
        }
    }

    logger.info("[main] Підключаюсь до MCP-сервера (%s)...", MCP_SERVER_PATH.name)
    client = MultiServerMCPClient(mcp_config)
    mcp_tools = await client.get_tools()
    logger.info("[main] Завантажено MCP-інструменти: %s", [t.name for t in mcp_tools])

    llm = create_llm()
    limiter = RateLimiter(max_total_calls=20, max_ms_search_calls=2)
    traj_logger = TrajectoryLogger()

    demo_queries = [
        {
            "thread_id": "demo-query-1-rag-uniprot",
            "title": "ДЕМО 1: RAG + валідація UniProt ID",
            "query": (
                "1) Коротко поясни правило розщеплення трипсином (KP/RP) та рекомендований missed_cleavages.\n"
                "2) Перевір валідність ідентифікатора UniProtKB P04637-2."
            ),
            "trajectory_path": RESULTS_DIR / "trajectory_demo_1.json",
        },
        {
            "thread_id": "demo-query-2-digestion-mz",
            "title": "ДЕМО 2: Трипсиноліз + розрахунок m/z, pI та GRAVY",
            "query": (
                "1) Виконай трипсиноліз послідовності MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFK "
                "із missed_cleavages=0.\n"
                "2) Для пептиду AAVEEGIVLGGGCALLR розрахуй m/z при заряді +2 з модифікацією "
                "C_carbamidomethyl=1, а також pI та GRAVY при buffer_ph=7.4."
            ),
            "trajectory_path": RESULTS_DIR / "trajectory_demo_2.json",
        },
        {
            "thread_id": "demo-query-3-full-hitl",
            "title": "ДЕМО 3: Повний цикл + HITL MS/MS пошук",
            "query": (
                "1) Перевір UniProtKB P04637-2 та розрахуй pI і GRAVY для AAVEEGIVLGGGCALLR "
                "при buffer_ph=7.4.\n"
                "2) Постав пептид AAVEEGIVLGGGCALLR у чергу платного MS/MS пошуку "
                "в базі SwissProt_Bacteria (tolerance=5.0 ppm, estimated_cost_usd=24.0)."
            ),
            "trajectory_path": RESULTS_DIR / "trajectory_demo_3.json",
        },
    ]

    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB_PATH)) as checkpointer:
        app = build_graph(
            mcp_tools=mcp_tools,
            limiter=limiter,
            checkpointer=checkpointer,
            llm=llm,
            traj_logger=traj_logger,
        )

        if mode == "demo":
            for item in demo_queries:
                res = await run_proteomics_mas(
                    app=app,
                    query=item["query"],
                    limiter=limiter,
                    traj_logger=traj_logger,
                    thread_id=item["thread_id"],
                    trajectory_path=item["trajectory_path"],
                )
                print_result(res, title=item["title"])

        elif mode == "start":
            res = await run_proteomics_mas(
                app=app,
                query=demo_queries[2]["query"],
                limiter=limiter,
                traj_logger=traj_logger,
                thread_id=PERSIST_THREAD_ID,
                trajectory_path=RESULTS_DIR / "trajectory_persist_start.json",
                simulate_crash_on_interrupt=True,
            )
            print(
                f"\n[STOP] Виконання перервано на HITL для thread_id='{PERSIST_THREAD_ID}'. "
                "Для продовження запустіть: python mas_langgraph.py resume"
            )

        elif mode == "resume":
            res = await resume_persisted_run(
                app=app,
                traj_logger=traj_logger,
                thread_id=PERSIST_THREAD_ID,
                trajectory_path=RESULTS_DIR / "trajectory_persist_resume.json",
            )
            print_result(res, title=f"PERSISTENCE RESUME (thread_id={PERSIST_THREAD_ID})")

        else:
            run_thread_id = f"proteomics-run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            demo_query = (
                "1) Коротко поясни правило розщеплення трипсином (KP/RP) та рекомендований missed_cleavages.\n"
                "2) Перевір валідність ідентифікатора UniProtKB P04637-2.\n"
                "3) Виконай трипсиноліз послідовності MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFK "
                "із missed_cleavages=0.\n"
                "4) Для пептиду AAVEEGIVLGGGCALLR розрахуй m/z при заряді +2 з модифікацією "
                "C_carbamidomethyl=1, а також pI та GRAVY при buffer_ph=7.4.\n"
                "5) Постав пептид AAVEEGIVLGGGCALLR у чергу платного MS/MS пошуку "
                "в базі SwissProt_Bacteria (tolerance=5.0 ppm, estimated_cost_usd=24.0)."
            )
            final_result = await run_proteomics_mas(
                app=app,
                query=demo_query,
                limiter=limiter,
                traj_logger=traj_logger,
                thread_id=run_thread_id,
                trajectory_path=RESULTS_DIR / "trajectory.json",
            )
            print_result(final_result)


if __name__ == "__main__":
    asyncio.run(main())