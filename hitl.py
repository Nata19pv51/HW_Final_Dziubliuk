# hitl.py
"""HITL-вузол approval_gate та демонстрація сценаріїв approve / reject / edit
для ризикового MCP-інструменту submit_ms_database_search.

Запуск:
    python hitl.py
"""

import asyncio
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any, TypedDict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from guardrails import RateLimiter, redact_pii, validate_tool_call

BASE_DIR = Path(__file__).resolve().parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"


class ApprovalState(TypedDict):
    session_id: str
    tool_name: str
    tool_args: dict[str, Any]
    decision: str
    result: str


def approval_gate_node(state: ApprovalState) -> dict[str, Any]:
    """Перехоплює виклик ризикового інструменту та зупиняє граф для рішення людини."""
    tool_name = state["tool_name"]
    tool_args = state["tool_args"]

    is_valid, err_msg = validate_tool_call("submitter", tool_name, tool_args)
    if not is_valid:
        return {
            "decision": "blocked",
            "result": f"[guardrail:tool] Початкові параметри відхилено: {err_msg}",
        }

    # Зупинка графа (HITL): людина може повернути approve, reject або edit + нові args
    human_response = interrupt(
        {
            "action": "Підтвердіть запуск платного MS/MS пошуку у кластері",
            "tool_name": tool_name,
            "tool_args": tool_args,
            "allowed_actions": ["approve", "reject", "edit"],
        }
    )

    if isinstance(human_response, dict):
        action = str(human_response.get("action", "reject")).strip().lower()
        edited_args = human_response.get("args")
    else:
        action = str(human_response).strip().lower()
        edited_args = None

    if action == "approve":
        return {"decision": "approve", "tool_args": tool_args}

    if action == "edit":
        merged_args = {**tool_args, **(edited_args or {})}
        # Обов'язкова повторна перевірка відредагованих параметрів
        is_valid, err_msg = validate_tool_call("submitter", tool_name, merged_args)
        if not is_valid:
            return {
                "decision": "blocked",
                "tool_args": merged_args,
                "result": f"[guardrail:tool] Відредаговані параметри відхилено: {err_msg}",
            }
        return {
            "decision": "edit", 
            "tool_args": merged_args
        }

    return {
        "decision": "reject",
        "result": "[approval_gate] Виклик скасовано користувачем (reject).",
    }


async def execute_risky_tool_node(
    state: ApprovalState,
    mcp_tools: list[Any],
    limiter: RateLimiter,
) -> dict[str, Any]:
    """Виконує схвалений або відредагований ризиковий MCP-інструмент."""
    if state["decision"] not in {"approve", "edit"}:
        return {"result": state.get("result", "Виконання пропущено.")}

    tool_name = state["tool_name"]
    tool_args = state["tool_args"]
    session_id = state["session_id"]

    allowed, limit_msg = limiter.check_and_record(tool_name, session_id=session_id)
    if not allowed:
        return {"result": f"[guardrail:rate] {limit_msg}"}

    tool = next((t for t in mcp_tools if t.name == tool_name), None)
    if tool is None:
        return {"result": f"Помилка: MCP-інструмент '{tool_name}' не знайдено."}

    raw = await tool.ainvoke(tool_args)
    if isinstance(raw, list):
        text = "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in raw
        )
    else:
        text = str(raw)

    try:
        parsed = json.loads(text)
        msg = parsed.get("result") or parsed.get("error") or text
    except json.JSONDecodeError:
        msg = text

    return {"result": redact_pii(f"[{state['decision']}] {msg}")}


def build_hitl_graph(mcp_tools: list[Any], limiter: RateLimiter):
    graph = StateGraph(ApprovalState)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node(
        "execute_tool",
        partial(execute_risky_tool_node, mcp_tools=mcp_tools, limiter=limiter),
    )

    graph.add_edge(START, "approval_gate")
    graph.add_conditional_edges(
        "approval_gate",
        lambda state: "execute_tool" if state.get("decision") in {"approve", "edit"} else END,
        {
            "execute_tool": "execute_tool",
            END: END,
        },
    )
    graph.add_edge("execute_tool", END)

    return graph.compile(checkpointer=MemorySaver())


async def run_scenario(
    app: Any,
    title: str,
    thread_id: str,
    initial_args: dict[str, Any],
    resume_payload: Any,
) -> None:
    print(f"\n=== СЦЕНАРІЙ: {title} ===")
    config = {"configurable": {"thread_id": thread_id}}

    # 1. Запуск до interrupt()
    await app.ainvoke(
        {
            "session_id": thread_id,
            "tool_name": "submit_ms_database_search",
            "tool_args": initial_args,
            "decision": "",
            "result": "",
        },
        config=config,
    )

    snapshot = await app.aget_state(config)
    if snapshot.tasks and snapshot.tasks[0].interrupts:
        payload = snapshot.tasks[0].interrupts[0].value
        print(f"ПАУЗА (HITL): {payload['action']}")
        print(f"Початкові параметри: {payload['tool_args']}")

    # 2. Відновлення через Command(resume=...)
    print(f"Рішення людини: {resume_payload}")
    final_state = await app.ainvoke(Command(resume=resume_payload), config=config)
    print(f"Результат: {final_state['result']}")


async def main() -> None:
    mcp_config: dict[str, Connection] = {
        "proteomics_server": {
            "command": sys.executable,
            "args": [str(MCP_SERVER_PATH)],
            "transport": "stdio",
        }
    }
    client = MultiServerMCPClient(mcp_config)
    mcp_tools = await client.get_tools()

    limiter = RateLimiter(max_total_calls=10, max_ms_search_calls=2, window_seconds=60.0)
    app = build_hitl_graph(mcp_tools=mcp_tools, limiter=limiter)

    base_args = {
        "peptide": "AAVEEGIVLGGGCALLR",
        "database": "SwissProt_Bacteria",
        "precursor_tolerance_ppm": 10.0,
        "estimated_cost_usd": 24.0,
    }

    await run_scenario(
        app,
        title="1. APPROVE",
        thread_id="hitl-approve-1",
        initial_args=base_args,
        resume_payload={"action": "approve"},
    )
    await run_scenario(
        app,
        title="2. REJECT",
        thread_id="hitl-reject-1",
        initial_args=base_args,
        resume_payload={"action": "reject"},
    )
    await run_scenario(
        app,
        title="3. EDIT (зміна database та tolerance)",
        thread_id="hitl-edit-1",
        initial_args=base_args,
        resume_payload={
            "action": "edit",
            "args": {
                "database": "SwissProt_Viruses",
                "precursor_tolerance_ppm": 5.0,
            },
        },
    )


if __name__ == "__main__":
    asyncio.run(main())