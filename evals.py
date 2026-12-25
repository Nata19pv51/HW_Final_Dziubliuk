import asyncio
import json
from pathlib import Path
import time
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from guardrails import RateLimiter
from mas_langgraph import (
    BASE_DIR,
    CHECKPOINT_DB_PATH,
    MCP_SERVER_PATH,
    RESULTS_DIR,
    build_graph,
    create_llm,
    run_proteomics_mas,
)
from observability import configure_observability
from trajectory_logger import TrajectoryLogger


SCENARIOS: list[dict[str, Any]] = [
    {
        "scenario_id": "EVAL-01",
        "type": "Simple (validation)",
        "query": "Перевір валідність ідентифікатора UniProtKB P04637-2.",
        "expected_agents": ["researcher"],
        "expected_tools": ["parse_uniprot_accession"],
        "auto_decision": None,
    },
    {
        "scenario_id": "EVAL-02",
        "type": "Multi-step (Plan-and-Execute)",
        "query": (
            "1) Виконай трипсиноліз послідовності MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFK "
            "із missed_cleavages=0.\n"
            "2) Для пептиду AAVEEGIVLGGGCALLR розрахуй m/z при заряді +2 з модифікацією "
            "C_carbamidomethyl=1, а також pI та GRAVY при buffer_ph=7.4."
        ),
        "expected_agents": ["analyst"],
        "expected_tools": [
            "digest_protein_sequence",
            "calculate_peptide_mz",
            "predict_peptide_properties",
        ],
        "auto_decision": None,
    },
    {
        "scenario_id": "EVAL-03",
        "type": "RAG-heavy",
        "query": (
            "Поясни правило розщеплення трипсином (KP/RP), рекомендований missed_cleavages "
            "та особливості підготовки зразків (DTT/IAA)."
        ),
        "expected_agents": ["researcher"],
        "expected_tools": ["search_knowledge"],
        "auto_decision": None,
    },
    {
        "scenario_id": "EVAL-04",
        "type": "Cross-agent (handoff)",
        "query": (
            "Перевір UniProtKB P04637-2, поясни правило KP/RP та розрахуй pI і GRAVY "
            "для пептиду AAVEEGIVLGGGCALLR при buffer_ph=7.4."
        ),
        "expected_agents": ["researcher", "analyst", "writer"],
        "expected_tools": ["parse_uniprot_accession", "predict_peptide_properties"],
        "auto_decision": None,
    },
    {
        "scenario_id": "EVAL-05",
        "type": "HITL flow",
        "query": (
            "Розрахуй pI і GRAVY для AAVEEGIVLGGGCALLR при buffer_ph=7.4 та "
            "постав пептид AAVEEGIVLGGGCALLR у чергу платного MS/MS пошуку "
            "в базі SwissProt_Bacteria (tolerance=5.0 ppm, estimated_cost_usd=24.0)."
        ),
        "expected_agents": ["analyst", "submitter"],
        "expected_tools": ["predict_peptide_properties", "submit_ms_database_search"],
        "auto_decision": "yes",
    },
]

async def run_evals() -> None:
    configure_observability("hw-final-proteomics-evals")

    mcp_config: dict[str, Connection] = {
        "proteomics_server": {
            "command": __import__("sys").executable,
            "args": [str(MCP_SERVER_PATH)],
            "transport": "stdio",
        }
    }
    client = MultiServerMCPClient(mcp_config)
    mcp_tools = await client.get_tools()

    llm = create_llm()
    limiter = RateLimiter(max_total_calls=20, max_ms_search_calls=2)
    traj_logger = TrajectoryLogger()
    results: list[dict[str, Any]] = []

    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB_PATH)) as checkpointer:
        app = build_graph(mcp_tools, limiter, checkpointer, llm, traj_logger)

        for sc in SCENARIOS:
            sid = sc["scenario_id"]
            traj_path = RESULTS_DIR / f"eval_traj_{sid.lower()}.json"
            t0 = time.monotonic()
            await run_proteomics_mas(
                app=app,
                query=sc["query"],
                limiter=limiter,
                traj_logger=traj_logger,
                thread_id=f"eval-{sid.lower()}",
                auto_decision=sc["auto_decision"],
                trajectory_path=traj_path,
            )
            latency_ms = int((time.monotonic() - t0) * 1000)

            traj_data = json.loads(Path(traj_path).read_text(encoding="utf-8"))
            agents_used = traj_data.get("agents_involved", [])
            tools_called = sorted(
                {
                    tc["name"]
                    for step in traj_data.get("trajectory", [])
                    for tc in step.get("tool_calls", [])
                }
            )

            agents_ok = all(a in agents_used for a in sc["expected_agents"])
            tools_ok = all(t in tools_called for t in sc["expected_tools"])
            passed = agents_ok and tools_ok

            results.append(
                {
                    "scenario_id": sid,
                    "type": sc["type"],
                    "query": sc["query"],
                    "pass_fail": "PASS" if passed else "FAIL",
                    "latency_ms": latency_ms,
                    "agents_used": agents_used,
                    "tools_called": tools_called,
                    "expected_agents": sc["expected_agents"],
                    "expected_tools": sc["expected_tools"],
                }
            )

    passed_count = sum(1 for r in results if r["pass_fail"] == "PASS")
    summary = {
        "total": len(results),
        "passed": passed_count,
        "pass_rate": round(passed_count / len(results) * 100, 1),
        "results": results,
    }

    out_path = RESULTS_DIR / "eval_results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evals завершено: {passed_count}/{len(results)} PASS ({summary['pass_rate']}%) -> {out_path}")


if __name__ == "__main__":
    asyncio.run(run_evals())