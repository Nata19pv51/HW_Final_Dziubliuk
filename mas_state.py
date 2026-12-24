# mas_state.py
"""Стан графа, Pydantic-схеми рішень та спільні хелпери для протеомного MAS."""

import logging
from typing import Annotated, Any, Literal, TypedDict, Optional

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from guardrails import RateLimiter, validate_tool_call

logger = logging.getLogger(__name__)

RouteMembers = Literal["researcher", "analyst", "writer", "FINISH"]
MsDatabases = Literal["SwissProt_Bacteria", "SwissProt_Viruses", "TrEMBL_Microbiome"]


class AnalystPlan(BaseModel):
    """План виконання протеомної задачі."""
    goal: str = Field(description="Головна біоінформатична ціль задачі")
    steps: list[str] = Field(
        description=(
            "Послідовний список конкретних кроків (1–4 кроки). "
            "Кожен крок має починатися з назви очікуваного tool у форматі: "
            "'[назва_tool] Опис дії з конкретними параметрами'."
        )
    )

class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""
    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue = виконати наступний крок плану, "
            "replan = змінити залишкові кроки плану, "
            "finish = ціль повністю досягнута або продовження неможливе."
        )
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Новий список залишкових кроків (заповнюється ТІЛЬКИ якщо action='replan').",
    )
    reasoning: str = Field(
        ...,
        description=(
            "Якщо action='continue' або 'replan' — коротке обґрунтування наступного кроку. "
            "Якщо action='finish' — ПОВНА, ЗМІСТОВНА відповідь на всі питання користувача з конкретними цифрами, "
            "правилами та поясненнями з результатів виконання. ЗАБОРОНЕНО писати загальні мета-фрази "
            "('Мету досягнуто', 'План виконано', 'Я визначив...') без самої суті відповіді!"
        ),
    )
  
class ProteomicsState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    next: str
    resolved: bool
    ms_search_request: dict[str, Any] | None
    # Поля для Plan-and-Execute:
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    step_count: int
    completed: bool
    final_answer: str

class RouteDecision(BaseModel):
    next: RouteMembers
    reasoning: str


class MsSearchPlan(BaseModel):
    should_submit: bool = Field(
        default=False,
        description="True лише якщо користувач явно попросив запустити платний MS/MS пошук у базі/кластері.",
    )
    peptide: str = Field(
        default="",
        description="Амінокислотна послідовність пептиду для MS/MS пошуку.",
    )
    database: MsDatabases = Field(default="SwissProt_Bacteria")
    precursor_tolerance_ppm: float = Field(default=10.0)
    estimated_cost_usd: float = Field(default=24.0)
    reasoning: str = Field(default="")


def last_user_message(state: ProteomicsState) -> str:
    """Повертає останнє повідомлення користувача зі стану."""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def extract_text(raw: Any) -> str:
    """Приводить відповідь LangChain/MCP інструменту до чистого рядка."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = [
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in raw
        ]
        return "\n".join(parts)
    return str(raw)


def format_history(state: ProteomicsState) -> str:
    """Форматує історію повідомлень для передачі у промпт."""
    return "\n\n".join(
        f"{msg.type}: {msg.content}" for msg in state.get("messages", [])
    )


async def execute_guarded_tool(
    agent_role: str,
    tool_name: str,
    tool_args: dict[str, Any],
    tools_by_name: dict[str, Any],
    limiter: RateLimiter,
) -> str:
    """Перевіряє allowlist/аргументи та rate-limit перед виконанням інструменту."""
    is_valid, err_msg = validate_tool_call(agent_role, tool_name, tool_args)
    if not is_valid:
        logger.warning("[guardrail:tool] (%s) %s", agent_role, err_msg)
        return f"[guardrail:tool] {err_msg}"

    tool = tools_by_name.get(tool_name)
    if tool is None:
        return f"Помилка: інструмент '{tool_name}' недоступний для ролі '{agent_role}'."

    allowed, limit_msg = limiter.check_and_record(tool_name)
    if not allowed:
        logger.warning("[guardrail:rate] (%s) %s", agent_role, limit_msg)
        return f"[guardrail:rate] {limit_msg}"

    try:
        raw = await tool.ainvoke(tool_args)
        return extract_text(raw)
    except Exception as exc:
        logger.exception("[%s] Помилка виконання інструменту '%s'", agent_role, tool_name)
        return f"Помилка виконання інструменту '{tool_name}': {exc}"