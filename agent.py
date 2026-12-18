import argparse
import asyncio
import os
import re
import time
from datetime import date
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import MAX_STEPS, TIMEOUT_SECONDS, LoopDetector, TimeoutExceeded, check_timeout
from tools import TOOLS


class TravelResponse(BaseModel):
    answer: str = Field(description="Відповідь користувачу")
    status: Literal["success", "max_steps", "timeout", "loop_detected", "error"]
    tools_used: list[str]
    estimated_budget: float | None = Field(default=None, description="Бюджет у USD")
    data_source: Literal["mock"] = "mock"


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    status: str


def message_text(message):
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )


def create_model(timeout=TIMEOUT_SECONDS):
    load_dotenv()
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        timeout=timeout,
        max_retries=0,
    )


def build_agent(logger=None, max_steps=MAX_STEPS, timeout=TIMEOUT_SECONDS, model=None):
    if max_steps < 1 or timeout <= 0:
        raise ValueError("Ліміти мають бути додатними")
    logger = logger if logger is not None else TrajectoryLogger("gemini")
    model = model if model is not None else create_model(timeout)
    llm_with_tools = model.bind_tools(TOOLS)
    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    async def run(query, test_id="interactive"):
        start = time.monotonic()
        detector = LoopDetector(max_repeats=3)
        calls = []
        observations = []
        step_count = 0
        answer = ""
        system_msg = SystemMessage(content=(
            f"Ти туристичний асистент. Сьогодні {date.today().isoformat()}. "
            "Відповідай українською, без емодзі, використовуй лише потрібні інструменти. "
            "Погода, рейси й готелі — демонстраційні (mock) дані, не актуальні пропозиції. "
            "Завжди повідомляй про це. Не вигадуй параметри: якщо дата вильоту "
            "або інші необхідні дані відсутні, попроси уточнення. "
            "Назви міст для tools пиши англійською (Kyiv, Lviv, Odesa, Rome). "
            "Для бюджету отримай ціни рейсу та житла, потім виклич calculate_budget. "
            "Харчування розраховується на кількість днів, рівну кількості ночей. "
            "Не викликай погоду без запиту про погоду або одяг. "
            "При порівнянні погоди назви обидві температури, де тепліше, та різницю у градусах. "
            "Не вигадуй ціни, яких немає в результатах інструментів."
        ))

        def stop(status, message):
            nonlocal answer
            answer = message
            logger.log_step(test_id, step_count, "safety", query, message)
            return {"status": status, "step_count": step_count}

        # LLM приймає рішення, чи потрібні інструменти.
        async def agent_node(state: AgentState):
            nonlocal step_count, answer
            if step_count >= max_steps:
                return stop("max_steps", f"Досягнуто ліміту кроків ({max_steps}).")
            check_timeout(start, timeout)
            step_count += 1
            logger.log_step(test_id, step_count, "agent_input",
                            [message_text(m) for m in state["messages"]], "")
            response = await llm_with_tools.ainvoke([system_msg] + state["messages"])
            check_timeout(start, timeout)
            requested = response.tool_calls
            logger.log_step(test_id, step_count, "agent",
                            message_text(state["messages"][-1]),
                            message_text(response), requested)
            if response.invalid_tool_calls:
                return stop("error", "Модель повернула некоректний виклик інструменту.")
            for call in requested:
                if detector.check(call["name"], call["args"]):
                    return stop("loop_detected", "Виявлено повторювані виклики інструменту.")
            if not requested:
                answer = message_text(response)
                if not answer.strip():
                    return stop("error", "Модель повернула порожню відповідь.")
            return {"messages": [response], "step_count": step_count}

        # Виконуємо ToolNode та зберігаємо аргументи й результати.
        async def tools_node(state: AgentState):
            check_timeout(start, timeout)
            pending = state["messages"][-1].tool_calls
            by_id = {call["id"]: call for call in pending}
            logger.log_step(test_id, step_count, "tools_input", pending, "")
            result = await tool_node.ainvoke(state)
            for message in result["messages"]:
                call = by_id[message.tool_call_id]
                entry = {"name": call["name"], "args": call["args"],
                         "output": message_text(message),
                         "status": getattr(message, "status", "success")}
                calls.append(call["name"])
                observations.append(entry)
                logger.log_step(test_id, step_count, "tools", call["args"],
                                entry["output"], [call])
            check_timeout(start, timeout)
            return result

        def router(state: AgentState) -> Literal["tools", "__end__"]:
            if state["status"] != "success":
                return END
            if state["messages"][-1].tool_calls:
                return "tools"
            return END

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tools_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", router)
        graph.add_edge("tools", "agent")
        app = graph.compile()

        # Загальний timeout охоплює весь граф, включно з очікуванням LLM.
        try:
            result = await asyncio.wait_for(
                app.ainvoke({"messages": [HumanMessage(content=query)],
                             "step_count": 0, "status": "success"},
                            config={"recursion_limit": max_steps * 2 + 5}),
                timeout=max(0.001, timeout - (time.monotonic() - start)),
            )
            status = result["status"]
        except (TimeoutError, TimeoutExceeded):
            status = stop("timeout", f"Перевищено тайм-аут {timeout} сек.")["status"]
        except Exception as exc:
            status = stop("error", f"Помилка виконання: {type(exc).__name__}")["status"]

        budget = None
        for entry in observations:
            if entry["name"] == "calculate_budget" and entry["status"] == "success":
                match = re.search(r"Загальний бюджет: \$([0-9.]+)", entry["output"])
                if match:
                    budget = float(match.group(1))

        # Pydantic-схема фінальної відповіді, без додаткового LLM-виклику.
        response = TravelResponse(answer=answer, status=status,
                                  tools_used=calls, estimated_budget=budget)
        structured = response.model_dump()
        logger.log_step(test_id, step_count, "response", query, structured)
        return {
            "response": structured,
            "step_count": step_count,
            "tool_calls": observations,
            "elapsed_ms": round((time.monotonic() - start) * 1000, 2),
            "max_steps_reached": status == "max_steps",
            "timed_out": status == "timeout",
            "loop_detected": status == "loop_detected",
        }

    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    args = parser.parse_args()
    logger = TrajectoryLogger("gemini")
    result = asyncio.run(build_agent(logger)(args.query))
    print(TravelResponse.model_validate(result["response"]).model_dump_json(indent=2))
    logger.save("interactive_trajectory.json")
