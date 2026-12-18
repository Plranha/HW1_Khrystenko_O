import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from agent import build_agent, message_text
from logger import TrajectoryLogger


FLIGHT_DATE = (date.today() + timedelta(days=30)).isoformat()


def call(name, **args):
    return {"name": name, "args": args}


TEST_CASES = [
    {
        "id": "TC-001", "complexity": "simple",
        "query": "Яка погода у Києві на 3 дні?",
        "expected": "Умовний прогноз для Києва: 15°C, хмарно, 3 дні.",
        "batches": [[call("get_weather", city="Kyiv", days=3)]],
        "values": ["15", "3"],
    },
    {
        "id": "TC-002", "complexity": "simple",
        "query": f"Скільки коштує рейс з Києва до Риму на {FLIGHT_DATE}?",
        "expected": "Умовна вартість рейсу: 260 USD.",
        "batches": [[call("search_flights", origin="Kyiv", destination="Rome", date=FLIGHT_DATE)]],
        "values": ["260"],
    },
    {
        "id": "TC-003", "complexity": "simple",
        "query": "Знайди готель у Львові до 80 доларів за ніч на 3 ночі.",
        "expected": "Умовна ціна готелю: 80 USD за ніч, 240 USD загалом.",
        "batches": [[call("find_hotels", city="Lviv", max_price=80, nights=3)]],
        "values": ["80", "240"],
    },
    {
        "id": "TC-004", "complexity": "medium",
        "query": "Порівняй погоду в Києві та Одесі на 2 дні.",
        "expected": "Київ: 15°C; Одеса: 18°C. В Одесі на 3°C тепліше.",
        "batches": [[call("get_weather", city="Kyiv", days=2),
                     call("get_weather", city="Odesa", days=2)]],
        "values": ["15", "18", "3"],
    },
    {
        "id": "TC-005", "complexity": "complex",
        "query": f"Сплануй бюджет подорожі з Києва до Риму на {FLIGHT_DATE} "
                 "на 3 ночі: готель до 100 доларів за ніч, їжа 60 доларів на день.",
        "expected": "Переліт 260 USD, проживання 300 USD, харчування 180 USD, разом 740 USD.",
        "batches": [[call("search_flights", origin="Kyiv", destination="Rome", date=FLIGHT_DATE),
                     call("find_hotels", city="Rome", max_price=100, nights=3)],
                    [call("calculate_budget", flight_cost=260, hotel_cost_per_night=100,
                          nights=3, daily_food=60)]],
        "values": ["260", "300", "180", "740"],
        "budget": 740,
    },
]


class ScriptedModel:
    """Детермінована заміна LLM для перевірки графа без API."""

    def __init__(self, batches, delay=0, repeat=False):
        self.batches = batches
        self.delay = delay
        self.repeat = repeat

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        if self.delay:
            await asyncio.sleep(self.delay)
        index = sum(isinstance(message, AIMessage) for message in messages)
        if index < len(self.batches) or self.repeat:
            batch = self.batches[index % len(self.batches)]
            requests = [dict(item, id=f"call-{index}-{i}", type="tool_call")
                        for i, item in enumerate(batch)]
            return AIMessage(content="", tool_calls=requests)
        outputs = [message_text(m) for m in messages if isinstance(m, ToolMessage)]
        answer = "\n".join(outputs)
        if len(outputs) == 2 and all("°C" in output for output in outputs):
            temps = [int(re.search(r"(-?\d+)°C", output).group(1)) for output in outputs]
            answer += f"\nРізниця температур: {abs(temps[1]-temps[0])}°C."
        if outputs and "Загальний бюджет:" in outputs[-1]:
            hotel = next((o for o in outputs if "/ніч" in o), "")
            total = re.search(r"Загальний бюджет: \$(\d+(?:\.\d+)?)", outputs[-1])
            price = re.search(r"разом: \$(\d+(?:\.\d+)?)", hotel)
            flight = re.search(r"переліт \$(\d+(?:\.\d+)?)", outputs[-1])
            if total and price and flight:
                food = float(total.group(1)) - float(price.group(1)) - float(flight.group(1))
                answer += f"\nХарчування: ${food:.2f}."
        return AIMessage(content="Демонстраційні дані.\n" + answer)


def check_result(tc, result):
    response = result["response"]
    observed = result["tool_calls"]
    expected = [item for batch in tc["batches"] for item in batch]
    names_ok = Counter(item["name"] for item in observed) == Counter(
        item["name"] for item in expected)
    def canonical(item):
        normal = {k: v.casefold() if isinstance(v, str) else v
                  for k, v in item["args"].items()}
        return item["name"], tuple(sorted(normal.items()))
    args_ok = Counter(canonical(item) for item in observed) == Counter(
        canonical(item) for item in expected)
    values_ok = all(re.search(r"(?<!\d)" + re.escape(value) + r"(?!\d)", response["answer"])
                    for value in tc["values"])
    return {
        "status_ok": response["status"] == "success",
        "tools_ok": names_ok,
        "arguments_ok": args_ok,
        "values_ok": values_ok,
        "tool_execution_ok": all(item["status"] == "success" for item in observed),
        "budget_ok": response["estimated_budget"] == tc.get("budget"),
        "mock_disclosed": bool(re.search(r"mock|демонстрац|симуль|умовн",
                                         response["answer"], re.I)),
    }


async def run_tests(offline=False, delay=0):
    mode = "offline_scripted" if offline else "gemini"
    logger = TrajectoryLogger(mode)
    results = []
    live = None if offline else build_agent(logger)
    for index, tc in enumerate(TEST_CASES):
        if index and delay > 0 and not offline:
            await asyncio.sleep(delay)
        run = build_agent(logger, model=ScriptedModel(tc["batches"])) if offline else live
        result = await run(tc["query"], tc["id"])
        checks = check_result(tc, result)
        results.append({
            "test_id": tc["id"], "mode": mode, "query": tc["query"],
            "expected": tc["expected"], "actual": result["response"],
            "status": "success" if all(checks.values()) else "failed",
            "steps": result["step_count"], "tool_calls": result["tool_calls"],
            "elapsed_ms": result["elapsed_ms"], "complexity": tc["complexity"],
            "max_steps_reached": result["max_steps_reached"],
            "timed_out": result["timed_out"], "loop_detected": result["loop_detected"],
            "checks": checks,
        })
        print(tc["id"], results[-1]["status"], result["step_count"], result["elapsed_ms"])
    logger.save("trajectory.json")
    Path("test_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Без API, тестова модель")
    parser.add_argument("--delay", type=float, default=0, help="Пауза між live-тестами (секунди)")
    args = parser.parse_args()
    result = asyncio.run(run_tests(args.offline, args.delay))
    raise SystemExit(0 if all(item["status"] == "success" for item in result) else 1)
