import asyncio
import json
import unittest
from pathlib import Path

from agent import build_agent
from logger import TrajectoryLogger
from test_runner import ScriptedModel, call


async def demonstrate():
    logger = TrajectoryLogger("offline_scripted")
    weather = [[call("get_weather", city="Kyiv", days=1)]]
    scenarios = [
        ("max_steps", 1, 10, ScriptedModel(weather, repeat=True)),
        ("timeout", 10, 0.1, ScriptedModel(weather, delay=1)),
        ("loop_detected", 10, 10, ScriptedModel(weather, repeat=True)),
    ]
    results = []
    for expected, steps, timeout, model in scenarios:
        run = build_agent(logger, max_steps=steps, timeout=timeout, model=model)
        result = await run("Яка погода у Києві?", expected)
        results.append({"expected": expected, "actual": result,
                        "passed": result["response"]["status"] == expected})
    return results, logger


class SafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_safety(self):
        results, _ = await demonstrate()
        for item in results:
            with self.subTest(expected=item["expected"]):
                self.assertTrue(item["passed"], item)
        self.assertEqual(results[0]["actual"]["step_count"], 1)
        self.assertLess(results[1]["actual"]["elapsed_ms"], 500)
        self.assertEqual(len(results[2]["actual"]["tool_calls"]), 2)


if __name__ == "__main__":
    results, logger = asyncio.run(demonstrate())
    Path("safety_results.json").write_text(json.dumps({
        "mode": "offline_scripted",
        "results": results, "trajectory": logger.steps,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in results:
        print(item["expected"], item["passed"])
    raise SystemExit(0 if all(item["passed"] for item in results) else 1)
