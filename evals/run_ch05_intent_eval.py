"""Ch05 T3 意图识别评估:标注样例 → 真实模型 → JSON 容错解析 → 逐类准确率。

用法:python evals/run_ch05_intent_eval.py
前置:.env 配好真实可用端点;缺则优雅 SKIP(Ch03 先例,与 run_eval.py 同模式)。
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.nodes import parse_intent_response  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.llm import get_llm  # noqa: E402
from app.prompts.intent import INTENT_PROMPT  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

SAMPLES = Path(__file__).parent / "ch05_intent_samples.json"


async def main() -> None:
    s = Settings()
    if not s.api_key:
        print("  [SKIP] 未配置 API key:意图评估需真实模型端点,配置后重跑。")
        return

    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    llm = get_llm()
    per_class: dict[str, list[int]] = {}
    total = correct = 0
    failures = []
    for item in samples:
        resp = await llm.ainvoke([
            SystemMessage(content=INTENT_PROMPT.format()),
            HumanMessage(content=item["query"]),
        ])
        intent, conf = parse_intent_response(resp.content or "")
        ok = intent == item["expected_intent"]
        correct += ok
        total += 1
        per_class.setdefault(item["expected_intent"], [0, 0])
        per_class[item["expected_intent"]][1] += 1
        per_class[item["expected_intent"]][0] += ok
        if not ok:
            failures.append((item["query"], intent, item["expected_intent"]))

    print(f"  意图识别准确率: {correct}/{total} = {correct / total:.1%}")
    for label, (hit, n) in sorted(per_class.items()):
        print(f"  {label}: {hit}/{n}")
    if failures:
        print("  失败样例:")
        for q, got, want in failures:
            print(f"    - {q!r} → 判 {got},期望 {want}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
