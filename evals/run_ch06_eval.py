"""Ch06 T3 分流器评估:意图(八类)+ 指代消解(must_include)→ 真实模型 → 逐类准确率。

用法:python evals/run_ch06_eval.py
前置:.env 配好真实可用端点;缺则优雅 SKIP(Ch03 先例,与 run_eval.py 同模式)。
coref 段只调 LLM,不触 DB/Milvus;评估路径与线上同代码(parse + prompt 直 import)。
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.nodes import parse_coref_response, parse_intent_response  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.llm import get_llm  # noqa: E402
from app.prompts.coref_prompt import CORE_PROMPT  # noqa: E402
from app.prompts.intent import INTENT_PROMPT  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

INTENT_SAMPLES = Path(__file__).parent / "ch06_intent_samples.json"
COREF_SAMPLES = Path(__file__).parent / "ch06_coref_samples.json"
REPORT = Path(__file__).parent / "reports" / "ch06_eval.md"


async def _classify_intent(llm, message: str) -> tuple[str | None, float | None]:
    resp = await llm.ainvoke([
        SystemMessage(content=INTENT_PROMPT.format()),
        HumanMessage(content=message),
    ])
    return parse_intent_response(resp.content or "")


async def _coref(llm, history: list[str], message: str) -> str | None:
    history_text = "\n".join(f"用户:{h}" for h in history)
    resp = await llm.ainvoke([
        SystemMessage(content=CORE_PROMPT.format(history=history_text)),
        HumanMessage(content=message),
    ])
    return parse_coref_response(resp.content or "")[0]


async def main() -> None:
    s = Settings()
    if not s.api_key:
        print("  [SKIP] 未配置 API key:分流器评估需真实模型端点,配置后重跑。")
        return

    llm = get_llm()
    lines: list[str] = ["# Ch06 分流器评估报告", ""]

    # ── 意图八类 ──────────────────────────────────────────────────
    intent_items = json.loads(INTENT_SAMPLES.read_text(encoding="utf-8"))
    per_class: dict[str, list[int]] = {}
    correct = total = 0
    failures = []
    for item in intent_items:
        intent, _ = await _classify_intent(llm, item["message"])
        ok = intent == item["expected_intent"]
        correct += ok
        total += 1
        per_class.setdefault(item["expected_intent"], [0, 0])
        per_class[item["expected_intent"]][1] += 1
        per_class[item["expected_intent"]][0] += ok
        if not ok:
            failures.append((item["message"], intent, item["expected_intent"]))
    lines.append(f"## 意图识别(八类):{correct}/{total} = {correct / total:.1%}")
    lines.append("")
    for label, (hit, n) in sorted(per_class.items()):
        lines.append(f"- {label}: {hit}/{n}")
    if failures:
        lines.append("")
        lines.append("失败样例:")
        for q, got, want in failures:
            lines.append(f"- {q!r} → 判 {got},期望 {want}")
    lines.append("")

    # ── 指代消解(must_include)───────────────────────────────────
    coref_items = json.loads(COREF_SAMPLES.read_text(encoding="utf-8"))
    coref_ok = coref_total = 0
    coref_failures = []
    for item in coref_items:
        resolved = await _coref(llm, item["history"], item["message"])
        ok = resolved is not None and all(k in resolved for k in item["must_include"])
        coref_ok += ok
        coref_total += 1
        if not ok:
            coref_failures.append((item["message"], resolved, item["must_include"]))
    lines.append(f"## 指代消解:{coref_ok}/{coref_total} = {coref_ok / coref_total:.1%}")
    lines.append("")
    lines.append("判定口径:补全句包含 must_include 全部关键词(句式不固定,精确匹配会误判)。")
    if coref_failures:
        lines.append("")
        lines.append("失败样例:")
        for q, got, want in coref_failures:
            lines.append(f"- {q!r} → 得到 {got!r},要求含 {want}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  意图识别准确率: {correct}/{total} = {correct / total:.1%}")
    print(f"  指代消解命中率: {coref_ok}/{coref_total} = {coref_ok / coref_total:.1%}")
    print(f"  报告已写入: {REPORT}")


if __name__ == "__main__":
    asyncio.run(main())
