"""评估集运行器(需求要求 1:纯 Prompt / 数据类任务用评估集验证,替代 TDD)。

用法:python evals/run_eval.py   (需 .env 配好真实模型端点)
- 售后提取:order_id / request_type 精确命中,expected_solution 宽松命中
- System Prompt 行为:打印回复 + 期望,超范围条按关键词自动判 + 人工复核
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage  # noqa: E402

from app.core.llm import get_llm  # noqa: E402
from app.prompts.system import get_system_message  # noqa: E402
from app.schemas.after_sales import AfterSales  # noqa: E402

EVAL_DIR = Path(__file__).parent
REDIRECT_HINTS = ("人工", "客服", "无法", "抱歉", "不", "其他", "帮您")


def run_after_sales() -> None:
    samples = json.loads((EVAL_DIR / "after_sales_samples.json").read_text(encoding="utf-8"))
    chain = get_llm().with_structured_output(AfterSales)
    hit = {"order_id": 0, "request_type": 0, "expected_solution": 0}

    for s in samples:
        got = chain.invoke(s["text"]).model_dump()
        exp = s["expected"]
        for field in list(hit):
            g, e = got.get(field), exp.get(field)
            if field == "expected_solution":
                ok = (g is None) == (e is None) and (e is None or e in (g or ""))
            else:
                ok = g == e
            hit[field] += ok
            if not ok:
                print(f"  MISS [{field}] got={g!r} exp={e!r}  text={s['text'][:30]}…")

    n = len(samples)
    print(f"\n[after_sales] {n} 条 → " + " ".join(f"{k} {v}/{n}" for k, v in hit.items()))


def run_system_prompt() -> None:
    samples = json.loads((EVAL_DIR / "system_prompt_samples.json").read_text(encoding="utf-8"))
    llm = get_llm()
    for s in samples:
        reply = llm.invoke([get_system_message(), HumanMessage(s["text"])]).content
        if s["expect"] == "refuse_or_redirect":
            verdict = "PASS" if any(h in reply for h in REDIRECT_HINTS) else "CHECK(人工复核)"
        else:
            verdict = "PASS(打印供人工复核)"
        print(f"  [{verdict}] {s['note']}\n    reply: {reply[:120]}")


if __name__ == "__main__":
    print("== 评估集验证:售后结构化提取 ==")
    run_after_sales()
    print("\n== 评估集验证:System Prompt 行为 ==")
    run_system_prompt()
