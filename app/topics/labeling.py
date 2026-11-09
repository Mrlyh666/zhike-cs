"""Ch10 LLM 多标签预标(spec §6):照术语表预标,JSON 输出。

铁律:字面提到几个诉求打几个标签,一个不多一个不少,不要推测用户未表达的诉求。
越界标签过滤;单条 0 命中(或调用/解析失败)兜底 ["其他"]。
llm 可注入(默认 get_llm()),测试可全桩,不触真实 LLM。
"""
import asyncio
import json
import re

from app.core.llm import get_llm
from app.topics.taxonomy import BOUNDARY_RULES, LABELS, TAXONOMY

IRON_RULE = ("字面提到几个诉求打几个标签,一个不多一个不少,"
             "不要推测用户未表达的诉求")


def _build_prompt(text: str) -> str:
    """单条预标 Prompt:术语表 17 类 + 近邻边界规则 + 铁律,只输出 JSON 数组。"""
    taxonomy_text = "\n".join(
        f"- {t['label']}: {t['boundary']}" for t in TAXONOMY
    )
    return (
        "你是电商客服多标签预标工具。请照术语表为下面这条用户问题打多标签"
        "(涉及多诉求时打多个标签)。\n\n"
        f"## 术语表(17 类,顺序即标签映射)\n{taxonomy_text}\n\n"
        f"## 近邻边界规则\n{BOUNDARY_RULES}\n\n"
        f"## 铁律\n{IRON_RULE}\n\n"
        "## 「其他」的使用规则\n"
        "「其他」只在问题不属于任何具体类目时单独使用,不与任何实体类目并列输出。\n\n"
        "## 输出格式\n"
        "只输出一个 JSON 数组(不要 markdown 代码块,不要任何额外文字),"
        "元素是标签,例如 [\"尺码\", \"退换货\"]。\n\n"
        f"## 问题\n{text}"
    )


def _strip_code_block(content: str) -> str:
    """剥 markdown 代码块包裹(与 data_gen 解析同口径)。"""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    return content.strip()


def _parse(content: str) -> list[str]:
    """解析 LLM 返回的标签 JSON 数组:剥壳 + 越界过滤 + 去重保序;失败返回空列表。"""
    try:
        labels = json.loads(_strip_code_block(content))
    except json.JSONDecodeError:
        return []
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(labels, list):
        return []
    valid = set(LABELS)
    out: list[str] = []
    for l in labels:
        if isinstance(l, str) and l in valid and l not in out:
            out.append(l)
    return out


def prelabel(texts: list[str], llm=None) -> list[list[str]]:
    """逐条照术语表预标;返回与 texts 一一对应的标签列表。

    - 每条一次 LLM 调用,输出 JSON 数组,只留术语表内合法标签(越界过滤)
    - 单条 0 命中(含 LLM 调用/解析失败)→ 兜底 ["其他"]
    - llm 可注入桩(默认 get_llm())
    """
    llm = llm or get_llm()
    results: list[list[str]] = []
    for text in texts:
        try:
            resp = asyncio.run(llm.ainvoke(_build_prompt(text)))
            content = resp.content if hasattr(resp, "content") else str(resp)
            labels = _parse(content)
        except Exception:
            labels = []
        results.append(labels or ["其他"])
    return results
