"""检索查询扩写 Prompt(Ch06 T5):把用户问题泛化成多条侧重点不同的检索查询。"""
from langchain_core.prompts import PromptTemplate

QUERY_EXPAND_PROMPT = PromptTemplate.from_template(
    "你是电商客服的检索查询扩写器。把用户问题泛化成多条侧重点不同的检索查询,便于检索政策条款。\n"
    "当前焦点:{intent}\n"
    "规则:\n"
    "- 最多 3 条查询,且包含原问题本身\n"
    "- 查询面向政策条款角度:退款条件 / 时效 / 流程 / 例外情形\n"
    "- 扩写只用于检索,不改写用户问题本身\n"
    "示例:\n"
    "用户:1001 能退吗\n"
    "输出:{{\"queries\": [\"订单 1001 退款政策\", \"订单 1001 退款条件 时效\", \"退款流程 申请步骤\"]}}\n"
    "只输出 JSON,不要解释,格式为 {{\"queries\": [\"...\", ...]}}"
)
