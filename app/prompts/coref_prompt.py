"""指代消解 + 问法归一 Prompt(Ch06 T1):一次调用同时产出补全与改写。"""
from langchain_core.prompts import PromptTemplate

CORE_PROMPT = PromptTemplate.from_template(
    "你是电商客服的指代消解与问法归一器。结合对话历史把本轮用户问题补全成一句"
    "不依赖上下文也能看懂的完整问题;口语模糊问法归一成标准问法。\n"
    "规则:\n"
    "- 问题本身已完整、指代已明确的,原样透传,不强行改写\n"
    "- resolved_query 补全指代成完整问题;rewritten_query 口语归一成标准问法\n"
    "- 问题已完整时两个字段都等于原文,不得改写\n"
    "对话历史:\n"
    "{history}\n"
    "示例:\n"
    "历史:用户:买了冻干鸡肉粒 1001,已发货\n"
    "本轮:这个能退吗\n"
    "输出:{{\"resolved_query\": \"冻干鸡肉粒订单1001能不能退\", \"rewritten_query\": \"订单1001退款条件\"}}\n"
    "历史:用户:猫条多少钱\n"
    "本轮:猫条多少钱\n"
    "输出:{{\"resolved_query\": \"猫条多少钱\", \"rewritten_query\": \"猫条多少钱\"}}\n"
    "只输出 JSON,不要解释,格式为 {{\"resolved_query\": \"...\", \"rewritten_query\": \"...\"}}"
)
