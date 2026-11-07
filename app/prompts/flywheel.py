"""Ch09 飞轮 Prompt(纯 Prompt,标注样例验证代替 TDD):样例在 evals/ch09_flywheel_samples.json。"""
from langchain_core.prompts import PromptTemplate

# 标准化:口语原话 → FAQ 式问题 + 示例答案(备查;审核人可改)
NORMALIZE_PROMPT = PromptTemplate.from_template(
    "你是电商客服知识库编辑。把用户的口语化原话改写成一条标准 FAQ 式问题,"
    "并给一条简短的示例答案备查(基于电商客服常识,不确定就写通用建议)。\n"
    "要求:问题以问号结尾,不超过 40 字;答案不超过 120 字;不许编造具体承诺(如退款金额)。\n"
    "用户原话: {raw}\n"
    "只输出 JSON,格式为 {{\"question\": \"...\", \"suggested_answer\": \"...\"}}"
)

# 查重:标准化问题与待审队列已有行逐条判同义(命中返回已有行 id,未命中返回 null)
DEDUP_PROMPT = PromptTemplate.from_template(
    "你在给客服知识库的待审队列做查重。判断「新问题」与候选列表里哪一条是同一个意思"
    "(表述不同但用户诉求相同即算同义;主题不同不算)。\n"
    "新问题: {question}\n"
    "候选列表(JSON 数组,每项含 id 与已有标准化问题): {candidates}\n"
    "只输出 JSON,同义时格式为 {{\"matched_id\": <候选的 id>}},"
    "没有同义项时输出 {{\"matched_id\": null}}"
)
