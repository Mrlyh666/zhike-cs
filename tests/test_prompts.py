"""Task 3: System Prompt(PromptTemplate 持有,角色 + 行为约束,spec §9)。"""


def test_system_message_has_role_and_constraints():
    from langchain_core.messages import SystemMessage

    from app.prompts.system import get_system_message

    m = get_system_message()
    assert isinstance(m, SystemMessage)
    assert "客服" in m.content      # 角色
    assert "人工" in m.content      # 约束:引导转人工
    assert "中文" in m.content      # 约束:中文回复
    assert "不编造" in m.content    # 约束:不编造政策/优惠/承诺
    assert "喵帮忙" in m.content    # 平台名


def test_prompt_template_holds_content():
    from langchain_core.prompts import PromptTemplate

    from app.prompts.system import SYSTEM_PROMPT_TEMPLATE

    assert isinstance(SYSTEM_PROMPT_TEMPLATE, PromptTemplate)
    assert "喵帮忙" in SYSTEM_PROMPT_TEMPLATE.template
