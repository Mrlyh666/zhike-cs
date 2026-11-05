# Ch07 验收2补齐: 分层渲染接入生产链路
# render_history: DB 消息按锚点分层(层3丢/层2半压/层1原样),层1超预算挪锚点

import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


@pytest.fixture()
def seeded_conv():
    """造 1 会话 + 6 条消息(user/assistant 交替),返回 conversation_id。"""
    from app.db.models import Conversation, Message
    from app.db.session import SessionLocal
    db = SessionLocal()
    conv = Conversation(session_id="seed-render", user="测试用户")
    db.add(conv)
    db.commit()
    for i in range(3):
        db.add(Message(conversation_id=conv.id, role="user",
                       content=f"用户第{i}轮的问题内容"))
        db.add(Message(conversation_id=conv.id, role="assistant",
                       content=f"客服第{i}轮的回答" + "详细内容" * 30))
    db.commit()
    cid = conv.id
    db.close()
    return cid


def test_render_history_none_when_no_conv():
    """匿名会话(conversation_id=None) → None,调用方退回原样透传。"""
    from app.context.render import render_history
    assert render_history(None, 0, 0) is None


def test_render_history_layered_default(seeded_conv):
    """锚点 0/0:全部消息原样渲染(无降级)。"""
    from app.context.render import render_history
    out = render_history(seeded_conv, 0, 0)
    assert out is not None
    msgs, new_layer1_from = out
    assert len(msgs) == 6
    assert new_layer1_from == 0  # 未超预算不挪锚点
    # 消息顺序与原文一致
    assert "用户第0轮" in str(msgs[0].content)


def test_render_history_layer2_compressed(seeded_conv):
    """层2 半压:assistant 只留开头 80 字,user 原样。"""
    from app.context.render import render_history
    # 锚点: layer1_from=6 → 前 6 条(id 1..6)全在层2(本例共 6 条,层1空)
    out = render_history(seeded_conv, 0, 6)
    msgs, _ = out
    assert len(msgs) == 6
    assistant_texts = [str(m.content) for m in msgs if m.type == "ai"]
    for t in assistant_texts:
        assert len(t) <= 80, "层2 assistant 应截短到 80 字内"
    user_texts = [str(m.content) for m in msgs if m.type == "human"]
    assert all("用户第" in t for t in user_texts), "层2 user 原样保留"


def test_render_history_drops_summarized(seeded_conv):
    """层3(id ≤ summary_upto)丢弃——内容已在梗概里。"""
    from app.context.render import render_history
    out = render_history(seeded_conv, 3, 3)  # id 1..3 已进摘要
    msgs, _ = out
    assert len(msgs) == 3
    assert all("第1轮" in str(m.content) or "第2轮" in str(m.content) for m in msgs)


def test_render_history_layer1_trim_moves_anchor(seeded_conv):
    """层1 超预算 → 挪 layer1_from(最旧的层1条目降档),记 layer1_trim。"""
    from app.context.render import render_history
    # 全部 6 条在层1(锚点 0),给层1 极小预算(≈2 条) → 挪锚点
    msgs, new_from = render_history(seeded_conv, 0, 0, layer1_budget=1)
    assert new_from > 0, "层1 超预算应前移锚点"
    # 降档后的层1 只剩预算内的最新条目
    layer1 = msgs[-2:]
    assert sum(len(str(m.content)) // 4 for m in layer1) <= 1 + 200  # 预算≈1 token+一条余量


def test_render_history_fail_silent(monkeypatch):
    """DB 故障 → None(fail-silent,不阻塞对话)。"""
    from app.context import render as render_mod
    from app.context.render import render_history

    def _boom(*a, **kw):
        raise RuntimeError("db down")
    monkeypatch.setattr(render_mod, "_load_messages", _boom)
    assert render_history(1, 0, 0) is None
