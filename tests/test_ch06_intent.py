# T0: Settings 双层模型配置 + should_escalate(计划见 docs/ch06-plan.md)

from app.core.config import should_escalate


def test_should_escalate_none_conf_no_upgrade():
    # 解析失败(conf=None)不触发升级——输出格式崩溃而非置信度低
    assert should_escalate(None, 0.7) is False


def test_should_escalate_low_conf_upgrades():
    assert should_escalate(0.5, 0.7) is True


def test_should_escalate_high_conf_no_upgrade():
    assert should_escalate(0.9, 0.7) is False


def test_should_escalate_boundary_conf():
    # 等于阈值不升级(< 语义,conf 0.7 不升级)
    assert should_escalate(0.7, 0.7) is False
