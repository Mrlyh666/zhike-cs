# Ch10 T1: 类目表结构测试(断言 17 类 / 四大领头类 / boundary 非空 / 边界规则关键词)


def test_labels_count_and_leading_categories():
    from app.topics.taxonomy import LABELS
    assert len(LABELS) == 17
    # 四大领头类(有专门边界规则的近邻类目)
    for label in ("退换货", "保修维修", "运费", "优惠活动"):
        assert label in LABELS, f"缺少领头类: {label}"


def test_taxonomy_boundary_nonempty():
    from app.topics.taxonomy import TAXONOMY
    assert len(TAXONOMY) == 17
    for item in TAXONOMY:
        assert item["boundary"], f"标签 {item['label']} 的 boundary 为空"


def test_boundary_rules_contains_key_phrases():
    from app.topics.taxonomy import BOUNDARY_RULES
    assert "修归保修维修" in BOUNDARY_RULES
    assert "退归退换货" in BOUNDARY_RULES
    assert "运费管钱" in BOUNDARY_RULES
    assert "物流管货" in BOUNDARY_RULES
    assert "价保补差价" in BOUNDARY_RULES
