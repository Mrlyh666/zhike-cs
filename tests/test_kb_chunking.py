"""Task 3: Markdown 结构感知切分——标题树、递归二分、句号重叠、表格表头复制。

纯函数测试,零外部依赖;Settings 每次现读(house style)。
"""
import pathlib

import pytest

from app.knowledge.chunking import ChunkSpec, chunk_features, chunk_markdown

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def _load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@pytest.fixture()
def policy_chunks() -> list[ChunkSpec]:
    return chunk_markdown(_load("sample_policy.md"), "policy_sample_policy.md")


def test_sections_and_section_path(policy_chunks):
    """多级标题切出多节,section_path 为上级标题路径。"""
    paths = [c.section_path for c in policy_chunks]
    assert any(p == "退货政策>第一节 退货条件" for p in paths)
    assert any(p == "退货政策>第二节 运费说明" for p in paths)
    assert len(paths) >= 4  # 至少三节 + 无句号段等块


def test_oversize_blocks_capped(policy_chunks):
    """超长节被递归切,任意块内容 ≤ kb_chunk_max_chars。"""
    s_max = 500
    assert all(len(c.answer) <= s_max for c in policy_chunks)


def test_overlap_between_adjacent_blocks(policy_chunks):
    """相邻块重叠:后一块开头含前一块尾部裁句后的文本,且裁在句号后。"""
    s = [c for c in policy_chunks if c.section_path == "退货政策>第三节 超长条款"]
    assert len(s) >= 2
    for prev, cur in zip(s, s[1:]):
        if not any(p in prev.answer for p in "。!?"):
            continue  # 无句号块走段落边界退化,单测见 test_overlap_fallback_no_period
        assert prev.answer.endswith(("。", "!", "?")), "裁到最近句号:上一块应以句号收尾"
        tail = prev.answer[-80:]
        idx = max(tail.rfind(p) for p in "。!?")
        ov = tail[: idx + 1]
        assert ov[:10] in cur.answer, "重叠文本须出现在后一块开头"


def test_overlap_fallback_no_period(policy_chunks):
    """无句号超长段:重叠退化为段落边界,块仍 ≤ max。"""
    s = [c for c in policy_chunks if "没有句号" in c.answer or "很长" in c.answer]
    assert s, "无句号段应产出块"
    assert all(len(c.answer) <= 500 for c in s)


def test_table_chunks_carry_header(policy_chunks):
    """Markdown 表格按行切,每块以表头行+分隔行开头。"""
    header = "| 项目 | 说明 |"
    sep = "| --- | --- |"
    table_chunks = [c for c in policy_chunks if c.answer.startswith(header)]
    assert len(table_chunks) >= 1
    assert all(c.answer.splitlines()[1] == sep for c in table_chunks)


def test_key_clause_flag(policy_chunks):
    """含强义务词的块 is_key_clause=True,否则 False。"""
    flagged = [c for c in policy_chunks if c.is_key_clause]
    plain = [c for c in policy_chunks if not c.is_key_clause]
    assert flagged, "必须/禁止/不得/不可/视为 句所在块应标记"
    assert any("禁止" in c.answer or "视为" in c.answer for c in flagged)
    assert plain, "普通说明块不应被标记"


def test_questions_faq_vs_policy():
    """faq_ 前缀:questions=[**问:** 行真实问法];policy_ 前缀:questions=章节标题。"""
    faq_md = (
        "# 退货 FAQ\n\n"
        "## 换货流程\n\n"
        "**问:** 邮费是多少?\n\n"
        "满 99 元包邮,不满收 10 元。\n"
    )
    faq = chunk_markdown(faq_md, "faq_return.md")
    assert all(c.content_type == "faq" for c in faq)
    q_chunk = [c for c in faq if "邮费" in c.answer][0]
    assert q_chunk.questions == ["邮费是多少?"]

    pol = chunk_markdown(_load("sample_policy.md"), "policy_x.md")
    assert all(c.content_type == "policy" for c in pol)
    fee = [c for c in pol if c.section_path == "退货政策>第二节 运费说明"][0]
    assert fee.questions == ["运费说明"]
    assert fee.category == "退货政策>第二节 运费说明"


def test_content_type_by_prefix():
    """文件名前缀决定 content_type。"""
    md = "# 手册\n\n## 安装\n\n内容一句。"
    for prefix, expected in [("faq_a", "faq"), ("policy_b", "policy"), ("manual_c", "manual"), ("other", "other")]:
        chunks = chunk_markdown(md, f"{prefix}.md")
        assert all(c.content_type == expected for c in chunks)


def test_source_id_unique(policy_chunks):
    """块 source_id 文档内唯一,形如 {content_type}:{doc名}:{section}#{序号}。"""
    ids = [c.source_id for c in policy_chunks]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("policy:policy_sample_policy:") for i in ids)
    assert any("#" in i for i in ids)


def test_category_fallback_root_doc_name():
    """无上级标题时 category 兜底为文档名。"""
    chunks = chunk_markdown("# 退货政策\n\n顶层一句话。", "policy_r.md")
    assert all(c.category == "退货政策" for c in chunks)


def test_chunk_features_heading_split():
    specs = chunk_markdown("# 甲\n段落一\n\n## 乙1\n段落二\n", "x.md")
    assert "标题切节" in chunk_features(specs, "x.md")


def test_chunk_features_ordinal_strip():
    specs = chunk_markdown("# 第1节 退货规则\n正文若干句子。再来一句。\n", "x.md")
    assert "序号剥离" in chunk_features(specs, "x.md")


def test_chunk_features_table_header_copy():
    rows = "\n".join(f"| 第{i}行 | 一些数据内容 |" for i in range(40))
    specs = chunk_markdown(f"# 表格\n\n| 列一 | 列二 |\n| --- | --- |\n{rows}\n", "x.md")
    assert "表格表头复制" in chunk_features(specs, "x.md")


def test_chunk_features_sentence_overlap():
    long_para = "这是一句用来凑字数的话。" * 20
    specs = chunk_markdown("## 节\n" + long_para + "\n\n" + "另一段内容开始。" * 15 + "\n", "x.md")
    assert "句界重叠" in chunk_features(specs, "x.md")
