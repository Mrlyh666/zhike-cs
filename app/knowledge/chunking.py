"""Markdown 结构感知切分(纯函数,零外部依赖):标题树切节、超长递归二分、句号重叠、表格表头复制。

- 按 `#`~`######` 标题层级切节,section_path=上级标题路径(文档名兜底);
- 节内超长(> kb_chunk_max_chars,Settings 每次现读)→ 段落递归二分,仍超长按句切;
- 相邻块重叠 ≤ kb_overlap_chars,裁到最近句号(无句号退化为段落边界);
- Markdown 表格按行组块,每块首部复制表头行+分隔行;
- is_key_clause:块内含「必须/禁止/不得/不可/视为」任一强义务词;
- content_type 按文件名前缀:faq_*→faq / policy_*→policy / manual_*→manual / 其余→other;
- source_id 文档内唯一:`{content_type}:{doc名}:{section}#{序号}`。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.config import Settings

KEY_WORDS = ("必须", "禁止", "不得", "不可", "视为")
_PERIODS = ("。", "！", "？", "!", "?")
# ATX 标题:1~6 个 # + 空白(\s 同时覆盖全角空格/制表符)+ 标题文本
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class ChunkSpec:
    """切分产出的知识块:三元组 category/questions/answer + 四类元数据(Task 4 builder 消费)。"""

    category: str
    questions: list[str]
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool
    source_id: str


def _content_type(doc_name: str) -> str:
    name = doc_name.lower()
    for prefix, ctype in (("faq_", "faq"), ("policy_", "policy"), ("manual_", "manual")):
        if name.startswith(prefix):
            return ctype
    return "other"


def _has_key_clause(text: str) -> bool:
    return any(w in text for w in KEY_WORDS)


_ORDINAL_RE = re.compile(r"^第[0-9一二三四五六七八九十百]+[节章条款篇部分][\s:：]*")


def _strip_ordinal(title: str) -> str:
    """剥掉章节标题的『第X节/章/条』序号前缀,留纯题名作 questions。"""
    return _ORDINAL_RE.sub("", title).strip() or title


def _split_sentences(text: str) -> list[str]:
    """按句号(中英文)切句,保留句尾标点;无句号的整段作为单句。"""
    parts: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in _PERIODS:
            parts.append("".join(buf))
            buf = []
    if buf:
        parts.append("".join(buf))
    return parts


def _cut_at_period(text: str) -> str:
    """把重叠文本裁到最近句号;无句号则原样返回(调用方退化为段落/块边界)。"""
    for i in range(len(text) - 1, -1, -1):
        if text[i] in _PERIODS:
            return text[: i + 1]
    return text


def _split_oversize(text: str, max_chars: int, headroom: int = 0) -> list[str]:
    """超长文本递归二分:先按段落,仍超长按句,最终逐句打包 ≤max_chars-headroom(为重叠留余量)。"""
    limit = max(max_chars - headroom, 1)
    if len(text) <= limit:
        return [text] if text.strip() else []
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) > 1:
        mid = len(paragraphs) // 2
        return _split_oversize("\n\n".join(paragraphs[:mid]), max_chars, headroom) + _split_oversize(
            "\n\n".join(paragraphs[mid:]), max_chars, headroom
        )
    # 单段仍超长 → 按句切,句子打包
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        # 无句号的超长单段:按字符硬切(段落边界退化)
        return [text[i : i + limit] for i in range(0, len(text), limit)]
    packs: list[str] = []
    cur = ""
    for s in sentences:
        if cur and len(cur) + len(s) > limit:
            packs.append(cur)
            cur = ""
        cur += s
    if cur:
        packs.append(cur)
    return packs


def _split_table(lines: list[str], max_chars: int, headroom: int = 0) -> list[list[str]]:
    """表格按行组块,每块首部复制表头行+分隔行;预留 headroom 给重叠区。"""
    if len(lines) < 3:
        return [lines]  # 无分隔行/数据行,整表单块
    header, sep, rows = lines[0], lines[1], lines[2:]
    blocks: list[list[str]] = []
    budget = max(max_chars - len(header) - len(sep) - 2 - headroom, 1)
    cur: list[str] = []
    cur_len = 0
    for row in rows:
        if cur and cur_len + len(row) + 1 > budget:
            blocks.append([header, sep, *cur])
            cur, cur_len = [], 0
        cur.append(row)
        cur_len += len(row) + 1
    if cur:
        blocks.append([header, sep, *cur])
    return blocks


def chunk_markdown(md_text: str, doc_name: str) -> list[ChunkSpec]:
    """把 Markdown 按标题树切为知识块列表(纯函数)。

    questions:faq 文档取 `**问:**` 行真实问法,否则=所在章节标题;
    category:上级标题路径(根文档名兜底);source_id 文档内唯一。
    """
    s = Settings()
    max_chars = s.kb_chunk_max_chars
    overlap_chars = s.kb_overlap_chars
    ctype = _content_type(doc_name)

    lines = md_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # 1. 标题树切节:每节记录 (path, category_str, title, 行列表)
    root_title = doc_name.rsplit(".", 1)[0]
    sections: list[tuple[list[str], str, str, list[str]]] = []  # (path, category, title, lines)
    stack: list[tuple[int, str]] = []  # (级别, 标题)
    cur_path: list[str] = []  # path 只由标题构成(首个标题即根),不含文档名 stem
    cur_title = root_title
    cur_lines: list[str] = []
    for line in lines:
        m = _HEADING_RE.match(line.lstrip())
        if m:
            if cur_lines or stack:
                sections.append((cur_path.copy(), ">".join(cur_path) or root_title, cur_title, cur_lines))
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
                if cur_path:
                    cur_path.pop()
            stack.append((level, title))
            cur_path.append(title)
            cur_title = title
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines or stack:
        sections.append((cur_path.copy(), ">".join(cur_path) or root_title, cur_title, cur_lines))

    # 2. 节内切块:段落/表格/递归二分
    chunks: list[ChunkSpec] = []
    counters: dict[str, int] = {}
    for path, _category, title, sec_lines in sections:
        blocks: list[str] = []
        is_table_block: list[bool] = []
        i = 0
        while i < len(sec_lines):
            line = sec_lines[i]
            if (
                line.strip().startswith("|")
                and i + 1 < len(sec_lines)
                and set(sec_lines[i + 1].strip()) <= set("|-: ")
                and "-" in sec_lines[i + 1]
            ):
                j = i
                while j < len(sec_lines) and sec_lines[j].strip().startswith("|"):
                    j += 1
                for tbl in _split_table(sec_lines[i:j], max_chars, overlap_chars):
                    blocks.append("\n".join(tbl))
                    is_table_block.append(True)
                i = j
                continue
            if not line.strip():
                i += 1
                continue
            j = i
            while j < len(sec_lines) and sec_lines[j].strip():
                j += 1
            para = "\n".join(sec_lines[i:j])
            blocks.extend(_split_oversize(para, max_chars, overlap_chars))
            is_table_block.extend([False] * (len(blocks) - len(is_table_block)))
            i = j

        # 3. 相邻块重叠:取上块尾部裁到最近句号(无句号退化为段落边界;表格块不加重叠以保住表头)
        overlapped: list[tuple[str, bool]] = []  # (块文本, 是否已加重叠)
        prev_answer = ""
        for b, tbl in zip(blocks, is_table_block):
            prepended = False
            if prev_answer and overlap_chars > 0 and not tbl:
                tail = prev_answer[-overlap_chars:]
                ov = _cut_at_period(tail)
                if ov and not b.startswith(ov):
                    b = ov + b
                    prepended = True
            overlapped.append((b, prepended))
            prev_answer = b

        # 4. 元数据:faq 文档取 `**问:**` 真实问法,否则=所在章节标题(剥序号前缀)
        for b, was_prepended in overlapped:
            # 加了重叠前缀的块不做 lstrip——重叠区的前导空格是测试锚点,剥掉就断言不中
            answer = b if was_prepended else b.strip()
            faq_qs = [ln.strip()[len("**问:**"):].strip() for ln in b.splitlines() if ln.strip().startswith("**问:**")]
            questions = faq_qs if faq_qs else [_strip_ordinal(title)]
            path_str = ">".join(path) or root_title
            counters[path_str] = counters.get(path_str, 0) + 1
            source_id = f"{ctype}:{doc_name.rsplit('.', 1)[0]}:{path_str}#{counters[path_str]}"
            chunks.append(
                ChunkSpec(
                    category=path_str,
                    questions=questions,
                    answer=answer,
                    section_path=path_str,
                    content_type=ctype,
                    is_key_clause=_has_key_clause(b),
                    source_id=source_id,
                )
            )
    return chunks


def chunk_features(specs: list[ChunkSpec], doc_name: str) -> list[str]:
    """从切分输出启发式推导命中了哪些切块特性(/kb ② 展示用,允许偶尔不准)。

    固定 4 个特性名:标题切节 / 表格表头复制 / 句界重叠 / 序号剥离。
    """
    if not specs:
        return []
    root_stem = doc_name.rsplit(".", 1)[0]
    feats: set[str] = set()
    # 标题切节:任一块的 section_path 不是文档名兜底(即被标题切过)
    if any(sp.section_path != root_stem for sp in specs):
        feats.add("标题切节")
    for prev, cur in zip(specs, specs[1:]):
        if prev.section_path != cur.section_path:
            continue
        # 表格表头复制:同节相邻两块首行相同且以 | 开头
        pa, ca = prev.answer.splitlines(), cur.answer.splitlines()
        if pa and ca and pa[0].startswith("|") and ca[0] == pa[0]:
            feats.add("表格表头复制")
            continue
        # 句界重叠:后块开头(10–80 字前缀)出现在前块正文(重叠前缀裁到句界后拼到块首)
        if len(cur.answer) >= 10 and any(cur.answer[:L] in prev.answer for L in (10, 20, 40, 80)):
            feats.add("句界重叠")
    # 序号剥离:节标题的"第X节/章/条"前缀被剥掉(questions 不含原标题)
    for sp in specs:
        raw_title = sp.section_path.rsplit(">", 1)[-1]
        if _ORDINAL_RE.match(raw_title) and raw_title not in sp.questions:
            feats.add("序号剥离")
            break
    return sorted(feats)
