"""文档清洗与切块测试：用真实语料验证，不依赖手写样例。"""

from __future__ import annotations

from fde_kit.config import Settings
from fde_kit.ingest import (
    Chunk,
    build_chunks,
    clean_markdown,
    extract_title,
    markdown_to_chunks,
    split_long_text,
    split_sections,
)


def test_extract_title_strips_anchor():
    raw = "# 第一步 { #first-steps }\n\n正文"
    assert extract_title(raw) == "第一步"


def test_clean_markdown_removes_site_noise():
    raw = (
        "---\n"
        "hide:\n  - navigation\n"
        "---\n"
        "# 标题 { #title }\n\n"
        "{* ../../docs_src/demo.py hl[1] *}\n"
        "/// note | 注意\n"
        "这里是**正文**，见 [文档](https://example.com)。\n"
        "///\n"
        "<details><summary>预览 👀</summary>\n"
        "```Dockerfile\n"
        "CMD [\"fastapi\", \"run\", \"main.py\"]\n"
        "```\n"
        "</details>\n"
        "<!-- 注释 -->\n"
    )
    cleaned = clean_markdown(raw)
    assert "{*" not in cleaned
    assert "///" not in cleaned
    assert "hide:" not in cleaned            # front matter 被去掉
    assert "预览" not in cleaned             # summary 文案被去掉
    assert "https://example.com" not in cleaned  # 链接只留文字
    assert "**" in cleaned                  # 正文里的 Markdown 强调保留，由生成阶段再清理
    assert "CMD [\"fastapi\", \"run\", \"main.py\"]" in cleaned  # 折叠区里的代码保留
    assert "{ #title }" not in cleaned


def test_split_sections_by_heading_removes_anchor():
    text = "前言段落\n\n## 第一节 { #one }\n\n内容 A\n\n### 小节 { #sub }\n\n内容 B"
    sections = split_sections(text)
    headings = [h for h, _ in sections]
    assert "第一节" in headings and "小节" in headings
    assert all("{" not in h for h in headings)


def test_split_long_text_respects_limit_and_overlap():
    text = "\n\n".join(f"这是第{i}段。" + "参数校验说明。" * 20 for i in range(8))
    pieces = split_long_text(text, max_chars=200, overlap=40)
    assert len(pieces) >= 3
    assert all(len(p) <= 200 for p in pieces)
    # 相邻块之间应存在重叠：上一块的尾部出现在下一块开头
    assert pieces[1].startswith(pieces[0][-40:][:8])


def test_build_chunks_on_real_corpus():
    settings = Settings()
    chunks = build_chunks(settings)
    assert len(chunks) >= 300, "38 篇真实文档应切出足够多的块"
    assert all(isinstance(c, Chunk) and c.text.strip() for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks), "chunk_id 必须全局唯一"
    assert len({c.doc_id for c in chunks}) == 38
    assert not any("{*" in c.text for c in chunks)
    assert not any("{ #" in c.heading for c in chunks)


def test_markdown_to_chunks_merges_tiny_sections():
    raw = "# 测试文档 { #t }\n\n## 大节\n\n" + "这是有内容的一段话。" * 12 + "\n\n## 小尾巴\n\n简短一句。\n"
    chunks = markdown_to_chunks("demo", "测试文档", raw, max_chars=520, overlap=40)
    assert chunks
    # 小尾巴应被合并进上一块，而不是单独成块
    assert len(chunks) == 1
    assert "简短一句" in chunks[0].text
    assert chunks[0].text.startswith("测试文档 > ")
