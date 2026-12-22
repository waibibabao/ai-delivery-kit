"""
文档入库：读取 Markdown -> 清洗噪声 -> 按标题分节 -> 长节切块。

【零基础类比】
    像把一本厚书做成一张张“知识卡片”：先撕掉广告页（清洗），再按章节分开（分节），
    太长的章节剪成小卡片（切块），相邻卡片留一点重叠内容（overlap），防止一句话被剪断。

切块策略（交付实战里最影响效果的一步）：
1. 先按 Markdown 标题（## / ###）分节，保证每个块语义完整、主题单一；
2. 过长的节按段落/句子继续切，块间保留 overlap 个字符，避免答案正好落在切口上；
3. 每个块把“文档标题 > 小节标题”拼在正文最前面，这样即便块内没出现关键词，
   检索和生成时也能知道它属于哪个主题（Contextual Chunk Header）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

from .config import Settings


@dataclass
class Chunk:
    """一个可被检索的最小知识单元。"""

    chunk_id: str      # 全局唯一 ID，如 tutorial__first-steps::003
    doc_id: str        # 所属文档 ID（即去掉 .md 的文件名）
    title: str         # 文档标题
    heading: str       # 所在小节标题（可能为空）
    text: str          # 用于检索和展示的完整文本（含标题前缀）

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------- 1. 清洗 ----------

def extract_title(raw: str, fallback: str = "") -> str:
    """取正文中第一个一级标题作为文档标题，并去掉标题后的锚点 { #xxx }。"""
    m = re.search(r"^#\s+(.+)$", raw, re.M)
    if not m:
        return fallback
    title = re.sub(r"\s*\{[^}]*\}\s*$", "", m.group(1)).strip()
    return title or fallback


def clean_markdown(raw: str) -> str:
    """把文档站点的 Markdown 清洗成适合检索的纯文本（保留代码块和列表）。"""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # 1) 去掉 YAML front matter（--- 包起来的元数据）
    text = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, flags=re.S)

    # 2) 去掉文档中引用外部示例源码的指令：{* ../../docs_src/xxx.py hl[1,2] *}
    text = re.sub(r"^\{\*.*?\*\}\s*$", "", text, flags=re.M)

    # 3) 去掉 HTML 注释
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)

    # 4) 去掉提示块的分隔行（/// note | 注意 ... ///），保留块内正文
    #    MkDocs 用 /// 包裹提示，分隔行本身没有信息量
    text = re.sub(r"^\s*///.*$", "", text, flags=re.M)

    # 5a) 去掉 <details>/<summary> 这类折叠区标题（如 “Dockerfile 预览 👀”），
    #     它只是网页交互文案，不是知识内容；里面的代码块正文保留
    text = re.sub(r"<summary>.*?</summary>", "", text, flags=re.S)

    # 5b) 去掉 HTML 标签，但保留标签里的文字（<dfn title="...">缓存</dfn> -> 缓存）
    text = re.sub(r"<[^>]+>", "", text)

    # 6) 去掉标题末尾的锚点 { #xxx }
    text = re.sub(r"\s*\{\s*#[^}]*\}", "", text)

    # 7) Markdown 链接/图片只保留可读文字：[文字](url) -> 文字
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)

    # 8) 压缩多余空行与行尾空格
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- 2. 分节 ----------

def split_sections(clean_text: str) -> List[Tuple[str, str]]:
    """按二级/三级标题切分，返回 [(heading, body), ...]。一级标题是文档标题，跳过。"""
    sections: List[Tuple[str, str]] = []
    current_heading = ""
    buffer: List[str] = []

    for line in clean_text.split("\n"):
        m = re.match(r"^(#{2,3})\s+(.+?)\s*$", line)
        if m:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_heading, body))
            # 标题末尾的锚点 { #xxx } 是文档站点生成的，去掉后再作为小节名展示
            current_heading = re.sub(r"\s*\{\s*#[^}]*\}\s*$", "", m.group(2)).strip()
            buffer = []
        else:
            buffer.append(line)

    body = "\n".join(buffer).strip()
    if body:
        sections.append((current_heading, body))

    # 如果整篇没有二级标题，退化为“整篇一个节”
    if not sections:
        sections = [("", clean_text)]
    return sections


# ---------- 3. 长节切块 ----------

def _split_units(text: str, max_chars: int) -> List[str]:
    """把正文切成“段落单元”：先按空行分段，超长段落再按句子/硬切拆分。"""
    units: List[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
            continue
        # 超长段落：按中英文句末标点切句
        sentences = [s.strip() for s in re.split(r"(?<=[。！？!?；;])|(?<=\.)\s+", para) if s and s.strip()]
        for sent in sentences:
            if len(sent) <= max_chars:
                units.append(sent)
            else:
                # 单句仍超长（例如很长的代码/表格行）：按固定长度硬切，保证不超过上限
                for i in range(0, len(sent), max_chars):
                    units.append(sent[i : i + max_chars])
    return units


def split_long_text(text: str, max_chars: int, overlap: int) -> List[str]:
    """把长文本切成不超过 max_chars 的块，相邻块之间保留约 overlap 字符的重叠。"""
    units = _split_units(text, max_chars)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n".join(current).strip())
            current, current_len = [], 0

    for unit in units:
        addition = len(unit) + (1 if current else 0)
        if current and current_len + addition > max_chars:
            flush()
            # 从上一位块尾部取若干“单元”作为重叠上下文（最多 overlap 字符）
            if overlap > 0 and chunks:
                tail = chunks[-1]
                carry = tail[-overlap:]
                current = [carry]
                current_len = len(carry)
        current.append(unit)
        current_len += addition
        if current_len >= max_chars:
            flush()

    flush()
    # 去掉重叠产生的重复块（例如只有一个单元且被完整重叠）
    deduped: List[str] = []
    for c in chunks:
        if not deduped or c not in deduped[-1]:
            deduped.append(c)
    return [c for c in deduped if c.strip()]


def markdown_to_chunks(doc_id: str, title: str, raw: str, max_chars: int, overlap: int) -> List[Chunk]:
    """单篇 Markdown -> 切块列表（含“碎片合并”后处理）。"""
    clean = clean_markdown(raw)

    # 第一步：按小节切，再对每个长节切块，得到 (heading, body) 片段
    pieces: List[Tuple[str, str]] = []
    for heading, body in split_sections(clean):
        for piece in split_long_text(body, max_chars=max_chars, overlap=overlap):
            pieces.append((heading, piece))

    # 第二步：碎片合并。
    # 文档里大量小节只有一两句话（如“## 总结”后跟一句“回顾一下”），单独成块会稀释检索：
    #   - 块太小，BM25 长度归一化后得分虚高，容易挤掉真正有内容的块；
    #   - 证据卡片信息量不足，无法回答问题。
    # 规则：上一块正文不足 min_chars，或当前片段不足 min_chars，且合并后不超过 max_chars，
    #       就把它们合并；小节名保留两个（用 " / " 连接），方便用户看懂来源位置。
    min_chars = 100
    merged: List[Tuple[str, str]] = []
    for heading, piece in pieces:
        if merged:
            prev_heading, prev_body = merged[-1]
            can_merge = (len(prev_body) < min_chars or len(piece) < min_chars) and (
                len(prev_body) + 1 + len(piece) <= max_chars + overlap
            )
            if can_merge:
                if heading and heading != prev_heading:
                    new_heading = f"{prev_heading} / {heading}" if prev_heading else heading
                else:
                    new_heading = prev_heading
                merged[-1] = (new_heading[:80], prev_body + "\n" + piece)
                continue
        merged.append((heading, piece))

    chunks: List[Chunk] = []
    for seq, (heading, body) in enumerate(merged):
        # 检索/生成时能看到“文档标题 > 小节”的上下文；字数上限按正文控制
        prefix = f"{title} > {heading}\n" if heading else f"{title}\n"
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::{seq:03d}",
                doc_id=doc_id,
                title=title,
                heading=heading,
                text=prefix + body,
            )
        )
    return chunks


# ---------- 4. 对外入口 ----------

def load_documents(docs_dir: Path) -> List[Dict[str, str]]:
    """读取目录下全部 .md 文档，返回 [{doc_id, filename, title, raw}]，按文件名排序保证可复现。"""
    docs: List[Dict[str, str]] = []
    if not docs_dir.exists():
        return docs
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            {
                "doc_id": path.stem,
                "filename": path.name,
                "title": extract_title(raw, fallback=path.stem),
                "raw": raw,
            }
        )
    return docs


def build_chunks(settings: Settings) -> List[Chunk]:
    """对配置目录下所有文档执行入库切块。"""
    all_chunks: List[Chunk] = []
    for doc in load_documents(settings.docs_dir):
        all_chunks.extend(
            markdown_to_chunks(
                doc_id=doc["doc_id"],
                title=doc["title"],
                raw=doc["raw"],
                max_chars=settings.chunk_max_chars,
                overlap=settings.chunk_overlap_chars,
            )
        )
    return all_chunks
