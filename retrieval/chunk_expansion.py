"""Expand ranked PDF chunks using verified page coordinates."""

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field

from langchain_core.documents import Document


_NUMBERED_HEADING = re.compile(
    r"[ \t]*(?:第[一二三四五六七八九十百\d]+[章节篇]\s*"
    r"|[一二三四五六七八九十百\d]{1,3}、\s*"
    r"|\d{1,2}(?:\.\d{1,2})*\.[ \t]+"
    r"|[（(][一二三四五六七八九十\d]{1,3}[）)][ \t]*)"
    r"[\u4e00-\u9fff][^。！？；：]{1,36}"
)
_TOPIC_LEAD = re.compile(r"[ \t]*[\u4e00-\u9fff]{2,9}领域[ \t]*——")
_R_AND_D_TABLE = re.compile(r"主要研发项\s*目名称\s+项目目的\s+项目进展\s+拟达到的目标")
_R_AND_D_TABLE_END = re.compile(r"^[ \t]*公司研发(?:人员|投入)情况[ \t\r]*$", re.M)
_TECH_TITLE_ENDS = ("技术", "平台", "系统", "转向器", "冰箱", "电池", "模组", "工艺", "装置")


@dataclass(frozen=True)
class ExpansionConfig:
    enabled: bool = True
    before_chunks: int = 1
    after_chunks: int = 1
    respect_sections: bool = True
    max_context_tokens: int = 2200
    debug: bool = True

    def __post_init__(self):
        if min(self.before_chunks, self.after_chunks) < 0 or self.max_context_tokens <= 0:
            raise ValueError("扩展窗口不能为负，Token 预算必须大于零。")


@dataclass
class ExpandedHit:
    original_chunk: Document
    expanded_chunk: Document
    expanded_chunk_count: int = 0
    overlap_chars_removed: int = 0
    limits: list[str] = field(default_factory=list)


@dataclass
class ExpansionResult:
    hits: list[ExpandedHit]
    context: str
    context_tokens: int

    @property
    def documents(self):
        return [hit.expanded_chunk for hit in self.hits]


def _page_key(doc):
    source = doc.metadata.get("source")
    page = doc.metadata.get("page")
    if isinstance(source, str) and source and type(page) is int and page >= 0:
        return source, page
    return None


def _span(doc):
    start = doc.metadata.get("start_index")
    if type(start) is int and start >= 0 and doc.page_content:
        return start, start + len(doc.page_content)
    return None


def _heading_offsets(text, table_start, table_end):
    lines = [(line.start(), line.group().rstrip()) for line in re.finditer(r"[^\n]+", text)]
    boundaries = set()
    for i, (offset, line) in enumerate(lines):
        if _NUMBERED_HEADING.fullmatch(line) or _TOPIC_LEAD.match(line):
            boundaries.add(offset)
        if not (table_start <= offset < table_end and i and lines[i - 1][1].endswith(("。", "；"))):
            continue
        # The report's R&D table extracts each title as a few short lines, then the purpose column.
        title = ""
        for j in range(i, min(i + 4, len(lines) - 1)):
            part = re.sub(r"\s+", "", lines[j][1])
            max_length = 12 if re.search(r"[A-Za-z]", part) else 9
            if (not 1 <= len(part) <= max_length
                    or not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9、（）()\-]+", part)):
                break
            title += part
            following = lines[j + 1][1]
            if (5 <= len(title) <= 30 and title.endswith(_TECH_TITLE_ENDS)
                    and len(re.sub(r"\s+", "", following)) >= 9
                    and lines[j + 1][0] < table_end):
                boundaries.add(offset)
                break
    return sorted(boundaries)


class PageChunkIndex:
    def __init__(self, documents, chunks):
        self.texts = {}
        for doc in documents:
            key = _page_key(doc)
            if key is not None and self.texts.setdefault(key, doc.page_content) != doc.page_content:
                self.texts[key] = None  # Ambiguous page coordinate space.

        self.sections = {}
        last_page = None
        in_table = False
        for key, text in sorted(self.texts.items()):
            source, page = key
            if last_page != (source, page - 1):
                in_table = False
            last_page = key
            if text is None:
                in_table = False
                continue
            header = _R_AND_D_TABLE.search(text)
            table_start = header.end() if header else 0 if in_table else len(text)
            footer = _R_AND_D_TABLE_END.search(text, table_start)
            table_end = footer.start() if footer else len(text)
            self.sections[key] = _heading_offsets(text, table_start, table_end)
            in_table = (in_table or header is not None) and footer is None

        self.spans = defaultdict(list)
        for chunk in chunks:
            key, span = _page_key(chunk), _span(chunk)
            text = self.texts.get(key)
            if text is not None and span and text[span[0]:span[1]] == chunk.page_content:
                self.spans[key].append(span)
        self.spans = {key: sorted(set(spans)) for key, spans in self.spans.items()}
        self.positions = {
            key: {span: pos for pos, span in enumerate(spans)}
            for key, spans in self.spans.items()
        }

    def locate(self, doc):
        key, span = _page_key(doc), _span(doc)
        if span is None or span not in self.positions.get(key, {}):
            return None
        text = self.texts[key]
        if text[span[0]:span[1]] != doc.page_content:
            return None
        return key, self.positions[key][span]


def _copy_with_text(doc, text, **positions):
    return doc.model_copy(update={"page_content": text, "metadata": {**doc.metadata, **positions}})


def _fit_originals(hits, format_docs, count_tokens, budget):
    original_docs = [hit.original_chunk for hit in hits]
    if count_tokens(format_docs(original_docs)) <= budget:
        return

    def with_prefixes(max_chars):
        return [_copy_with_text(doc, doc.page_content[:max_chars]) for doc in original_docs]

    best = with_prefixes(0)
    if count_tokens(format_docs(best)) > budget:
        raise ValueError("Token 预算连上下文的来源、页码等格式开销都放不下。")
    lo, hi = 1, max(len(doc.page_content) for doc in original_docs)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = with_prefixes(mid)
        if count_tokens(format_docs(candidate)) <= budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    for hit, doc in zip(hits, best):
        if len(doc.page_content) < len(hit.original_chunk.page_content):
            hit.expanded_chunk = doc
            hit.limits.append("original_context_truncated")


def _neighbor_edge(direction, span, neighbor, sections, other_spans, text):
    start, end = span
    n_start, n_end = neighbor
    limits = []
    if direction < 0:
        if n_end < start and text[n_end:start].strip():
            return start, ["text_gap"]
        edge = n_start
        cut = bisect_right(sections, start) - 1
        if cut >= 0 and sections[cut] > edge:
            edge = sections[cut]
            limits.append("section_boundary")
        for a, b in other_spans:
            if a < start and b > edge:
                edge = min(b, start)
                limits.append("duplicate_context")
    else:
        if end < n_start and text[end:n_start].strip():
            return end, ["text_gap"]
        edge = n_end
        cut = bisect_left(sections, end)
        if cut < len(sections) and sections[cut] < edge:
            edge = sections[cut]
            limits.append("section_boundary")
        for a, b in other_spans:
            if b > end and a < edge:
                edge = max(a, end)
                limits.append("duplicate_context")
    return edge, limits


def expand_adjacent_chunks(retrieved_docs, *, index, config, format_docs, count_tokens):
    """Return one result per original rank and the text that fits the context budget."""
    hits = [ExpandedHit(doc, doc) for doc in retrieved_docs]
    _fit_originals(hits, format_docs, count_tokens, config.max_context_tokens)
    fitted_docs = [hit.expanded_chunk for hit in hits]
    truncated = any(hit.limits for hit in hits)
    if config.enabled and not truncated:
        locations = [index.locate(hit.original_chunk) for hit in hits]
        used = [_span(hit.original_chunk) for hit in hits]
        stopped = set()
        for rank, (hit, location) in enumerate(zip(hits, locations)):
            if location is None:
                hit.limits.append("missing_or_inconsistent_coordinates")
                continue
            key, _ = location
            start, end = used[rank]
            sections = index.sections[key]
            if config.respect_sections and bisect_right(sections, start) != bisect_left(sections, end):
                hit.limits.append("original_contains_section_boundary")
                stopped.update(((rank, -1), (rank, 1)))

        # Give every ranked hit a chance at its nearest neighbors before looking two chunks away.
        for distance in range(1, max(config.before_chunks, config.after_chunks) + 1):
            for rank, (hit, location) in enumerate(zip(hits, locations)):
                if location is None:
                    continue
                key, origin = location
                spans = index.spans[key]
                for direction, window in ((-1, config.before_chunks), (1, config.after_chunks)):
                    if distance > window or (rank, direction) in stopped:
                        continue
                    side = "before" if direction < 0 else "after"
                    pos = origin + direction * distance
                    if not 0 <= pos < len(spans):
                        hit.limits.append(f"{side}:page_or_source_boundary")
                        stopped.add((rank, direction))
                        continue
                    start, end = used[rank]
                    neighbor = spans[pos]
                    others = [
                        span for j, span in enumerate(used)
                        if j != rank and locations[j] is not None and locations[j][0] == key
                    ]
                    text = index.texts[key]
                    edge, limits = _neighbor_edge(
                        direction, (start, end), neighbor,
                        index.sections[key] if config.respect_sections else (), others, text,
                    )
                    hit.limits.extend(f"{side}:{limit}" for limit in dict.fromkeys(limits))
                    if limits:
                        stopped.add((rank, direction))
                    new_start, new_end = (edge, end) if direction < 0 else (start, edge)
                    if new_start >= start and new_end <= end:
                        continue
                    added_text = text[new_start:start] if direction < 0 else text[end:new_end]
                    if not added_text.strip():
                        continue
                    expanded = _copy_with_text(
                        hit.original_chunk, text[new_start:new_end],
                        start_index=new_start, expanded_end_index=new_end,
                    )
                    fitted_docs[rank] = expanded
                    if count_tokens(format_docs(fitted_docs)) > config.max_context_tokens:
                        fitted_docs[rank] = hit.expanded_chunk
                        hit.limits.append(f"{side}:token_budget")
                        stopped.add((rank, direction))
                        continue
                    used[rank] = new_start, new_end
                    hit.expanded_chunk = expanded
                    hit.expanded_chunk_count += 1
                    hit.overlap_chars_removed += max(0, min(end, neighbor[1]) - max(start, neighbor[0]))

    context = format_docs(fitted_docs)
    result = ExpansionResult(hits, context, count_tokens(context))
    if config.debug:
        for rank, hit in enumerate(hits, 1):
            original, expanded = hit.original_chunk, hit.expanded_chunk
            print(f"\n原始 Top {rank} | {original.metadata.get('source')} | "
                  f"页 {original.metadata.get('page_label', original.metadata.get('page'))} | "
                  f"start_index={original.metadata.get('start_index')}")
            print(original.page_content)
            print(f"字符 {len(original.page_content)} → {len(expanded.page_content)} | "
                  f"新增相邻块 {hit.expanded_chunk_count} | 扩展文本 Token {count_tokens(expanded.page_content)} | "
                  f"页内重叠去重 {hit.overlap_chars_removed} 字符 | 限制 {hit.limits or '无'}")
        print(f"\n完整 LLM 上下文（{len(context)} 字符，{result.context_tokens} Token）\n{context}")
    return result
