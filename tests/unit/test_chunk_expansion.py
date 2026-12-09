from langchain_core.documents import Document

from rag_project.retrieval.chunk_expansion import (
    ExpansionConfig,
    PageChunkIndex,
    expand_adjacent_chunks,
)


def make_page(text, number=0, source="report.pdf"):
    return Document(page_content=text, metadata={"source": source, "page": number})


def make_chunk(page, start, end):
    return Document(
        page_content=page.page_content[start:end],
        metadata={**page.metadata, "start_index": start},
    )


def expand(pages, chunks, original, **config):
    return expand_adjacent_chunks(
        [original],
        index=PageChunkIndex(pages, chunks),
        config=ExpansionConfig(debug=False, **config),
        format_docs=lambda docs: "\n".join(doc.page_content for doc in docs),
        count_tokens=len,
    )


def test_expansion_deduplicates_overlap_and_keeps_original_and_page_boundary():
    page = make_page("研发投入增加，项目按期完成。")
    next_page = make_page("下一页证据。", number=1)
    other_file = make_page("其他文件证据。", source="other.pdf")
    original = make_chunk(page, 0, 8)
    neighbor = make_chunk(page, 6, len(page.page_content))
    chunks = [
        original, neighbor,
        make_chunk(next_page, 0, len(next_page.page_content)),
        make_chunk(other_file, 0, len(other_file.page_content)),
    ]

    result = expand([page, next_page, other_file], chunks, original, after_chunks=2)
    hit = result.hits[0]

    assert result.context == page.page_content
    assert hit.original_chunk is original
    assert original.page_content == page.page_content[:8]
    assert hit.expanded_chunk_count == 1
    assert hit.overlap_chars_removed == 2
    assert "after:page_or_source_boundary" in hit.limits


def test_expansion_stops_at_section_heading():
    first_section = "电池研发已经完成。"
    page = make_page(first_section + "\n二、其他技术\n另一部分的测试证据。")
    original = make_chunk(page, 0, len(first_section))
    neighbor = make_chunk(page, len(first_section) - 2, len(page.page_content))

    protected = expand([page], [original, neighbor], original, before_chunks=0)
    unprotected = expand(
        [page], [original, neighbor], original, before_chunks=0, respect_sections=False,
    )

    assert protected.context == first_section
    assert "after:section_boundary" in protected.hits[0].limits
    assert unprotected.context == page.page_content


def test_expansion_respects_total_budget():
    page = make_page("原始证据和新增的证据。")
    original = make_chunk(page, 0, 4)
    neighbor = make_chunk(page, 3, len(page.page_content))

    result = expand(
        [page], [original, neighbor], original, before_chunks=0, max_context_tokens=4,
    )

    assert result.context == original.page_content
    assert result.context_tokens == 4
    assert "after:token_budget" in result.hits[0].limits


def test_expansion_preserves_unlocatable_hit():
    page = make_page("原始证据和新增的证据。")
    original = make_chunk(page, 0, 4)
    inconsistent = original.model_copy(update={"metadata": {**original.metadata, "start_index": 99}})
    result = expand([page], [original], inconsistent)

    assert result.documents == [inconsistent]
    assert result.hits[0].limits == ["missing_or_inconsistent_coordinates"]
