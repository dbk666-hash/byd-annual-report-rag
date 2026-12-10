import pytest
from langchain_core.documents import Document

from rag_project.retrieval.migrate_2024_metadata import plan_updates


def test_plan_repairs_legacy_rows_and_is_repeatable():
    pages = [Document(page_content="标题营业收入", metadata={"page": 0})]
    old_meta = {"source": r"C:\reports\BYD_2024.pdf", "page": 0, "start_index": 2, "page_label": "1"}
    other_meta = {"source": "data/BYD_2025.pdf", "year": 2025}
    records = {
        "ids": ["legacy-id", "other-id"],
        "documents": ["营业收入", "另一份年报"],
        "metadatas": [old_meta, other_meta],
    }

    verified, updates = plan_updates(records, pages)
    assert verified == 1
    assert updates == {"legacy-id": {**old_meta, "source": "data/BYD_2024.pdf", "company": "比亚迪", "year": 2024}}
    assert "year" not in old_meta

    records["metadatas"][0] = updates["legacy-id"]
    assert plan_updates(records, pages) == (1, {})


def test_plan_rejects_a_chunk_when_pdf_content_cannot_be_verified():
    pages = [Document(page_content="财务数据", metadata={"page": 0})]
    records = {
        "ids": ["misplaced-id"],
        "documents": ["财务数据"],
        "metadatas": [{"source": "BYD_2024.pdf", "page": 0, "start_index": 1}],
    }

    with pytest.raises(ValueError, match="misplaced-id"):
        plan_updates(records, pages)
