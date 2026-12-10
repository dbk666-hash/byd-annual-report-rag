from langchain_core.documents import Document

from rag_project.retrieval.financial_context import FinancialTableContext


SOURCE = "data/report.pdf"
UNIT_POLICY = "3. 记账本位币\n本公司记账本位币和编制本财务报表所采用的货币均为人民币，除有特别说明外，均以人民币千元为单位表示。"
TABLE = (
    "2、合并利润表\n附注七  2022 年  2021 年\n"
    "研发费用 50  18,654,453   7,990,974\n基本每股收益（元/股）  1,234   1,200"
)


def make_doc(content, *, source=SOURCE, start=0):
    return Document(page_content=content, metadata={"source": source, "page": 0, "start_index": start})


def test_recovers_header_and_annotates_amounts_without_modifying_chunk():
    formatter = FinancialTableContext({(SOURCE, 0): TABLE, (SOURCE, 1): UNIT_POLICY})
    start = TABLE.index("研发费用")
    chunk = make_doc(TABLE[start:], start=start)
    formatted = formatter.format_docs([chunk])

    assert "表名：合并利润表" in formatted
    assert "附注七｜2022年｜2021年" in formatted
    assert "第 2 页「记账本位币」" in formatted
    assert "18,654,453千元   7,990,974千元" in formatted
    assert "基本每股收益（元/股）  1,234   1,200" in formatted
    assert chunk.page_content == TABLE[start:]


def test_explicit_table_unit_has_priority_and_never_crosses_sources():
    other_source = "data/another_report.pdf"
    explicit = TABLE.replace("\n附注七", "\n单位：人民币 元\n附注七")
    formatter = FinancialTableContext({(SOURCE, 0): explicit, (SOURCE, 1): UNIT_POLICY, (other_source, 0): TABLE})

    assert "18,654,453元   7,990,974元" in formatter.format_docs([make_doc(explicit)])
    assert "金额单位" not in formatter.format_docs([make_doc(TABLE, source=other_source)])
    assert "表名" not in formatter.format_docs([make_doc(TABLE)])


def test_skips_units_for_partial_numeric_lines():
    formatter = FinancialTableContext({(SOURCE, 0): TABLE, (SOURCE, 1): UNIT_POLICY})
    end = TABLE.index("7,990,974") + len("7,990")
    formatted = formatter.format_docs([make_doc(TABLE[:end])])

    assert "人民币千元" in formatted
    assert "18,654,453   7,990" in formatted
    assert "18,654,453千元" not in formatted
