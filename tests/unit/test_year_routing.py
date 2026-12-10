import pytest
from langchain_core.documents import Document

from rag_project.retrieval.year_routing import (
    interleave_candidates,
    requested_report_years,
    select_ranked_documents,
)


@pytest.mark.parametrize(
    ("question", "years"),
    [
        ("比亚迪的营业收入是多少？", ()),
        ("2024年与2023年相比，2024年的收入怎样？", (2024, 2023)),
        ("对比2023、2024年年报", (2023, 2024)),
        ("概括2021–2025年的营收趋势", (2021, 2022, 2023, 2024, 2025)),
        ("２０２１年至２０２３年有什么变化？", (2021, 2022, 2023)),
        ("2024年有没有一笔2025万元的研发支出？", (2024,)),
        ("成本在2021至2025万元之间，利润率是2.2026%吗？", ()),
        ("比亚迪2027年的年报披露了什么？", (2027,)),
    ],
)
def test_requested_report_years(question, years):
    assert requested_report_years(question) == years


def test_interleave_candidates_keeps_each_years_internal_order():
    first_year = [Document(page_content=f"第一年-{index}") for index in range(3)]
    second_year = [Document(page_content="第二年-0")]

    assert interleave_candidates([first_year, [], second_year]) == [
        first_year[0], second_year[0], first_year[1], first_year[2],
    ]


def test_select_ranked_documents_reserves_one_hit_per_available_year():
    ranked = [
        (Document(page_content="2025 第一名", metadata={"year": 2025}), 0.97),
        (Document(page_content="来源年份缺失"), 0.94),
        (Document(page_content="2025 第二名", metadata={"year": 2025}), 0.92),
        (Document(page_content="2022 第一名", metadata={"year": 2022}), 0.83),
        (Document(page_content="2022 第二名", metadata={"year": 2022}), 0.61),
    ]

    assert select_ranked_documents(ranked, 3, (2022, 2025, 2027)) == [
        ranked[0], ranked[1], ranked[3],
    ]
    assert select_ranked_documents(ranked, 1, (2022, 2025)) == ranked[:1]
    assert select_ranked_documents(ranked, 2, (2025,)) == ranked[:2]
    assert select_ranked_documents(ranked, 0, (2022, 2025)) == []
