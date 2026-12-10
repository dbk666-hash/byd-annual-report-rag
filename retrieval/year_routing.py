import re
import unicodedata
from collections.abc import Iterable, Sequence
from itertools import zip_longest

from langchain_core.documents import Document


_YEAR = r"(?<![\d.])20[0-9]{2}(?!\d|\.\d)"
_YEAR_OR_RANGE = re.compile(
    rf"(?P<first>{_YEAR})"
    rf"(?:\s*(?:年\s*)?[-–—~至到]\s*(?P<last>{_YEAR}))?"
    r"(?P<quantity>\s*(?:[千万亿元吨辆%款人台套倍]|美元|港元))?"
)


def requested_report_years(question: str) -> tuple[int, ...]:
    """Return explicit report years and bounded ranges in question order."""
    years = []
    for match in _YEAR_OR_RANGE.finditer(unicodedata.normalize("NFKC", question)):
        if match["quantity"]:
            continue
        first = int(match["first"])
        last = int(match["last"]) if match["last"] else first
        if first <= last:
            years.extend(range(first, last + 1))
        else:
            years.extend((first, last))
    return tuple(dict.fromkeys(years))


def interleave_candidates(result_lists: Iterable[Iterable[Document]]) -> list[Document]:
    """Give each year's leading candidates a turn before the global cutoff."""
    return [
        document
        for row in zip_longest(*result_lists)
        for document in row
        if document is not None
    ]


def select_ranked_documents(
    ranked_docs: Sequence[tuple[Document, float]],
    top_n: int,
    requested_years: Iterable[int],
) -> list[tuple[Document, float]]:
    """Keep the best available hit for each requested year, then fill by score."""
    if top_n <= 0:
        return []
    remaining_years = set(requested_years)
    if len(remaining_years) < 2:
        return list(ranked_docs[:top_n])

    selected = set()
    for index, (document, _) in enumerate(ranked_docs):
        year = document.metadata.get("year")
        if isinstance(year, int) and year in remaining_years:
            selected.add(index)
            remaining_years.remove(year)
            if not remaining_years or len(selected) == top_n:
                break

    for index in range(len(ranked_docs)):
        if len(selected) == top_n:
            break
        selected.add(index)
    return [ranked_docs[index] for index in sorted(selected)]
