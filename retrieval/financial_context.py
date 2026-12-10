"""Attach verified financial table headings to already selected PDF evidence."""

from dataclasses import dataclass
import re


_STATEMENT = re.compile(
    r"^[ \t]*(?:\d+[、.][ \t]*)?"
    r"(?P<title>(?:合并|母公司|公司)(?:资产负债表|利润表|现金流量表|所有者权益变动表))"
    r"(?:[（(]续[）)])?[ \t\r]*$", re.M
)
_GROUP_NOTES = re.compile(r"^[^\n]{0,12}合并财务报表主要项目注释(?:[（(]续[）)])?[ \t\r]*$", re.M)
_NOTE_TITLE = re.compile(r"^[ \t]*\d{1,3}[.．、][ \t]*([\u4e00-\u9fff][^\n]*)$", re.M)
_CASH_FLOW_NOTE = re.compile(r"现金流量表(?:项目注释|补充资料)(?:[（(]续[）)])?")
_PERIOD = r"20\d{2}[ \t]*年(?:[ \t]*度|[ \t]*\d{1,2}[ \t]*月[ \t]*\d{1,2}[ \t]*日)?"
_YEAR_HEADER = re.compile(
    rf"^[ \t]*(?:(附注[一二三四五六七八九十]*)[ \t]+)?"
    rf"({_PERIOD})[ \t]+({_PERIOD})(?:[ \t]+理由)?[ \t\r]*$", re.M
)
_CASH_FLOW_CONTINUED = re.compile(r"^[ \t]*三、[ \t]*筹资活动产生的现金流量", re.M)
_DEFAULT_UNIT = re.compile(
    r"编制本财务报表所采用的货币均为人民币[，,]除有特别说明外[，,]"
    r"均以人民币(亿元|万元|千元|元)为单位表示"
)
_EXPLICIT_UNIT = re.compile(r"单位[ \t]*[：:][ \t]*(?:人民币[ \t]*)?([^\s，,。；;）)]+)")
_AMOUNT_LINE = re.compile(r"^.*[\u4e00-\u9fff].*\d{1,3}(?:,\d{3})+(?:\.\d+)?", re.M)
_GROUPED_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"
_AMOUNT = rf"(?:[+−-]?{_GROUPED_NUMBER}|\([ \t]*{_GROUPED_NUMBER}[ \t]*\))"
_TWO_AMOUNTS = re.compile(
    rf"^([ \t]*[^\n]*?[\u4e00-\u9fff][^\n]*?[ \t]+)({_AMOUNT})([ \t]+)({_AMOUNT})([ \t\r]*)$", re.M
)
_NON_AMOUNT_LABEL = re.compile(r"每[股份]|元[/／]|单位|股数|人数|百分比|比[率例]|原币|[%％]|\d,\d")


@dataclass(frozen=True)
class TableHeader:
    title: str
    columns: tuple[str, ...]
    start: int
    end: int
    unit: str
    unit_source: str


def _table_header(text, title, start, end, default_unit):
    region = text[start:end]
    columns = {
        tuple(re.sub(r"[ \t]", "", value) for value in match.groups() if value)
        for match in _YEAR_HEADER.finditer(region)
    }
    if len(columns) != 1:
        return None

    # A unit printed in this table takes precedence over the report's accounting policy.
    explicit_units = set(_EXPLICIT_UNIT.findall(region))
    if explicit_units:
        if len(explicit_units) != 1 or not explicit_units <= {"亿元", "万元", "千元", "元"}:
            return None
        unit, unit_source = next(iter(explicit_units)), "本表标注"
    else:
        unit, unit_source = default_unit

    return TableHeader(title, columns.pop(), start, end, unit, unit_source)


def _annotate_amounts(text, unit):
    def add_unit(match):
        label, first, gap, second, tail = match.groups()
        if _NON_AMOUNT_LABEL.search(label):
            return match[0]
        return f"{label}{first}{unit}{gap}{second}{unit}{tail}"

    return _TWO_AMOUNTS.sub(add_unit, text)


class FinancialTableContext:
    def __init__(self, pages):
        self.pages = pages
        units = {}
        for (source, page), text in pages.items():
            if not text or "记账本位币" not in text:
                continue
            match = _DEFAULT_UNIT.search(re.sub(r"\s+", "", text))
            if match:
                units.setdefault(source, set()).add((match[1], page))

        self.headers = {}
        for (source, page), text in sorted(pages.items()):
            if not text:
                continue
            declarations = units.get(source, set())
            default_unit = "", ""
            if len({unit for unit, _ in declarations}) == 1:
                unit, unit_page = min(declarations, key=lambda item: item[1])
                default_unit = unit, f"同一 PDF 第 {unit_page + 1} 页「记账本位币」"

            statements = list(_STATEMENT.finditer(text))
            for i, statement in enumerate(statements):
                end = statements[i + 1].start() if i + 1 < len(statements) else len(text)
                self._add(source, page, _table_header(text, statement["title"], statement.start(), end, default_unit))

            previous = self.headers.get((source, page - 1), [])
            if (not statements and len(previous) == 1 and previous[0].title.endswith("现金流量表")
                    and _CASH_FLOW_CONTINUED.search(text[:280])):
                header = _table_header(text, previous[0].title + "（续）", 0, len(text), default_unit)
                if header and header.columns == previous[0].columns:
                    self._add(source, page, header)

            if not statements and _GROUP_NOTES.search(text[:240]):
                headings = list(_NOTE_TITLE.finditer(text))
                for i, heading in enumerate(headings):
                    title = heading[1].strip()
                    if _CASH_FLOW_NOTE.fullmatch(title):
                        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
                        self._add(source, page, _table_header(text, "合并财务报表附注·" + title,
                                                              heading.start(), end, default_unit))

    def _add(self, source, page, header):
        if header:
            self.headers.setdefault((source, page), []).append(header)

    def _header_for(self, document):
        key = (document.metadata.get("source"), document.metadata.get("page"))
        start = document.metadata.get("start_index")
        content = document.page_content
        headers = self.headers.get(key)
        if not headers or type(start) is not int or start < 0:
            return None
        end = start + len(content)
        if self.pages[key][start:end] != content or not _AMOUNT_LINE.search(content):
            return None
        matches = [header for header in headers if start < header.end and end > header.start]
        if len(matches) != 1 or end > matches[0].end:
            return None
        return matches[0]

    @staticmethod
    def _describe(header):
        if header is None:
            return ""
        unit = f"金额单位：人民币{header.unit}（{header.unit_source}，另有标注的行按原单位）\n" if header.unit else ""
        return f"表名：{header.title}\n列标题（从左到右）：{'｜'.join(header.columns)}\n{unit}"

    def describe(self, document):
        return self._describe(self._header_for(document))

    def _format_doc(self, doc):
        header = self._header_for(doc)
        text = doc.page_content
        if header and header.unit:
            page = self.pages[(doc.metadata["source"], doc.metadata["page"])]
            offset = doc.metadata["start_index"]
            start = max(0, header.start - offset)
            end = len(text)
            absolute_start, absolute_end = offset + start, offset + end
            # Avoid treating a cut-off label or value as a complete financial row.
            if page[page.rfind("\n", 0, absolute_start) + 1:absolute_start].strip():
                newline = text.find("\n", start)
                start = newline + 1 if newline >= 0 else end
            if page[absolute_end:].partition("\n")[0].strip():
                end = text.rfind("\n", start) + 1
            if start < end:
                text = text[:start] + _annotate_amounts(text[start:end], header.unit) + text[end:]
        return (
            f"长度：{len(doc.page_content)}\n"
            f"报告年份：{doc.metadata.get('year', '未知')}\n"
            f"来源：{doc.metadata.get('source', '未知')}\n"
            f"页码：{doc.metadata.get('page_label', '未知')}\n"
            f"{self._describe(header)}内容：{text}"
        )

    def format_docs(self, docs):
        return "\n\n".join(self._format_doc(doc) for doc in docs)
