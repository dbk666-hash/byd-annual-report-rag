import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from rag_project.retrieval import annual_reports


@pytest.fixture
def parsed_paths(monkeypatch):
    paths = []

    def fake_loader(file_path, *, mode):
        assert mode == "page"
        path = Path(file_path)
        paths.append(path)
        pages = [Document(page_content=path.read_text(encoding="utf-8"), metadata={"page": 0})]
        return SimpleNamespace(load=lambda: pages)

    monkeypatch.setattr(annual_reports, "PyPDFLoader", fake_loader)
    return paths


def test_load_annual_report_restores_page_content_and_metadata_from_cache(tmp_path, parsed_paths):
    report = tmp_path / "BYD_2024.pdf"
    report.write_text("比亚迪营收数据", encoding="utf-8")
    cache_dir = tmp_path / "cache"

    first = annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)
    second = annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    assert first == second == [Document(
        page_content="比亚迪营收数据",
        metadata={"page": 0, "source": "data/BYD_2024.pdf", "company": "比亚迪", "year": 2024},
    )]
    assert parsed_paths == [report.resolve()]


def test_pdf_content_changes_invalidate_even_when_size_and_mtime_match(tmp_path, parsed_paths):
    report = tmp_path / "BYD_2024.pdf"
    report.write_text("original", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)
    original_stat = report.stat()

    report.write_text("modified", encoding="utf-8")
    os.utime(report, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    pages = annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    assert pages[0].page_content == "modified"
    assert len(parsed_paths) == 2


def test_schema_change_or_corrupt_cache_reparses_report(tmp_path, parsed_paths, monkeypatch):
    report = tmp_path / "BYD_2024.pdf"
    report.write_text("report text", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    monkeypatch.setattr(annual_reports, "_CACHE_SCHEMA", annual_reports._CACHE_SCHEMA + 1)
    annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)
    (cache_dir / "BYD_2024.json").write_text("{", encoding="utf-8")
    pages = annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    assert pages[0].page_content == "report text"
    assert len(parsed_paths) == 3


def test_missing_pdf_does_not_return_cached_pages(tmp_path, parsed_paths):
    report = tmp_path / "BYD_2024.pdf"
    report.write_text("report text", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    report.unlink()
    with pytest.raises(FileNotFoundError):
        annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    assert len(parsed_paths) == 1


def test_unavailable_cache_dir_falls_back_to_parsing(tmp_path, parsed_paths):
    report = tmp_path / "BYD_2024.pdf"
    report.write_text("report text", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    cache_dir.touch()

    pages = annual_reports.load_annual_report(report, 2024, cache_dir=cache_dir)

    assert pages[0].page_content == "report text"
    assert len(parsed_paths) == 1


def test_no_cache_option_loads_fresh_every_time(tmp_path, parsed_paths):
    report = tmp_path / "BYD_2024.pdf"
    report.write_text("report text", encoding="utf-8")

    annual_reports.load_annual_report(report, 2024)
    annual_reports.load_annual_report(report, 2024)

    assert len(parsed_paths) == 2
