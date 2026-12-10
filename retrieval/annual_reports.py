from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pydantic import TypeAdapter


REPORT_YEARS = (2021, 2022, 2023, 2024, 2025)
_CACHE_SCHEMA = 1
_PAGE_LIST = TypeAdapter(list[Document])


def _cache_key(path: Path, year: int) -> str:
    with path.open("rb") as pdf:
        digest = file_digest(pdf, "sha256").hexdigest()
    return (
        f"{_CACHE_SCHEMA}:{version('langchain-community')}:{version('pypdf')}:"
        f"{year}:{path}:{digest}"
    )


def _read_cache(path: Path, key: str) -> list[Document] | None:
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("key") == key:
            return _PAGE_LIST.validate_python(cached.get("pages"))
    except (OSError, ValueError):
        pass
    return None


def _write_cache(path: Path, key: str, pages: list[Document]) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(
                {"key": key, "pages": [page.model_dump(mode="json") for page in pages]},
                file,
                ensure_ascii=False,
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_annual_report(
    path: Path, year: int, *, cache_dir: Path | None = None,
) -> list[Document]:
    path = path.resolve()
    if cache_dir is not None:
        key = _cache_key(path, year)
        cache_path = cache_dir / f"BYD_{year}.json"
        cached = _read_cache(cache_path, key)
        if cached is not None:
            return cached

    pages = PyPDFLoader(file_path=str(path), mode="page").load()
    for page in pages:
        page.metadata.update(source=f"data/BYD_{year}.pdf", company="比亚迪", year=year)

    if cache_dir is not None:
        try:
            if _cache_key(path, year) == key:
                _write_cache(cache_path, key, pages)
        except (OSError, ValueError):
            # PDF loading still succeeds when the optional cache cannot be saved.
            pass
    return pages
