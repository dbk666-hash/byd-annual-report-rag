"""Verify and update the metadata of existing BYD 2024 Chroma records."""

from argparse import ArgumentParser
from pathlib import Path


YEAR = 2024
FILENAME = "BYD_2024.pdf"
CANONICAL_METADATA = {
    "source": f"data/{FILENAME}",
    "company": "比亚迪",
    "year": YEAR,
}


def plan_updates(records, pages):
    page_texts = {page.metadata["page"]: page.page_content for page in pages}
    updates = {}
    verified = 0
    for record_id, document, metadata in zip(
        records["ids"], records["documents"], records["metadatas"], strict=True
    ):
        source = (metadata or {}).get("source")
        if (
            not isinstance(source, str)
            or source.replace("\\", "/").rsplit("/", 1)[-1].casefold() != FILENAME.casefold()
        ):
            continue

        page = metadata.get("page")
        start = metadata.get("start_index")
        year = metadata.get("year")
        if (
            type(page) is not int
            or page not in page_texts
            or type(start) is not int
            or start < 0
            or not document
            or page_texts[page][start : start + len(document)] != document
            or year not in (None, YEAR)
        ):
            raise ValueError(f"切块 {record_id!r} 与 2024 年年报不一致，无法安全更新元数据。")

        verified += 1
        if any(metadata.get(key) != value for key, value in CANONICAL_METADATA.items()):
            updates[record_id] = {**metadata, **CANONICAL_METADATA}
    return verified, updates


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--chroma-path", required=True, type=Path)
    parser.add_argument("--pdf-path", required=True, type=Path)
    parser.add_argument("--apply", action="store_true", help="写入核对后的元数据，默认只核对。")
    args = parser.parse_args()

    if not (args.chroma_path / "chroma.sqlite3").is_file():
        parser.error("指定目录中找不到现有的 chroma.sqlite3。")
    if not args.pdf_path.is_file():
        parser.error("指定的 2024 年报 PDF 不存在。")

    from chromadb import PersistentClient
    from chromadb.config import Settings

    from rag_project.retrieval.annual_reports import load_annual_report

    client = PersistentClient(
        path=args.chroma_path.resolve(),
        settings=Settings(anonymized_telemetry=False, migrations="validate"),
    )
    collection = client.get_collection("Byd_RAG", embedding_function=None)
    records = collection.get(include=["documents", "metadatas"])
    verified, updates = plan_updates(records, load_annual_report(args.pdf_path, YEAR))
    print(f"已核对 {verified} 条 2024 年报切块，其中 {len(updates)} 条需要更新。")
    if not args.apply:
        print("当前为预览模式。")
    elif updates:
        ids = list(updates)
        collection.update(ids=ids, metadatas=list(updates.values()))
        saved = collection.get(ids=ids, include=["metadatas"])
        if dict(zip(saved["ids"], saved["metadatas"], strict=True)) != updates:
            raise RuntimeError("更新后读取的元数据与预期不一致。")
        print(f"已更新并重新核对 {len(ids)} 条元数据。")


if __name__ == "__main__":
    main()
