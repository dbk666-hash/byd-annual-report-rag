import argparse

from rag_project.retrieval.annual_reports import REPORT_YEARS


def main():
    parser = argparse.ArgumentParser(description="将本地比亚迪年报切块写入 Chroma。")
    parser.add_argument("--include-2024", action="store_true", help="初始化空集合时一并写入 2024 年报")
    args = parser.parse_args()

    from rag_project.retrieval.pipeline import chunks, vector_store

    if args.include_2024 and vector_store.get(limit=1, include=[])["ids"]:
        parser.error("--include-2024 只用于空集合。已有 2024 年报时请更新元数据。")
    batch_size = 128

    for year in REPORT_YEARS:
        if year == 2024 and not args.include_2024:
            continue
        report_chunks = [chunk for chunk in chunks if chunk.metadata["year"] == year]
        if not report_chunks:
            continue
        for start in range(0, len(report_chunks), batch_size):
            batch = report_chunks[start:start + batch_size]
            ids = [
                f"{chunk.metadata['source']}:{chunk.metadata['page']}:{chunk.metadata['start_index']}"
                for chunk in batch
            ]
            vector_store.add_documents(batch, ids=ids)

        print(f"BYD_{year}.pdf：已写入 {len(report_chunks)} 个切块")


if __name__ == "__main__":
    main()
