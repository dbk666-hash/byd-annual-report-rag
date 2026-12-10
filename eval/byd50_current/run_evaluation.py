"""Run the production RAG service on BYD50 with isolated conversation history."""

import argparse
import asyncio
from collections import defaultdict
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage
from langsmith import tracing_context

from rag_project.retrieval.financial_context import FinancialTableContext
from rag_project.services.chat_service import ChatService


HERE = Path(__file__).resolve().parent
active_result = ContextVar("active_evaluation_result")


def chunk_record(document):
    return {
        **{key: document.metadata.get(key) for key in ("source", "year", "page", "page_label", "start_index")},
        "text": document.page_content,
    }


def capture_retrieval(pipeline):
    rank = pipeline.retrieve_ranked_documents
    expand = pipeline.expand_adjacent_chunks
    model_lock = Lock()

    @wraps(rank)
    def record_ranking(question, *args, **kwargs):
        started = perf_counter()
        with model_lock:
            hits = rank(question, *args, **kwargs)
        result = active_result.get()
        result["search_question"] = question
        result["retrieval_seconds"] = round(perf_counter() - started, 3)
        result["ranked"] = [
            {**chunk_record(document), "rank": position, "reranker_score": float(score)}
            for position, (document, score) in enumerate(hits, 1)
        ]
        return hits

    @wraps(expand)
    def record_expansion(*args, **kwargs):
        with model_lock:
            expansion = expand(*args, **kwargs)
        result = active_result.get()
        result["context"] = expansion.context
        result["context_tokens_estimate"] = expansion.context_tokens
        result["expanded"] = [chunk_record(document) for document in expansion.documents]
        return expansion

    pipeline.retrieve_ranked_documents = record_ranking
    pipeline.expand_adjacent_chunks = record_expansion


async def evaluate_case(service, case, history, settings, dataset_hash, context_mode):
    result = {
        "id": case["id"], "question": case["question"], "case_type": case["case_type"],
        "session_group": case["session_group"], "model": settings.siliconflow_model_name,
        "thinking": settings.siliconflow_enable_thinking, "dataset_sha256": dataset_hash,
        "context_mode": context_mode,
        "search_question": None, "ranked": [], "expanded": [], "context": "",
        "retrieval_seconds": None, "first_text_seconds": None,
    }
    if "depends_on" in case and not history:
        return {**result, "status": "blocked", "answer": "", "elapsed_seconds": 0}

    token = active_result.set(result)
    started = perf_counter()
    fragments = []
    try:
        async with asyncio.timeout(110):
            async for text in service.astream(case["question"], history):
                if text:
                    if result["first_text_seconds"] is None:
                        result["first_text_seconds"] = round(perf_counter() - started, 3)
                    fragments.append(text)
        if not fragments or result["search_question"] is None:
            raise RuntimeError("Empty answer or missing retrieval capture")
        result["status"] = "ok"
    except Exception as error:
        result["status"] = "error"
        result["error_type"] = type(error).__name__
        result["http_status"] = getattr(error, "status_code", None)
    finally:
        active_result.reset(token)
    result["answer"] = "".join(fragments)
    result["elapsed_seconds"] = round(perf_counter() - started, 3)
    return result


async def run(args, pipeline):
    dataset = args.questions.read_bytes()
    dataset_hash = sha256(dataset).hexdigest()
    cases = [json.loads(line) for line in dataset.splitlines() if line.strip()]
    context_mode = "plain" if args.plain_context else "financial"
    sessions = defaultdict(list)
    for case in cases:
        sessions[case["session_group"]].append(case)

    records = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            if (
                result["dataset_sha256"] != dataset_hash
                or result["model"] != pipeline.settings.siliconflow_model_name
                or result["thinking"] != pipeline.settings.siliconflow_enable_thinking
                or result.get("context_mode", "plain") != context_mode
            ):
                raise ValueError("The resume file belongs to a different dataset, model configuration, or context mode.")
            records[result["id"]] = result

    capture_retrieval(pipeline)
    service = ChatService(pipeline.rag_chain, pipeline.rewrite_chain)
    slots = asyncio.Semaphore(args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8", newline="\n") as output:
        async def run_session(session):
            async with slots:
                history = []
                for case in session:
                    result = records.get(case["id"])
                    if result is None or args.retry_errors and result["status"] != "ok":
                        result = await evaluate_case(service, case, history, pipeline.settings, dataset_hash, context_mode)
                        output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                        output.flush()
                        records[case["id"]] = result
                        print(
                            f"{len(records)}/{len(cases)} {case['id']} {result['status']} "
                            f"{result['elapsed_seconds']:.2f}s {result.get('error_type', '')}",
                            flush=True,
                        )
                    if result["status"] == "ok":
                        history.extend([HumanMessage(content=case["question"]), AIMessage(content=result["answer"])])

        await asyncio.gather(*(run_session(session) for session in sessions.values()))
    if any(result["status"] != "ok" for result in records.values()):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument("--output", type=Path, default=HERE / "results.jsonl")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--plain-context", action="store_true", help="Save a baseline without financial table labels.")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    with tracing_context(enabled=False):
        from rag_project.retrieval import pipeline

        if args.plain_context:
            pipeline.financial_tables = FinancialTableContext({})
        asyncio.run(run(args, pipeline))


if __name__ == "__main__":
    main()
