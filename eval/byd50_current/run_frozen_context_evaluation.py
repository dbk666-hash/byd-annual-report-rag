"""Replay BYD50 with the saved 4B context and the current GLM client."""

import argparse
import ast
import asyncio
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langsmith import tracing_context

from rag_project.core.chat_model import create_chat_model
from rag_project.core.config import settings
from rag_project.retrieval.chunk_expansion import PageChunkIndex
from rag_project.retrieval.financial_context import FinancialTableContext


HERE = Path(__file__).resolve().parent
GLM_MODEL = "THUDM/GLM-4-9B-0414"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_prompt():
    # Read the literal production template without initializing retrieval or its indexes.
    pipeline_path = HERE.parents[1] / "retrieval" / "pipeline.py"
    module = ast.parse(pipeline_path.read_text(encoding="utf-8-sig"))
    assignments = {
        node.targets[0].id: node.value for node in module.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    call = assignments["prompt"]
    if not (isinstance(call, ast.Call) and ast.unparse(call.func) == "ChatPromptTemplate.from_messages"
            and len(call.args) == 1 and not call.keywords and isinstance(call.args[0], ast.List)):
        raise ValueError("Unexpected production prompt declaration.")
    messages = []
    for template in call.args[0].elts:
        if isinstance(template, ast.Tuple):
            messages.append(ast.literal_eval(template))
        elif isinstance(template, ast.Call) and ast.unparse(template.func) == "MessagesPlaceholder":
            messages.append(MessagesPlaceholder(*map(ast.literal_eval, template.args),
                                                **{kw.arg: ast.literal_eval(kw.value) for kw in template.keywords}))
        else:
            raise ValueError("Unexpected production prompt entry.")
    return ChatPromptTemplate.from_messages(messages), ast.literal_eval(assignments["NO_REPORT_CONTEXT"])


def load_financial_context():
    cache_dir = HERE.parents[1] / "data" / ".rag_cache"
    pages = [
        Document.model_validate(page)
        for path in sorted(cache_dir.glob("BYD_*.json"))
        for page in json.loads(path.read_text(encoding="utf-8"))["pages"]
    ]
    if not pages:
        raise ValueError("The saved PDF page cache is required for financial context replay.")
    return FinancialTableContext(PageChunkIndex(pages, []).texts)


def build_cases(model, financial_context=None, baseline_path=None):
    prompt, no_context = load_prompt()
    questions = read_rows(HERE / "questions.jsonl")
    if baseline_path is None:
        original = read_rows(HERE / "results.jsonl")
        replay = read_rows(HERE / "results_retry_2026-12-10.jsonl")
        if replay[:len(original)] != original:
            raise ValueError("The saved retry results do not match the original baseline.")
    else:
        replay = read_rows(baseline_path)
    baseline = {row["id"]: row for row in replay}
    ids = {question["id"] for question in questions}
    if len(questions) != 50 or len(ids) != 50 or ids != set(baseline) or model.model_name != GLM_MODEL:
        raise ValueError("Unexpected dataset, baseline, or default model.")

    cases = []
    plain_context = FinancialTableContext({}) if financial_context else None
    for question in questions:
        key = question["id"]
        previous = baseline[key]
        if (previous["status"] != "ok" or previous["question"] != question["question"]
                or previous["model"] not in {"Qwen/Qwen3.5-4B", GLM_MODEL}
                or previous["thinking"] != settings.siliconflow_enable_thinking):
            raise ValueError(f"Incompatible baseline record for {key}.")
        context = previous["context"]
        fallback = context == no_context
        if not context or fallback == question["answerable"]:
            raise ValueError(f"Unexpected context status for {key}.")
        if financial_context is not None and not fallback:
            docs = [
                Document(page_content=block["text"], metadata={k: v for k, v in block.items() if k != "text"})
                for block in previous["expanded"]
            ]
            if plain_context.format_docs(docs) != context:
                raise ValueError(f"Saved evidence does not reconstruct the baseline context for {key}.")
            context = financial_context.format_docs(docs)
        history = []
        history_id = question.get("depends_on")
        if history_id:
            earlier = baseline[history_id]
            if earlier["status"] != "ok" or not earlier["answer"]:
                raise ValueError(f"Missing previous answer for {key}.")
            history = [HumanMessage(content=earlier["question"]), AIMessage(content=earlier["answer"])]

        messages = prompt.format_messages(question=question["question"], context=context, chat_history=history)
        payload = model._get_request_payload(messages, stream=True)
        payload.pop("model")
        payload.update(payload.pop("extra_body", {}) or {})
        request_hash = sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        cases.append(({
            "id": key, "question": question["question"], "case_type": question["case_type"],
            "model": model.model_name, "thinking": settings.siliconflow_enable_thinking,
            "context": context, "baseline_history_id": history_id,
            "history": [{"role": message.type, "text": message.content} for message in history],
            "request_sha256_without_model": request_hash, "route": "fallback" if fallback else "model",
        }, messages))
    return cases


async def generate(model, case, messages):
    if case["route"] == "fallback":
        return {**case, "status": "ok", "answer": case["context"], "first_text_seconds": None,
                "elapsed_seconds": None, "error_type": None, "http_status": None}

    fragments = []
    first = None
    error_type = None
    http_status = None
    started = perf_counter()
    try:
        async with asyncio.timeout(110):
            async for chunk in model.astream(messages):
                text = chunk.content
                if not isinstance(text, str):
                    raise TypeError("Unexpected stream fragment type.")
                if text.strip() and first is None:
                    first = round(perf_counter() - started, 3)
                fragments.append(text)
        if first is None:
            error_type = "EmptyAnswer"
    except Exception as error:
        error_type = type(error).__name__
        http_status = getattr(error, "status_code", None)
    return {**case, "status": "ok" if error_type is None else "error", "answer": "".join(fragments),
            "first_text_seconds": first, "elapsed_seconds": round(perf_counter() - started, 3),
            "error_type": error_type, "http_status": http_status}


async def run(model, cases, output_path, retry_errors, concurrency):
    existing = {row["id"]: row for row in read_rows(output_path)} if output_path.exists() else {}
    case_index = {case["id"]: case for case, _ in cases}
    for key, row in existing.items():
        case = case_index.get(key)
        if not case or any(row.get(field) != value for field, value in case.items()):
            raise ValueError(f"Incompatible saved result for {key}.")

    slots = asyncio.Semaphore(concurrency)
    billing_block = asyncio.Event()
    with output_path.open("a", encoding="utf-8", newline="\n") as output:
        async def run_case(case, messages):
            key = case["id"]
            async with slots:
                if key in existing and (existing[key]["status"] == "ok" or not retry_errors):
                    return
                if billing_block.is_set() and case["route"] == "model":
                    return
                row = await generate(model, case, messages)
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                existing[key] = row
                if row["http_status"] == 402:
                    billing_block.set()
                print(f"{len(existing)}/50 {key[-3:]} {row['status']} first={row['first_text_seconds']} "
                      f"total={row['elapsed_seconds']} {row['error_type'] or ''} {row['http_status'] or ''}", flush=True)

        await asyncio.gather(*(run_case(case, messages) for case, messages in cases))

    return int(len(existing) != len(cases) or any(row["status"] != "ok" for row in existing.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, help="Complete baseline JSONL from run_evaluation with --plain-context.")
    parser.add_argument("--financial-context", action="store_true", help="Format the saved chunks with financial table labels.")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    output = args.output or HERE / ("glm_financial_context_results.jsonl" if args.financial_context else "glm_frozen_results.jsonl")
    with tracing_context(enabled=False):
        model = create_chat_model()
        financial_context = load_financial_context() if args.financial_context else None
        cases = build_cases(model, financial_context, args.baseline)
        print(f"{model.model_name}: {sum(case['route'] == 'model' for case, _ in cases)} model cases, "
              f"{sum(case['route'] == 'fallback' for case, _ in cases)} fixed refusals.", flush=True)
        return asyncio.run(run(model, cases, output, args.retry_errors, args.concurrency))


if __name__ == "__main__":
    raise SystemExit(main())
