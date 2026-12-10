"""Measure one request through the existing RAG service from the project parent directory."""

import argparse
import asyncio
from contextlib import ExitStack
from functools import wraps
from time import perf_counter
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langsmith import tracing_context

from rag_project.services.chat_service import ChatService


class ModelTimer(BaseCallbackHandler):
    run_inline = True

    def __init__(self):
        self.started = None

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.started = perf_counter()


async def profile(pipeline, question, history):
    timings = {}
    model_timer = ModelTimer()
    service = ChatService(
        pipeline.rag_chain.with_config(callbacks=[model_timer]), pipeline.rewrite_chain
    )

    def time_call(obj, method_name, label):
        method = getattr(obj, method_name)

        @wraps(method)
        def measured(*args, **kwargs):
            started = perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                timings[label] = timings.get(label, 0) + perf_counter() - started

        return patch.object(obj, method_name, measured)

    prepare = "改写和输入准备" if history else "输入准备（跳过改写）"
    ranking = "检索与重排合计"
    expansion = "Chunk Expansion"
    stages = [
        (service, "_prepare_input", prepare),
        (pipeline, "retrieve_ranked_documents", ranking),
        (type(pipeline.vector_retriever), "_get_relevant_documents", "  Chroma 向量检索（含 Embedding）"),
        (type(pipeline.embeddings), "embed_query", "    查询 Embedding"),
        (type(pipeline.bm25_retriever), "_get_relevant_documents", "  BM25 检索"),
        (type(pipeline.ensemble_retriever), "weighted_reciprocal_rank", "  RRF 融合"),
        (type(pipeline.reranker_model), "predict", "  CrossEncoder 重排"),
        (pipeline, "expand_adjacent_chunks", expansion),
    ]

    first_text = None
    fragments = []
    error = None
    with ExitStack() as stack:
        for obj, method_name, label in stages:
            stack.enter_context(time_call(obj, method_name, label))

        started = perf_counter()
        try:
            async with asyncio.timeout(110):
                async for chunk in service.astream(question, history):
                    if chunk and chunk.strip() and first_text is None:
                        first_text = perf_counter()
                    fragments.append(chunk)
        except Exception as exc:
            error = type(exc).__name__
        ended = perf_counter()

    if first_text is None and error is None:
        error = "EmptyAnswer"

    print("\n阶段耗时（秒，缩进的项目已计入上级）")
    for _, _, label in stages:
        if label in timings:
            print(f"{label}  {timings[label]:.3f}")

    if model_timer.started is not None:
        measured = sum(timings.get(label, 0) for label in (prepare, ranking, expansion))
        before_model = model_timer.started - started
        print(f"模型启动前其他开销（含上下文格式化和 Prompt 组装）  {max(0, before_model - measured):.3f}")
        if first_text is not None:
            print(f"模型启动到首段正文  {first_text - model_timer.started:.3f}")
        else:
            print(f"模型启动到请求结束（未收到正文）  {ended - model_timer.started:.3f}")
    else:
        print("回答模型未启动")

    if first_text is not None:
        print(f"首段正文总等待  {first_text - started:.3f}")
        print(f"首段正文到流结束  {ended - first_text:.3f}")
    print(f"问答服务总耗时  {ended - started:.3f}")

    if fragments:
        print("\n回答\n" + "".join(fragments))
    if error is not None:
        print(f"\n请求未完成（{error}）")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description="测量一次 RAG 问答的分段耗时。")
    parser.add_argument("question", help="当前问题")
    parser.add_argument("--previous-question", help="上一轮问题，用于测量改写")
    parser.add_argument("--previous-answer", help="上一轮已有回答")
    args = parser.parse_args()
    if bool(args.previous_question) != bool(args.previous_answer):
        parser.error("--previous-question 和 --previous-answer 需要一起提供")

    history = []
    if args.previous_question:
        history = [HumanMessage(content=args.previous_question), AIMessage(content=args.previous_answer)]

    with tracing_context(enabled=False):
        started = perf_counter()
        print("正在加载现有检索链和模型客户端…", flush=True)
        from rag_project.retrieval import pipeline

        print(f"独立脚本初始化  {perf_counter() - started:.3f} 秒", flush=True)
        return asyncio.run(profile(pipeline, args.question, history))


if __name__ == "__main__":
    raise SystemExit(main())
