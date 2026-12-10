import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import dotenv
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool


APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR.parent))


@pytest.fixture(scope="session")
def offline_config(tmp_path_factory):
    # Install test settings before importing modules that read .env or create an engine.
    config = ModuleType("rag_project.core.config")
    config.APP_DIR = tmp_path_factory.mktemp("rag-test-assets")
    data_dir = config.APP_DIR / "data"
    data_dir.mkdir()
    for year in range(2021, 2026):
        (data_dir / f"BYD_{year}.pdf").touch()
    config.settings = SimpleNamespace(
        mysql_database_url=SecretStr("sqlite://"),
        mysql_test_database_url=SecretStr("sqlite://"),
        siliconflow_api_key=SecretStr("test-only"),
        siliconflow_base_url="https://example.invalid/v1",
        siliconflow_model_name="Qwen/Qwen3.5-4B",
        siliconflow_enable_thinking=False,
        chroma_path="unused",
        report_pdf_path=None,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, config.__name__, config)
        for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
            patch.setenv(name, "false")
        patch.setattr(dotenv, "load_dotenv", lambda **_: False)
        yield


@pytest.fixture
def db_engine(offline_config, monkeypatch):
    from rag_project.database import database
    from rag_project.models import Base

    # StaticPool shares one memory DB across TestClient worker threads in this test.
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    monkeypatch.setattr(database, "engine", engine)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys = ON")
            Base.metadata.create_all(connection)
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session(db_engine):
    with Session(db_engine) as session:
        yield session


@pytest.fixture
def repository(db_session):
    from rag_project.repositories.chat_repository import ChatRepository

    return ChatRepository(db_session)


@pytest.fixture(scope="session")
def rag_pipeline(offline_config):
    from langchain import chat_models
    from langchain_core.documents import Document
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.runnables import RunnableLambda
    from rag_project.retrieval import annual_reports

    report_pages = {}

    def fake_pdf_loader(file_path, *, mode):
        year = int(Path(file_path).stem.removeprefix("BYD_"))
        texts = [
            f"比亚迪{year}年年报披露营业收入和研发投入。",
            f"比亚迪{year}年年报披露归母净利润。",
            f"比亚迪{year}年推进第五代DM技术。",
        ]
        pages = [
            Document(page_content=text, metadata={"page": i, "page_label": str(i + 1)})
            for i, text in enumerate(texts)
        ]
        report_pages[year] = pages
        return SimpleNamespace(load=lambda: pages)

    def fake_vector_retriever(*, search_type, search_kwargs):
        year = search_kwargs.get("filter", {}).get("year", 2024)
        return RunnableLambda(lambda _: report_pages[year][:1])

    vector_store = SimpleNamespace(as_retriever=fake_vector_retriever)
    reranker = SimpleNamespace(
        predict=lambda pairs, **_: [0.0] * len(pairs),
        tokenizer=SimpleNamespace(encode=lambda text, **_: text),
    )
    model = FakeListChatModel(responses=["测试回答"])

    # Keep the real splitter, BM25, RRF, expansion, prompts and LCEL chains.
    with pytest.MonkeyPatch.context() as patch:
        for name, factory, fake in (
            ("sentence_transformers", "CrossEncoder", reranker),
            ("langchain_huggingface", "HuggingFaceEmbeddings", object()),
            ("langchain_chroma", "Chroma", vector_store),
        ):
            module = ModuleType(name)
            setattr(module, factory, lambda *args, value=fake, **kwargs: value)
            patch.setitem(sys.modules, name, module)
        patch.setattr(annual_reports, "PyPDFLoader", fake_pdf_loader)
        patch.setattr(chat_models, "init_chat_model", lambda **_: model)

        from rag_project.retrieval import pipeline

    pipeline.EXPANSION_CONFIG = replace(pipeline.EXPANSION_CONFIG, debug=False)
    return pipeline


@pytest.fixture
def app(db_engine, rag_pipeline):
    from rag_project.main import app

    return app


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client
