# 比亚迪 2024 年报问答

一个基于比亚迪 2024 年年度报告的 RAG 后端。FastAPI 提供流式问答和会话接口，MySQL 保存对话记录。后续追问会先结合历史改写检索词，回答阶段保留用户原问题。

## 问答流程

```mermaid
flowchart TD
    HTTP["FastAPI 路由"] --> History["HistoryService"]
    History --> Repo["ChatRepository"]
    Repo --> DB["MySQL"]
    HTTP --> Chat["ChatService"]
    Chat --> Search["BM25 + Chroma"]
    Search --> RRF["RRF 融合"]
    RRF --> Rank["BGE 重排"]
    Rank --> Expand["Top 5 · 同页 Chunk Expansion"]
    Expand --> LLM["年报证据 + 对话历史 → DeepSeek"]
    LLM --> Response["流式返回"]
```

- 向量检索使用 `BAAI/bge-small-zh-v1.5`，重排使用 `BAAI/bge-reranker-base`。BM25 和向量检索各取 20 条候选，RRF 融合后重排前 20 条，保留 Top 5。
- Chunk Expansion 对同一来源、同一页内的邻块进行扩展，处理文本重叠和章节边界，并限制上下文长度。Prompt 要求回答依据年报证据，资料不足时说明缺失。
- 生成成功后，用户问题和完整回答在同一事务内写入历史记录。

## 本地运行

使用 Python 3.13 和 MySQL。克隆时将本地目录命名为 `rag_project`，以匹配代码中的包名。以下命令从克隆后的目录运行，示例使用 PowerShell。

```powershell
python -m venv .venv
$ragPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $ragPython -m pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env` 并填入自己的配置。

| 变量 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY`、`MODEL_NAME` | DeepSeek 密钥和模型标识。使用 `deepseek:<你的模型 ID>` 格式，按账号实际可用的模型填写。 |
| `DEEPSEEK_BASE_URL` | DeepSeek 接口地址。 |
| `MYSQL_DATABASE_URL` | 应用连接的数据库。连接前先在 MySQL 中创建用于本项目的库。 |
| `MYSQL_DATABASE_PASSWORD`、`MYSQL_TEST_DATABASE_URL` | 现有配置类要求填写的字段。MySQL 连接的密码由 DSN 提供，测试 DSN 用于手动数据库诊断。 |
| `REPORT_PDF_PATH` | 把年报 PDF 保存到 `data/BYD_2024.pdf`，或者填写本机文件路径。相对路径以项目目录为基准。 |
| `CHROMA_PATH` | 本地向量索引目录。示例里的 `../chroma_db` 对应项目下的 `chroma_db/`，可直接使用绝对路径。 |

从项目目录的上一级执行一次建表和建索引，再回到项目目录启动服务。向量索引命令用于新建的空索引。首次加载 Embedding 和 Reranker 通常需要下载模型文件，也可以复用本机模型缓存。

```powershell
Push-Location ..
& $ragPython -c "from rag_project.database.database import engine; from rag_project.models import Base; Base.metadata.create_all(engine)"
& $ragPython -c "from rag_project.retrieval.pipeline import vector_store, chunks; vector_store.add_documents(chunks, ids=[f'byd2024-{i}' for i in range(len(chunks))])"
Pop-Location
& $ragPython -m uvicorn main:app --reload
```

启动后打开 Swagger UI，先用会话接口取得 `session_id`，再发起问答。 [本地 Swagger UI](http://127.0.0.1:8000/docs)

## 接口

| 方法与路径 | 用途 |
| --- | --- |
| `POST /api/sessions?title=财报问答` | 创建会话，返回 `session_id`。 |
| `POST /api/chat/stream` | 提交包含 `session_id` 和 `question` 的 JSON，以 `text/plain` 流式返回回答。 |
| `GET /api/sessions` | 列出会话。 |
| `GET /api/sessions/{session_id}` | 查看会话详情。 |
| `GET /api/sessions/{session_id}/messages?order=asc&page=1&page_size=10` | 分页查看消息。 |

## 目录与测试

| 目录 | 职责 |
| --- | --- |
| `routers/`、`schemas/` | 定义 HTTP 接口，以及请求和响应结构。 |
| `services/` | 编排问答流程，处理会话、历史和事务。 |
| `repositories/`、`models/`、`database/` | SQL 查询、ORM 映射和数据库会话。 |
| `retrieval/` | 文档切分、混合检索、重排、扩展和 Prompt。 |
| `core/` | 应用配置和日志。 |
| `tests/` | 分模块测试和接口集成测试。 |

测试使用独立的内存 SQLite、合成文档和模型替身，直接验证实际 FastAPI 路由、事务和检索编排。首次验证可从项目目录运行。

```powershell
& $ragPython -B -m pytest -p no:cacheprovider tests
```

当前接口面向本地开发和演示，会话接口暂无鉴权。真实 MySQL、DeepSeek 和本机索引的运行效果需要在配置完成后验证。
