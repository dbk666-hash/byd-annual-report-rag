# 比亚迪年报 RAG 问答后端

基于比亚迪 2021–2025 年年度报告的 RAG 后端，支持按年份检索、跨年对比和多轮追问。FastAPI 提供流式问答和会话接口，MySQL 保存对话记录。默认通过硅基流动调用 `THUDM/GLM-4-9B-0414`。

## 问答流程

```mermaid
flowchart TD
    HTTP["FastAPI 路由"] --> History["HistoryService"]
    History --> Repo["ChatRepository"]
    Repo --> DB["MySQL"]
    HTTP --> Chat["ChatService"]
    Chat --> Rewrite["结合历史改写追问"]
    Rewrite --> Search["按年份检索 · BM25 + Chroma"]
    Search --> RRF["RRF 融合"]
    RRF --> Rank["BGE 重排"]
    Rank --> Expand["Top 5 · 同页 Chunk Expansion"]
    Expand --> Format["财务表头、列年份和金额单位"]
    Format --> LLM["年报证据 + 对话历史 → GLM"]
    LLM --> Response["流式返回"]
```

- 向量检索使用 `BAAI/bge-small-zh-v1.5`，重排使用 `BAAI/bge-reranker-base`。BM25 和向量检索各取 20 条候选，RRF 融合后重排前 20 条，保留 Top 5。
- 当问题明确指定年份时，BM25 和 Chroma 都在对应年报中检索。跨年题为每个有证据的年份保留候选，回答标注所引年报的年份和页码。
- Chunk Expansion 在同一份年报的同一页内扩展，处理文本重叠和章节边界，上下文预算为 2,200 个 BGE tokenizer 估算 Token。
- 上下文格式化从可识别的财务报表补回表名、列年份和单位依据，将单位标在完整金额旁边，例如 `84,287,908千元`。资料不足时，问答链会说明缺失。
- 生成成功后，用户问题和完整回答在同一事务内写入历史记录。

## 本地运行

使用 Python 3.13 和 MySQL。克隆时将本地目录命名为 `rag_project`，以匹配代码中的包名。以下命令从克隆后的目录运行，示例使用 PowerShell。

```powershell
git clone https://github.com/dbk666-hash/byd-annual-report-rag.git rag_project
Set-Location rag_project
python -m venv .venv
$ragPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $ragPython -m pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env` 并填入自己的配置。将年报放在 `data/`，按 `BYD_2021.pdf` 至 `BYD_2025.pdf` 命名。完整的五年评测需要全部五份 PDF，2024 年报是应用启动的必需数据。PDF、Chroma 索引和本机 `.env` 保存在本地。

| 变量 | 用途 |
| --- | --- |
| `SILICONFLOW_API_KEY`、`SILICONFLOW_MODEL_NAME` | 硅基流动密钥和模型标识，模板默认使用 `THUDM/GLM-4-9B-0414`。 |
| `SILICONFLOW_BASE_URL` | 硅基流动的基础地址，支持填写到 `/v1` 或完整的 `/chat/completions` 地址。 |
| `SILICONFLOW_ENABLE_THINKING` | 默认为 `false`。切换到支持思考模式的模型时可按需启用。 |
| `MYSQL_DATABASE_URL` | 应用连接的数据库。连接前先在 MySQL 中创建用于本项目的库。 |
| `MYSQL_DATABASE_PASSWORD`、`MYSQL_TEST_DATABASE_URL` | 现有配置类要求填写的字段。MySQL 连接的密码由 DSN 提供，测试 DSN 用于手动数据库诊断。 |
| `REPORT_PDF_PATH` | 2024 年报的可选路径，默认读取 `data/BYD_2024.pdf`。相对路径以项目目录为基准。 |
| `CHROMA_PATH` | 本地向量索引目录。示例里的 `../chroma_db` 对应项目下的 `chroma_db/`，可直接使用绝对路径。 |

从项目目录的上一级执行一次建表和建索引，再回到项目目录启动服务。向量索引命令用于新建的空索引。首次加载 Embedding 和 Reranker 通常需要下载模型文件，也可以复用本机模型缓存。

```powershell
Push-Location ..
& $ragPython -c "from rag_project.database.database import engine; from rag_project.models import Base; Base.metadata.create_all(engine)"
& $ragPython -m rag_project.retrieval.index_reports --include-2024
Pop-Location
& $ragPython -m uvicorn main:app --reload
```

启动后打开 Swagger UI，先用会话接口取得 `session_id`，再发起问答。 [本地 Swagger UI](http://127.0.0.1:8000/docs)

首次解析的年报页面会缓存在 `data/.rag_cache/`。后续启动复用这些页面并构建内存检索器，PDF 内容变化时会重新解析对应文件。Swagger UI 会在读取完整响应后展示正文，调试逐段输出时可使用支持流式读取的 HTTP 客户端。

已有 2024 年报索引时，从项目目录的上一级运行 `python -m rag_project.retrieval.index_reports`，写入已放到 `data/` 的其他年份。若旧 2024 年报记录还缺少年份字段，可以先预览元数据更新。核对通过后，同一条命令加 `--apply` 即可写入核对结果。

```powershell
Push-Location ..
& $ragPython -m rag_project.retrieval.migrate_2024_metadata --chroma-path rag_project/chroma_db --pdf-path rag_project/data/BYD_2024.pdf
Pop-Location
```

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
| `eval/` | BYD50 题集、固定上下文复测脚本、逐题评分和延迟诊断。 |
| `tests/` | 分模块测试和接口集成测试。 |

测试使用独立的内存 SQLite、合成文档和模型替身，直接验证实际 FastAPI 路由、事务和检索编排。首次验证可从项目目录运行。

```powershell
& $ragPython -B -m pytest -p no:cacheprovider tests
```

当前接口面向本地开发和演示，会话接口暂无鉴权。真实 MySQL、硅基流动和本机索引的运行效果需要在配置完成后验证。

## BYD50 评测

题集覆盖单年、跨年、追问和资料不足四类问题。两道资料不足题使用应用固定拒答，计入严格准确率。忠实率按 48 道可回答题核对实际输入能否支持答案。

| 固定上下文实验 | 严格准确率 | 忠实率 | 模型首段 P50 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B，原上下文 | 48.00% | 27.08% | — |
| GLM-4-9B-0414，原上下文 | 42.00% | 39.58% | 1.24 秒 |
| GLM-4-9B-0414，补标后 | 46.00% | 47.92% | 0.49 秒 |

GLM 补标复测固定原检索与重排结果，共 12 道题的输入增加了财务表格标签。第 024、041 题正确保留了千元，第 049 题仍在亿元换算中出错。两轮延迟来自不同时间的接口调用，按模型阶段计时。旧 4B 的 50 题记录采用问答链计时，5 道同口径补测见模型对照报告。

[50 题题集与复测命令](eval/byd50_current/README.md) · [4B 与 GLM 对照](eval/byd50_current/glm_frozen_comparison.md) · [财务上下文复测及逐题错误](eval/byd50_current/glm_financial_context_comparison.md)
