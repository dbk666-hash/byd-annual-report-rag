# 比亚迪多年度问答测试集（50 题）

题集基于 CFQA 改编版 BYD50 的 50 个原始考查目标，保留题目编号、题型和 CFQA 来源编号。证据取自项目的 2021–2025 年比亚迪年报。两道 2026 年题用于测试当前语料缺少整份年报时的回答。

[题目版](questions.md) 适合在 Swagger 中逐题输入。[JSONL 评测集](questions.jsonl) 随题提供参考答案、关键值和证据。

| 用例类型 | 数量 | 测试内容 |
| --- | ---: | --- |
| 单年 | 40 | 年份筛选、财务数值、报告口径，以及年报明确披露的否定事实 |
| 跨年 | 6 | 两份年报的证据、单位换算和可比口径 |
| 同会话追问 | 2 | 从历史恢复公司、年份和所问指标 |
| 资料不足 | 2 | 说明证据缺失，避免混用其他年度或季度的数据 |

## 在 FastAPI 中使用

1. 逐行读取 [questions.jsonl](questions.jsonl)。按 `session_group` 建会话，每个组调用一次 `POST /api/sessions?title=...`，共 48 个会话。
2. 向 `POST /api/chat/stream` 发送 `session_id` 和该行的 `question`，读完文本流再记录回答。48 个会话共发送 50 道题。
3. 第 029 题复用第 024 题的会话，第 033 题复用第 032 题的会话。等前一题的响应流结束后再追问，因为接口在流结束前保存消息。实际请求使用 JSONL 中的原始 `question`，`standalone_question` 用于核对改写效果。
4. 作答后再用 `reference_answer`、`required_points` 和 `evidence` 评分。这样可以同时检查阅读理解、检索和会话改写。

## 评分

- 数值按 `reference_values` 的年份、指标和单位核对。等价的元、万元、亿元表达均可接受。整数人数、股数按精确值判，比例按题目所需小数位判，并区分同比百分比与百分点。
- 跨年题检查每个年份的证据。第 047 题使用各份年报的当年每股收益，2025 年年报还列有按调整后股数重新计算的 2023 年比较值。
- 证据中的 `pdf_page` 是从 1 开始的 PDF 物理页序，`page_label` 对应当前系统返回的页码标签。经核实能支持结论的其他等价页也可接受。
- 第 001、002 题的「无」有年报证据，按可回答题评分。第 031、050 题接受说明当前资料不足且不给出臆测值的回答。

制作时校验了 50 道题的请求格式、48 个会话分组和 72 条证据所在页，并复算了涉及增长、差额和比例的参考值。使用 FastAPI TestClient、内存 SQLite 和模型替身，将全部 50 题按会话分组走通了流式接口。

## 固定上下文复测

按[项目配置](../../README.md#本地运行)准备五份年报与 Chroma 索引。先在仓库目录创建 `$ragPython`，然后执行以下 PowerShell 命令。

```powershell
Push-Location ..
& $ragPython -B -m rag_project.eval.byd50_current.run_evaluation --plain-context --output rag_project/eval/byd50_current/results_baseline.jsonl
& $ragPython -B -m rag_project.eval.byd50_current.run_frozen_context_evaluation --baseline rag_project/eval/byd50_current/results_baseline.jsonl
& $ragPython -B -m rag_project.eval.byd50_current.run_frozen_context_evaluation --baseline rag_project/eval/byd50_current/results_baseline.jsonl --financial-context
Pop-Location
```

首条命令走问答链并保存原始 Top 5、扩展片段和回答。后两条命令复用这些片段和追问历史，对比 GLM 的原始上下文与财务表格补标。每轮固定上下文复测包含 48 次模型生成和 2 道应用固定拒答。同名结果文件用于断点续跑，追加 `--retry-errors` 可补跑失败题。

仓库提供[原始检索评测](evaluation_report.md)、[4B 与 GLM 对照](glm_frozen_comparison.md)和[财务上下文优化复测](glm_financial_context_comparison.md)的公开报告与逐题评分。含完整模型答案、对话历史和年报片段的运行日志由脚本保存在本地。

来源为 CFQA 的 `dataset/split_by_year/split_by_year_test.json`（blob `ebb3b7ac5e18741534677bdd3dba9a5b3dcb49ce`）及用户提供的 BYD50 v1 本地改编题集。本文件用于当前 RAG 的本地评测。 [CFQA 原仓库](https://github.com/ygan/CFQA) · [MIT 许可](LICENSE)
