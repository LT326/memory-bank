# Memory Bank

[![CI](https://github.com/LT326/memory-bank/actions/workflows/ci.yml/badge.svg)](https://github.com/LT326/memory-bank/actions/workflows/ci.yml)

一个「聊 100 轮也不会忘记第 1 轮细节」的长期陪伴型 AI：三层记忆（短期窗口 + 原子事实档案 + 情景检索）+ 混合检索（dense + 中文 BM25 + 标识符 BM25）+ 遗忘更新（冲突消解 / 软删除 / stale 传播）+ 记忆反思 + 全中文可视化面板。后端 FastAPI + PostgreSQL + Milvus，前端 Vue 3 + Vite，外部模型使用 DeepSeek 与阿里云百炼。

## 核心特性

- **短期记忆**：8 轮窗口 + 滚动摘要（每 4 轮触发、上限 400 token、溢出 5 次后全量重摘；stale 时强制从原文重算）。
- **长期记忆（原子事实档案）**：`facts` 表以 `(subject, predicate, object)` 结构化存储，active 行有部分唯一索引；`single / multi / set` cardinality 规则 + LLM 裁决完成更新与冲突消解；旧事实软删除（`superseded` / `retracted`），可回答「你以前不是……吗」；每条事实带证据轮。
- **情景记忆**：Milvus v2.6.27 中 chunk 与 fact 共用 `pk` 空间；双 BM25 字段（`chinese` 分词 + `text_raw` standard analyzer 承载订单号/冷门英文名）+ 1024 维 dense（COSINE）；三路分路召回（每路按 `kind` 配额：chunk 候选 + fact 每路 top-3）→ 加权 RRF → 余弦下限门槛（`0.34`）→ 时间有界乘性加分（`α=0.4`）→ top-5。
- **原文不复活被否认的旧事实**：软删除后，召回的旧原文 chunk 会实时反查 facts 并带上「⚠️ 该轮部分信息已被用户后续否认/更新」标注；摘要与反思画像通过 `stale` 标记 + 重算入队保证旧内容不复活。
- **记忆反思画像**：每 10 轮触发一次（增量 = 上一版画像 + 新原文；每 5 版或上一版 stale 时从全量原文重算），保留历史版本供查看。
- **Prompt 组装**：七段式 system + 第 7.5 段 `latest_reminder`（注入当前日期，让模型理解「昨天 / 上周」）；冲突优先级写死 **档案 > 检索原文 > 摘要**。
- **实时与可视化**：`/api/chat` POST SSE 逐字流式（`reasoning_content` 折叠为「思考中… / 已思考 X.X 秒」）；`/api/memory/events` SSE 推送 `memory_updated`；右侧面板五个 Tab（用户档案、短期记忆、情景检索、反思画像、人设设置）由事件驱动刷新。
- **记忆流水线**：turn 级 stage（`embed → extract → resolve → fact_index`）幂等 + 心跳 + 重放；`memory_jobs` 双重部分唯一索引防重复入队；失败/部分失败可在面板一键重试。
- **评测与可靠性**：合成评测集（dev 12 对话 111 轮 / 43 查询 + held-out 1 对话 6 轮 / 10 查询）、7 条回归断言、8 个死代码机制开/关差异检测、60 轮压测（注入 token 上限、第 30 轮强杀重启不丢不重、摘要长度/重复度有界、成本按时段记账）、`pg_dump -Fc` + JSON 备份与临时库恢复演练。

## 架构总览

```
浏览器（Vue 3 + Vite，127.0.0.1:5173）
   │  /api/*（Vite 同源 proxy，后端不开 CORS）
   ▼
FastAPI（127.0.0.1:8000，app/main.py）
   ├─ /api/chat、/api/memory/*、/api/persona、/api/debug/last-turn、/api/health
   ├─ 后台常驻记忆 worker（app/memory/pipeline.py）
   ├─ 启动时后台自动备份（pg_dump -Fc + JSON）
   │
   ├──► PostgreSQL 16（mb-postgres，127.0.0.1:15432→5432）
   │       sessions / turns / messages / chunks / facts /
   │       summaries / reflections / memory_jobs / persona
   │       ← 原始对话是唯一真相源；其余都是可重建的派生视图
   │
   ├──► Milvus v2.6.27 standalone（mb-milvus，127.0.0.1:19530）
   │       chunks + active facts；dense(1024, COSINE) + sparse(chinese BM25) + sparse_raw(standard BM25)
   │
   ├──► DeepSeek（deepseek-flash，主聊天 + 改写/抽取/裁决/摘要/反思）
   └──► 阿里云百炼（text-embedding-v4，1024 维，单次最多 10 行）
```

## 技术栈与端口

| 组件 | 版本 / 说明 | 监听 |
|---|---|---|
| 后端 | Python 3.12、FastAPI 0.166.0、uvicorn 0.56.0、psycopg 3.3.10（异步）、pymilvus 2.6.18、pydantic 2.x | `127.0.0.1:8000` |
| 前端 | Vue 3.5.47、Vite 8.4.4、TypeScript 5.9.3、Vitest 5.1.2、happy-dom（无组件库 / 路由 / Pinia） | dev `127.0.0.1:5173`，preview `127.0.0.1:4173` |
| PostgreSQL | `postgres:16.16`，容器 `mb-postgres`（compose 项目 `memory-bank`） | `127.0.0.1:15432` → 容器 `5432` |
| Milvus | `milvusdb/milvus:v2.6.27` + etcd + MinIO，容器 `mb-milvus` / `mb-milvus-etcd` / `mb-milvus-minio` | `127.0.0.1:19530`（9091 不对主机映射） |
| 外部模型 | DeepSeek `deepseek-flash`；百炼 `text-embedding-v4` | 需外网与两个 API Key |

所有服务只绑定本机回环地址；数据卷挂载在仓库内 `./data/`（已 `.gitignore`）：`data/postgres`、`data/milvus`、`data/etcd`、`data/minio`、`data/backups`。

## 快速开始（本机开发）

### 环境要求

- Windows 11 / WSL2 + Docker Desktop（开发与验证环境；Compose v2）。Linux/macOS 需自行准备 Docker 与等价工具链（本项目未单独验证）。
- [uv](https://docs.astral.sh/uv/)：自动下载并管理 Python 3.12（`backend/.python-version` = `3.12`）。
- Node.js `>=22.12`（`frontend/.nvmrc` = `22`）与 npm。
- 可访问 DeepSeek 与阿里云百炼的 API Key。
- 本机空闲端口：`8000`、`5173`、`4173`（前端）、`15432`、`19530`。

### 1. 克隆并配置 `.env`

```bash
git clone https://github.com/LT326/memory-bank.git
cd memory-bank
cp .env.example .env    # Windows cmd 可用 copy .env.example .env
```

编辑 `.env`，至少填写：

```dotenv
DEEPSEEK_API_KEY=你的 DeepSeek Key
DASHSCOPE_API_KEY=你的百炼 Key
POSTGRES_PASSWORD=你的数据库管理员口令
MB_APP_PASSWORD=你的应用账号口令
DATABASE_URL=postgresql+psycopg://mb_app:你的应用账号口令@127.0.0.1:15432/memory_bank
```

> `POSTGRES_PASSWORD` 只被 `docker-compose.yml` 注入 `memory_bank` 管理员角色与初始化脚本使用；后端应用只通过 `DATABASE_URL` 以非 superuser 的 `mb_app` 连接。`.env` 已被 `.gitignore` 忽略，切勿提交。

### 2. 启动 PostgreSQL 与 Milvus

```bash
docker compose up -d
docker ps --filter "name=mb-" --format "{{.Names}} {{.Status}}"
```

期望看到 4 个 `Up` 容器：`mb-milvus-etcd`、`mb-milvus-minio`、`mb-milvus`、`mb-postgres`。Milvus 启动需要十几秒，首次拉取镜像视网络情况可能需要几分钟。

> 若 Windows 上报端口绑定被拒绝（Hyper-V 保留端口段），运行 `netsh int ipv4 show excludedportrange protocol=tcp` 确认；本仓库已避开原方案端口，将 PostgreSQL 主机端口从 55432 改为 15432。

### 3. 同步依赖并初始化

```bash
cd backend
uv sync --frozen
uv run python scripts/init_milvus.py      # 建 collection（chinese BM25 + standard BM25 + dense COSINE）
uv run python scripts/init_pg_role.py     # 建 mb_app 应用角色并授权（幂等）
uv run alembic upgrade head               # 执行 0001–0007 迁移
```

说明：`init_milvus.py` 幂等（collection 已存在会跳过；analyzer 与 BM25 Function 只能在建表时定义，需重建时请手工 drop collection）；`init_pg_role.py` 以管理员 `memory_bank` 执行，幂等可重跑，因此应在 `alembic upgrade head` 之前运行。

### 4. 启动后端与前端

终端 A（后端，含记忆 worker 与启动自动备份）：

```bash
cd backend
uv run python -m app.main
```

终端 B（前端开发服务器）：

```bash
cd frontend
npm ci
npm run dev
```

浏览器打开 <http://127.0.0.1:5173/>，即可在左侧聊天、右侧五 Tab 查看档案 / 短期记忆 / 情景检索 / 反思画像 / 人设设置。前端通过 Vite 同源 proxy 把 `/api` 转发到 `http://127.0.0.1:8000`（`VITE_PROXY_TARGET` 可覆盖）。

检查服务状态：

```bash
curl http://127.0.0.1:8000/api/health
```

正常返回 HTTP 200 与 `{ "status": "ok" | "degraded", "checks": {...} }`；外部依赖不可用时返回 `degraded` 但不 500。

### 部署形态（前端生产构建）

后端**不加 CORS、不托管前端 `dist`**（见 `docs/开发文档.md` §C V64）。前端生产化部署方式：

1. `cd frontend && npm ci && npm run build` 生成 `frontend/dist/`；
2. 用任意静态服务器托管 `dist/`，并把同源 `/api` 反向代理到 `http://127.0.0.1:8000`（保持与开发相同的同源路径，SSE 不缓冲）。

`npm run preview` 只用做本机验证构建产物：它固定监听 `127.0.0.1:4173`，同样带 `/api` proxy 到后端。本项目按单用户本机使用设计，未内置登录鉴权；不要将后端或数据库端口直接暴露到公网。

## 评测结果

### 语料与协议

- 语料全部为人工模板合成的中文对话（**不含任何真实聊天**），位于 `eval/corpus/dialogues.jsonl`；标注位于 `eval/labels/facts.jsonl`、`eval/labels/queries.jsonl`。
- dev：12 段对话共 111 轮、43 条检索查询；held-out：1 段对话 6 轮、10 条查询，**不参与任何调参，仅报数**。
- 抽取/消解/检索/摘要/反思均走真实链路（真 PostgreSQL + 真 Milvus + 真 DeepSeek + 真百炼）；评测会话使用 `__eval__:*` 前缀并在 `finally` 清理、断言残留 0，不触碰既有数据与原 persona。
- 参数标定只使用 dev 切分（`--calibrate --split dev`）；所有最终运行日期均为 **2026-12-17**，原始 JSON 保存在本机 `data/eval/<run_id>-<split>.json`（标定运行为 `<run_id>-calibrate-<split>.json`；`data/` 被忽略，未入库；摘要与完整明细见 [docs/spike-results.md](docs/spike-results.md)）。
- 项目按设计 v1.7 从零实现，未经历 v1.4→v1.5 打分改动，因此没有那组历史前后对比数据，不伪造对比表。
- 抽取相关指标使用 `temperature=0` 非思考辅助调用；LLM 抽取存在轻微随机波动，回归与死代码结论在多次复跑中稳定。

### 计算参数标定（dev，`20261217-131610`，S7 分布）

| 样本 | n | min | median | max |
|---|---:|---:|---:|---:|
| 相关候选余弦 | 70 | 0.3416 | 0.6644 | 0.8411 |
| 不相关候选余弦 | 401 | 0.1263 | 0.3613 | 0.8970 |

- `dense=miss` 单独计数：7（不计入余弦分布）。
- 在可行性约束（7 回归 + V43 通过、floor/α 开/关差异 > 0）下最大化 balanced accuracy，选定 **`RETRIEVE_COSINE_FLOOR=0.34`**（balanced accuracy=0.7219）。
- `TIME_BOOST_ALPHA` 网格 `0.3 / 0.4 / 0.5` 时间类 hit@1 均 1.000（n=5）且回归通过，并列保持 **`0.4`**。
- 标定值同步写入 `.env.example`，新克隆可直接复现。

### Dev 最终结果（`20261217-131950`，运行 / 日期 / 时段见下表）

| 指标 | 结果 | n | 运行 / 日期 / 时段 | 备注 |
|---|---|---:|---|---|
| 抽取 micro precision / recall | 1.000 / 0.991 | n_expected=107, n_actual=106 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | tp=106, fp=0, fn=1 |
| 抽取 macro precision / recall | 1.000 / 0.983 | n=12 对话 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 空-空对话按完美弃权 |
| 误记率（负例被记 active） | 0.000 | 0/81 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 空预期轮 73 + 被否定/替代旧事实 8 |
| 检索 profile 档 hit@1 / hit@k(5) | 0.346 / 0.731 | n=26 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 目标 fact 进入档案段比例 0.962 |
| 检索 chunk 档 hit@1 / hit@k(5) | 0.765 / 1.000 | n=17 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 目标轮 chunk 命中 |
| no-profile `full` retrieval_any hit@1 / hit@k(5) | 0.884 / 1.000 | n=43 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 验收 1、3 均 3/3 命中且 rank=1 |
| no-profile `pinned-only` retrieval_any hit@1 / hit@k(5) | 0.884 / 1.000 | n=43 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | `pinned-only` profile hit@1 / hit@k = 0.077 / 0.154（n=26） |
| V40：无 dense 命中却进 top-5 占比 | 0.011 | 2/186 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 标定前 0/215 |
| V42：时间表达式规则命中率 | 0.800 | 4/5 | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 1 条复杂表达走 LLM 改写 |
| V43：订单号两种写法最终 top-k hit@1 | 通过 | n=3 订单号查询（另 1 条冷门英文名） | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | `SKU-20261208-A7` / `SKU20261208A7` / `d08_id_content` 均 hit@1；`Balatro` rank=1 |
| 7 条回归断言 | 7/7 PASS | — | `20261217-131950` / 2026-12-17 / 未记录（未纳入成本核算） | 软删除标注、stale、时间、mid-rank、fact_81、chunk 配额、标识符 |

### Held-out 报数（`20261217-132454`，不参与调参）

| 指标 | 结果 | n | 运行 / 日期 / 时段 | 备注 |
|---|---|---:|---|---|
| 抽取 micro precision / recall | 1.000 / 1.000 | n_expected=5, n_actual=5 | `20261217-132454` / 2026-12-17 / 未记录（未纳入成本核算） | 仅报数 |
| 误记率 | 0.000 | 0/3 | `20261217-132454` / 2026-12-17 / 未记录（未纳入成本核算） | 仅报数 |
| 检索 profile 档 hit@1 / hit@k(5) | 0.167 / 1.000 | n=6 | `20261217-132454` / 2026-12-17 / 未记录（未纳入成本核算） | LLM 抽取有轻微波动（另次运行 `20261217-132348` 出现 fp=1、profile hit@k=0.833） |
| 检索 chunk 档 hit@1 / hit@k(5) | 0.750 / 1.000 | n=4 | `20261217-132454` / 2026-12-17 / 未记录（未纳入成本核算） | 仅报数 |
| no-profile `full` / `pinned-only` retrieval_any hit@1 / hit@k(5) | 0.800 / 1.000 | n=10 查询 | `20261217-132454` / 2026-12-17 / 未记录（未纳入成本核算） | 仅报数，不参与拟合 |
| V40 dense=miss 进 top-5 | 0.000 | 0/34 | `20261217-132454` / 2026-12-17 / 未记录（未纳入成本核算） | V42 1/1 |

### 死代码开/关差异比例（dev `20261217-131950`，8/8 均 > 0）

| 机制 | 差异比例 | changed / n | 说明 |
|---|---:|---:|---|
| `cosine_floor`（0.34 vs 关闭） | 0.535 | 23/43 | 余弦门槛影响最终 top-k |
| `time_boost_alpha`（0.4 vs 0） | 0.047 | 2/43 | 时间区间加分 |
| `vocab_interception` | 0.500 | 2/4 | 4 条探针候选（2 合法 + 2 表外） |
| `stale_annotation` | 0.140 | 6/43 | 关闭召回否认标注 |
| `summary_reextract` | 0.047 | 2/43 | 关闭 stale 摘要全量重摘触发 |
| `sparse_raw_path` | 0.023 | 1/43 | 关闭第三路标识符 BM25 |
| `fact_quota` | 0.116 | 5/43 | fact 候选配额由 3 改为 10 |
| `fact_index_stage` | 0.814 | 35/43 | 关闭 fact 索引写入 |

### 60 轮压测（`20261217-143451`，全时段：高峰）

| 断言 | 结果 | 样本 / 明细 | 运行 / 日期 / 时段 |
|---|---|---|---|
| 每轮注入 token 有上限且不膨胀 | PASS | peak=865 ≤ 上限 1187；R10=223 / R30=391 / R60=654；31–45 vs 46–60 峰值增长 1.143、中位增长 1.177（均 ≤1.2） | `20261217-143451` / 2026-12-17 / 全高峰 |
| 第 30 轮 kill 进程后重启不丢不重 | PASS | 恢复耗时 5.97s；chunk/fact/Milvus 一致性全部通过，无重复 active 三元组，第 31–60 轮继续完成 | `20261217-143451` / 2026-12-17 / 全高峰 |
| 摘要长度 ≤ 400 token | PASS | 14 版摘要：实际 `completion_tokens` 最大 214；保守字符估计诊断最大 297 | `20261217-143451` / 2026-12-17 / 全高峰 |
| 摘要重复度有界 | PASS | 相邻版本字符 bigram 重合率最大 0.878（≤0.9）；无连续 3 版相同 | `20261217-143451` / 2026-12-17 / 全高峰 |
| 硬验收 1–5 关键状态 | 5/5 PASS | 跨轮记忆、否定后旧事实不复活且 chunk 带标注、情景召回、订单号/冷门英文名检索、`/api/debug/last-turn` 快照可读 | `20261217-143451` / 2026-12-17 / 全高峰 |
| 成本估算 | ¥0.2205 | 203 次调用（rewrite 60 / chat_main 60 / extract 60 / summarize 14 / reflect 8 / resolve 1）；prompt 94,875 + completion 6,681 tokens | `20261217-143451` / 2026-12-17 / 全高峰 |

> 成本口径说明：按 `eval/soak.py` 顶部**估算假设价**（CNY / 百万 token：输入 2.0、输出 8.0、缓存命中 0.5；北京时间 00:30–08:30 闲时五折，其余高峰；假设日期 2026-12-17），最终运行全部落在高峰时段，**不是官方账单**，实际以 DeepSeek 官方定价页为准。

### 恢复演练（`20261217-170025`）

| 检查 | 结果 | 明细（含样本量） | 运行 / 日期 / 时段 |
|---|---|---|---|
| 备份 dump 可恢复 | PASS | dump 38,825 bytes；临时库 `pg_restore` 后各表行数与备份前一致：sessions 12 / turns 111 / messages 222 / chunks 111 / facts 113 / summaries 2 / reflections 2 / persona 1；`alembic_version=0007` | `20261217-170025` / 2026-12-17 / 未记录（未纳入成本核算） |
| Milvus 从 PG 重建 | PASS | 临时 collection 重建 chunks 111 + active facts 105 = 216 实体，与临时库一致 | `20261217-170025` / 2026-12-17 / 未记录（未纳入成本核算） |
| 恢复后 eval 一致 | PASS | 基线 vs 恢复后确定性 eval 逐字段 diff=0（两份 JSON 逐字节相同，182,263 bytes），7 条回归全 PASS | `20261217-170025` / 2026-12-17 / 未记录（未纳入成本核算） |
| 隔离与零改动 | PASS | 临时库 `memory_bank_drill_*` 与临时 collection 全部清理（4 项 dropped）；正式库与正式 collection 前后快照相等 | `20261217-170025` / 2026-12-17 / 未记录（未纳入成本核算） |

> 恢复演练默认在临时源库灌入 T6.1 dev 合成语料与标注的确定性夹具（无 LLM、仅查询向量化调用 embedding），再导出 dump 并回放到临时目标库，因此可逐字段/逐字节比对；它也支持 `--dump <path>` 回放已有正式备份。详见 `docs/spike-results.md` §T6.6。

## 测试与质量门禁

### 本地常用命令

工作目录约定：后端 / 脚本在 `backend/`，前端在 `frontend/`，仓库根执行 `docker compose` 与 `git`。

```bash
# 后端单测（全 mock、不读 .env、不连服务；默认排除 pg 标记的真实库用例）
cd backend && uv run pytest -q
# 真实 PostgreSQL 语义用例（可选，需本地库已启动且 .env 可用）
cd backend && uv run pytest -q -m pg

# 后端代码风格
cd backend && uv run ruff check . && uv run ruff format --check .

# 前端类型检查 / 单测 / 构建（全 mock，不连服务）
cd frontend && npm run typecheck && npm run test && npm run build
```

### 冒烟探针（真服务 / 真模型，按需运行）

```bash
# 浏览器端到端冒烟（playwright-core 驱动系统 Edge；会自动复用或拉起后端与 Vite dev）
cd frontend && node scripts/smoke.mjs --probe skeleton|chat|profile|search|memory|events

# 后端各阶段探针（真 PG / Milvus / DeepSeek / 百炼）
cd backend && uv run python scripts/smoke_test.py --probe deepseek
cd backend && uv run python scripts/smoke_bm25.py
```

冒烟与探针会产生临时会话/数据并在结束时清理并断言残留 0；需要真实 `.env` Key 与已启动的容器。

### CI（GitHub Actions）

工作流见 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)，在 `push` 到 `main` 和所有 PR 触发，**零 Secret**：不读 `.env`，不连 PG/Milvus/LLM/百炼，不起 Postgres service。三个 job：

| job | 内容 |
|---|---|
| `backend` | `uv sync --frozen` → `ruff check .` → `ruff format --check .` → mypy（`mypy app`，advisory：类型错误仅报告不阻断，工具缺失/运行失败会失败）→ `pytest -q`（全 mock） |
| `security` | gitleaks `fetch-depth: 0` 全历史扫描（固定版本 + SHA256 校验）→ bandit（`app` + `scripts`，medium+，审阅后跳过静态 SQL 误报 B608）→ pip-audit（审计 `uv.lock` 导出的 50 个 pinned 依赖，OSV；当前显式忽略 4 个上游无修复版本的 orjson PYSEC，待上游修复后移除） |
| `frontend` | `actions/setup-node` + `.nvmrc`（Node 22）→ `npm ci` → `npm audit --audit-level=high` → `npm run typecheck` → `npm run test`（Vitest）→ `npm run build` |

actions 与 uv 版本均已精确 pin（commit SHA 或精确版本号）。CI 徽章位于本 README 顶部。

## 常用运维 / 调试命令

```bash
# 手动备份（pg_dump -Fc + 四表 JSON 导出；默认写入 BACKUP_DIR，保留策略：最近 14 天每天最后一份 ∪ 最近 10 次）
cd backend && uv run python scripts/backup.py --trigger manual
cd backend && uv run python scripts/backup.py --trigger manual --dry-run

# 恢复演练（临时库 + 临时 Milvus collection；不会写正式库/正式 collection）
cd backend && uv run python scripts/restore_drill.py
cd backend && uv run python scripts/restore_drill.py --dump ../data/backups/memory-bank-<时间戳>.dump

# 重建派生视图；--only index 只重切 chunk 与重灌 active facts 索引（不清 stale），--only facts 只重灌 active facts 索引（不重跑 LLM 抽取/消解），--only summary 重算摘要/反思
cd backend && uv run python scripts/rebuild.py --only index

# 评测：语料/标注校验（不需要服务）；完整评测与标定（需空库/空 collection + 真 Key，结束后清理）
cd backend && uv run python ../eval/metrics.py --validate
cd backend && uv run python ../eval/metrics.py --run --split dev
cd backend && uv run python ../eval/metrics.py --run --split heldout
cd backend && uv run python ../eval/metrics.py --calibrate --split dev

# 60 轮压测（需空库/空 collection + 真 Key；第 30 轮 kill/重启，结束后清理 __soak__:* 数据）
cd backend && uv run python ../eval/soak.py --turns 60 --kill-at 30
```

说明：`/api/memory/events` 与 `/api/chat` 均为 SSE；`/api/debug/last-turn` 返回最近一轮完整 prompt 快照（不落库、重启后清空）；启动时会自动执行一次后台备份（失败只告警，不影响启动）。

## 目录结构

```
.
├── backend/
│   ├── app/                 # FastAPI 入口与核心模块：config / db / clients / events / prompt / predicates ...
│   │   └── memory/          # short_term / profile / episodic / reflection / jobs / pipeline
│   ├── alembic/versions/    # 0001–0007 迁移（表、索引、persona 种子）
│   ├── scripts/             # init_milvus / init_pg_role / backup / rebuild / restore_drill / smoke_*
│   ├── tests/               # pytest 纯单测（全 mock）+ test_schema.py（@pytest.mark.pg）
│   ├── pyproject.toml / uv.lock / .python-version
├── eval/
│   ├── corpus/dialogues.jsonl   # 合成对话语料
│   ├── labels/                  # facts / queries 标注
│   ├── metrics.py               # 评测驱动、指标、回归断言、死代码检测、标定
│   └── soak.py                  # 60 轮压测、重启恢复、摘要/成本断言
├── frontend/
│   ├── src/                     # Vue 3 聊天区 + 五 Tab 面板 + SSE / 状态管理 / 样式
│   ├── scripts/smoke.mjs        # 浏览器端到端冒烟探针
│   └── package.json / package-lock.json / .nvmrc / vite.config.ts
├── docs/
│   ├── 开发文档.md              # 任务卡执行清单 + §C 待验证清单（决策记录）
│   └── spike-results.md         # 各步骤验收输出、评测与演练证据
├── .github/workflows/ci.yml     # CI：backend / security / frontend 三 job
├── docker-compose.yml           # Milvus v2.6.27 三件套 + PostgreSQL 16.16
├── .env.example                 # 环境变量模板（无密钥）
└── 搭建方案.md                  # v1.7 冻结设计
```

## 安全与隐私

- `.env`、`data/`、备份 dump、日志、构建产物均在 `.gitignore` 中；仓库不包含任何真实密钥或真实聊天内容。
- API Key 只存在于本地 `.env`；`.env.example` 只有占位符。
- PostgreSQL、Milvus、后端与前端开发服务器全部只监听 `127.0.0.1`；应用数据库账号 `mb_app` 为非 superuser 角色，管理员 `memory_bank` 仅用于初始化与备份/恢复演练。
- 评测与压测强制关闭辅助调用思考模式，数据使用专用前缀隔离并在 `finally` 清理，断言残留 0。
- 公开仓库前已用 gitleaks 扫描完整历史（0 泄漏），CI security job 持续扫描全历史、运行 bandit 与 pip-audit。

## 已知边界与后续

- **LLM 波动**：抽取/摘要/反思走真实模型，temperature=0 仍可能有轻微抖动（见 held-out 两次运行差异）；回归断言与死代码结论稳定。
- **合成评测集规模有限**：dev 12 对话 / 111 轮 / 43 查询、held-out 10 查询，指标带 n 解读，不代表开放域泛化。
- **时间表达式解析**：确定性规则覆盖有限词表；不在词表的变体交给 LLM 改写兜底，子串匹配存在已知边界（`docs/开发文档.md` §C V42，已作为 v1.7 已知边界接受）。
- **stale 溯源单值 / chunk 加固**：`summaries` / `reflections` 的 `stale_reason` 当前只记录单个 fact id（V29）；chunk 侧暂无 `recall_count` 加固字段（V34①）；两者已作为 v1.7 已知边界接受（防霸榜依靠门槛 + kind 配额）。
- **CI 范围**：不启动 PostgreSQL service、不做 docker-build（§13.2 可选进阶，一期不做）；mypy 只 advisory；`npm ci` 输出 5 个 moderate npm audit 提示（均来自 devDependency `@vue/test-utils` 测试链，修复建议是降级旧版，不强制执行），前端 CI 使用 `npm audit --audit-level=high` 门禁（阻断 high/critical、容忍 moderate）；security job 显式忽略 `orjson 3.13.0` 4 个上游无修复版本 PYSEC（`PYSEC-2026-4403/4404/4405/4406`，随 `pymilvus 2.6.18` 传递引入），待上游修复后移除。
- **单用户本机形态**：无登录鉴权、无多租户；如需公网部署请自行在前面加认证与反向代理/HTTPS，并评估备份加密与密钥托管。

## 文档索引

- [搭建方案.md](搭建方案.md)：v1.7 冻结设计（三层记忆、检索、冲突消解、流水线、验收口径）。
- [docs/架构与面试要点.md](docs/架构与面试要点.md)：项目架构详解、数据模型、设计取舍与面试问答。
- [docs/开发文档.md](docs/开发文档.md)：Step 1–7 任务卡、验收命令与 §C 决策记录（V1–V84）。
- [docs/spike-results.md](docs/spike-results.md)：各步骤真实验收输出、S1–S7 前置实验、评测/压测/备份/恢复演练证据。
