# Spike 结果归档

> 唯一事实源：`搭建方案.md` v1.7（已冻结）。本文件只记录 §A 前置实验与任务卡验收的**实际输出**，不改设计。
> 由执行该实验的任务卡写入，T1.10 汇总归档；S6、S7 由后续任务卡写入。

## §S1 Milvus tag 存在性（T1.3 执行，T1.10 复验）

- 原始执行在 T1.3；本次接手于 T1.5，未掌握当时输出，T1.10 复验如下
- 本机 Docker Desktop 配置的镜像源：`https://13012fb4b01593671e636fa6825b49a3.d.1ms.run`（`~/.docker/daemon.json` 的 `registry-mirrors`）
- 复验：`docker manifest inspect 13012fb4b01593671e636fa6825b49a3.d.1ms.run/milvusdb/milvus:v2.6.27` → 退出码 0，输出含 `"mediaType": "application/vnd.docker.distribution.manifest.list.v2+json"`（amd64/linux + arm64/linux）
- 本地佐证：镜像 `milvusdb/milvus:v2.6.27` 存在（RepoDigests `sha256:396499822afd…`，created 2026-11-06），`mb-milvus` 容器由它运行

**结论**：tag 存在性成立（经本机配置的镜像源 registry 验证）。

**坑**：`docker manifest inspect` **不走 daemon 的 `registry-mirrors`**，它直连 `registry-1.docker.io`——本机直连 Docker Hub 超时，所以必须显式写镜像源域名；`docker pull` 则正常走镜像源。

## §S2 订单号两种写法 hit@1（T1.6）

- 环境：Milvus v2.6.27（docker-compose）、pymilvus 2.6.18、collection `memory_bank_chunks`
- 命令（工作目录 `backend`）：`uv run python scripts/smoke_bm25.py`
- 样本：`pk=9000000002`，首轮 `text` 与 `text_raw` 同为 `我的订单号是 SKU-20261208-A7，麻烦帮我查一下物流`（复测起 `text_raw` 按下方裁决追加变体）

**实际输出**

| 查询 | `sparse`（chinese） | `sparse_raw`（standard） |
|---|---|---|
| `SKU-20261208-A7` | hit@1 = True | hit@1 = True |
| `SKU20261208A7` | hit@1 = False（0 命中） | hit@1 = False（0 命中） |

**分词证据**（`run_analyzer`，服务端实际行为）

| analyzer | 文档 `SKU-20261208-A7` | 查询 `SKU20261208A7` |
|---|---|---|
| chinese（jieba） | `['SKU-20261208', 'A7']` | `['SKU20261208A7']` |
| standard | `['sku', '20261208', 'a7']` | `['sku20261208a7']` |

**结论**

- 带连字符写法：两路均 hit@1 = True。
- 不带连字符写法：**两路均 0 命中**，与开发文档 T1.6 期望输出"订单号两种写法在 `sparse_raw` 上 hit@1 均为 True"**不符**，首轮 T1.6 验收未通过，按失败处理停下（下方裁决后复测通过）。
- 根因：`standard` = Standard Tokenizer + Lowercase，在 `-` 处切分，但字母与数字之间不切分；文档侧得到 3 个 token，无连字符查询侧只有 1 个 token，无词项重叠 → BM25 返回 0 条。jieba 侧同理。
- 该结果与样本措辞无关：任何只含连字符写法的文档，在冻结的 `standard` analyzer 下都无法被无连字符查询命中。
- 方案 §5.3 未规定标识符归一化。

**裁决（2026-12-11，用户确认方向 (a)）**

写入侧在 `text_raw` 末尾追加标识符（正则：含 `-`/`_` 且含数字的 ASCII 片段）的去分隔符变体，不改 schema、不重建 collection。实现 `backend/app/text_norm.py::build_text_raw()`，T3.1 写入时必须调用。

**复测（同命令，退出码 0，断言全部通过）**

| 查询 | `sparse`（chinese） | `sparse_raw`（standard） |
|---|---|---|
| `SKU-20261208-A7` | hit@1 = True | hit@1 = True |
| `SKU20261208A7` | hit@1 = False | **hit@1 = True** |

写入内容示例：`我的订单号是 SKU-20261208-A7，麻烦帮我查一下物流 SKU20261208A7`。
正则要求标识符含数字，因此 `well-known`、`up-to-date` 这类纯英文连字符词不产生变体，不给第三路加噪声。

**残余不对称（已实测，未修）**

归一化只做写入侧。文档为无分隔符写法时，带分隔符的查询仍 0 命中：

| 文档写法 | 查询 | `sparse` | `sparse_raw` |
|---|---|---|---|
| `SKU20261208A7` | `SKU20261208A7` | 命中 | 命中 |
| `SKU20261208A7` | `SKU-20261208-A7` | 0 命中 | 0 命中 |

补齐方式：查询侧对含标识符的检索式做同样去分隔符归一化后再查 `sparse_raw`（双向对齐到无分隔符形式）。属 T3.1 / T3.3 范围，已登记为 `docs/开发文档.md` §C V18。

## §S3 jieba 与 standard 对中文的分词行为（T1.6）

**同一中文句的分词**（`我昨天在京东买了一个机械键盘`）

- `chinese`：`['我', '昨天', '在', '京东', '买', '了', '一个', '机械', '键盘']`
- `standard`：`['我昨天在京东买了一个机械键盘']`

**命中数**（4 条样本，含 1 条闲聊干扰项；limit = 样本数）

| 查询 | `sparse` 命中 | `sparse_raw` 命中 |
|---|---|---|
| `我昨天在京东买了一个机械键盘` | 3（目标 + 2 条噪声） | **1**（仅目标样本） |
| `京东的机械键盘` | 3 | 0 |
| `机械键盘手感` | 1 | 0 |
| `昨天买键盘` | 1 | 0 |

**结论**

- 断言"中文查询在 `sparse_raw` 上命中数 ≤ 1"**通过**（实测 1）。
- `standard` **不把中文切成单字**，而是把一串连续 CJK 当作一个 token。因此中文查询在 `sparse_raw` 上只有在整串与文档某段 CJK 完全一致时才命中（措辞不同即 0 命中），不会给每个候选发保底分——§5.3"常开第三路是安全的"论证成立，**退回方案（触发式兜底）不需要启用**。
- 代价是 `sparse_raw` 对中文近乎"整串精确匹配"，第三路召回对中文基本只贡献标识符与英文；主要中文召回靠 `sparse`（jieba）。
- 附带实测：冷门英文游戏名 `Balatro` / `balatro` 在 `sparse_raw` 上 top-1 均命中目标样本（Lowercase 过滤生效）。

## §S4 `latest_reminder` 位置（T1.7）

- 环境：`deepseek-flash`、Base URL `https://api.deepseek.com`
- 命令（工作目录 `backend`）：`uv run python scripts/smoke_test.py --probe deepseek`
- 消息列表：`system(人设) / user(历史) / assistant(历史) / latest_reminder / user(本轮)`；对照把 `latest_reminder` 挪到索引 0

**实际输出**

| 位置 | HTTP 状态码 |
|---|---|
| 紧挨本轮 user 消息之前（方案 §5.7 顺序 7.5） | **200** |
| 消息列表最前（v1.4 的错法） | **400** |

**结论**：§5.7 的 7.5 位置正确，"放最前返回 400"实测成立。`latest_reminder` 是 DeepSeek 扩展的非标准 role，OpenAI SDK 类型里没有，脚本用 `cast` 传入，未塞回 `system`。

## §S5 `reasoning_tokens == 0`（T1.7）

**实际输出**（非思考辅助调用：`temperature=0`、`max_tokens=1024`、`response_format=json_object`、`extra_body={"thinking": {"type": "disabled"}}`）

- `content` 非空白、JSON 解析成功（`{"queries": [...]}`，3 条检索式），`attempts = 1`（未触发空 content 重试）
- `finish_reason = stop`
- `usage`：`prompt=69`、`completion=35`、`prompt_cache_hit_tokens=0`、`prompt_cache_miss_tokens=69`（本次调用在高峰时段：北京时间工作日 14:00–18:00）
- `usage.completion_tokens_details` = **null**（整个对象缺省）→ `reasoning_tokens` 按缺省计 0
- `message` 无 `reasoning_content` 字段

**对照（开思考，同参数只改 `thinking.type=enabled`）**

- `usage.completion_tokens_details.reasoning_tokens = 14`
- `message.reasoning_content` 有内容（`'We need answer only JSON ...'`）

**结论**

- 断言"`reasoning_tokens == 0`"**通过**，但**不能按字面写 `== 0`**：关闭思考时 API 省略整个 `completion_tokens_details` 对象，直接取属性得到 `None`。判定规则必须是"缺省或 0"。
- 对照组证明检测器不是空转：漏关思考时该对象出现且 `reasoning_tokens > 0`。
- 与方案 §6.2 第 1 条的表述（"官方字段，已核"）有出入，已登记为 `docs/开发文档.md` §C V19。

## §T1.9 连接还池后再次取锁（T1.9）

- 环境：PostgreSQL 16.16（`mb-postgres`，主机端口 15432）、psycopg 3.3.10 + psycopg-pool 3.3.4
- 命令（工作目录 `backend`）：`uv run python scripts/smoke_test.py --probe pg`

**实际输出**

| 步骤 | 结果 |
|---|---|
| `SELECT version()` | `PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu` |
| `acquire_worker_lock` | 成功（`pg_try_advisory_lock` 返回 True） |
| 持锁期间**另一条连接**取锁 | False（独占成立） |
| `release_worker_lock` 之后再次取锁 | True（锁已释放） |
| 首次 `pg_try_advisory_lock`（反模式起点） | True |
| 同一条连接重复取锁 | True（session 级锁可重入） |
| **持锁连接还池后，另一条连接取锁** | **False** |

**结论**

- "连接还池后再次取锁"的实际返回值是 **False**：锁没有释放，仍被池里那条空闲连接持有——即方案 §5.6 警告的**锁泄漏**（不是锁失效）。
- 根因：psycopg-pool 默认 `reset=None`，`putconn` 只在连接处于未结事务时回滚，不重置会话；session 级 advisory lock 跟着连接走，回滚不影响它。
- 因此 worker 必须按 §5.6 用**专属长连接**持锁：`acquire_worker_lock` 取连接后不放回池，`release_worker_lock` 解锁并关闭连接。"借一条用完还回池"在本环境实测就是锁泄漏。
- 测量方法说明：同一条连接上重复 `pg_try_advisory_lock` 会返回 True（session 级锁可重入），所以必须在**另一条连接**上测，否则会误判成"锁失效"。探针结束时对池内全部连接执行 `pg_advisory_unlock_all()`，不留泄漏锁。

## Step 1 各卡验收输出（T1.10 收口复验）

复验时间 2026-12-11，工作目录按任务卡（`uv` / `python` / `alembic` 在 `backend`，`docker` / `git` 在仓库根）。下表命令退出码均为 0。

| 任务 | 验收命令 | 关键实际输出 |
|---|---|---|
| T1.1 | `git check-ignore -v .env; git log --oneline -1` | `.gitignore:2:.env	.env` |
| T1.2 | `uv sync --frozen; uv run python -c "from app.config import get_settings; print(get_settings().embedding_dim)"` | `1024` |
| T1.3 | `docker compose up -d; docker ps --filter "name=mb-" --format "{{.Names}} {{.Status}}"` | 恰好 4 行：`mb-milvus` / `mb-milvus-etcd` / `mb-milvus-minio` / `mb-postgres`，全部 `Up (healthy)` |
| T1.4 | `uv run alembic upgrade head; uv run alembic downgrade -1; uv run alembic upgrade head; uv run alembic current` | 三条退出码 0；`0001 (head)` |
| T1.5 | `uv run python scripts/init_milvus.py` | 10 个字段齐全；`dense` metric_type=COSINE；两个 sparse metric_type=BM25；两个 BM25 Function |
| T1.6 | `uv run python scripts/smoke_bm25.py` | 断言全部通过 |
| T1.7 | `uv run python scripts/smoke_test.py --probe deepseek` | JSON 解析成功、`reasoning_tokens=0`、`finish_reason=stop`、`before_user`=200 / `first`=400 |
| T1.8 | `uv run python scripts/smoke_test.py --probe embedding` | `dim=1024`；11 行切成 2 批（10 + 1）；两批均 1024 维 |
| T1.9 | `uv run python scripts/smoke_test.py --probe pg` | `PostgreSQL 16.16`；首次取锁 True；还池后另一条连接取锁 False |

**环境核对**

- `.env` 未被追踪：`git check-ignore -v .env` 命中 `.gitignore:2`
- `sf-*` / `cm-*`：**11 个**容器，全部 `Up`，名称与本次会话内基线一致（`cm-gitea` / `cm-postgres` / `cm-qdrant` / `sf-act-runner` / `sf-gitea` / `sf-litellm` / `sf-ollama` / `sf-portal` / `sf-postgres` / `sf-qdrant` / `sf-redis`）；`mb-*` 4 个；本项目只动过 `mb-postgres`
- 说明：T1.3 的原始 S1 输出与 sf/cm 基线我未掌握（接手于 T1.5），上表的 sf/cm 一致性是相对**本次会话内**的快照

## §T2.1 角色与权限预检（T2.1 改卡前）

- 环境：PostgreSQL 16.16（`mb-postgres`），连接角色 `memory_bank`（superuser）
- 目的：裁决"应用账号不得是 superuser"该走 Alembic 迁移还是一次性脚本

**探针 (b)：集群内 superuser 清单**

```sql
SELECT rolname FROM pg_roles WHERE rolsuper ORDER BY rolname;
-- ['memory_bank']
```

全部角色：`memory_bank` + 14 个 `pg_*` 内置角色，**没有 `postgres` 角色**——compose `POSTGRES_USER=memory_bank` 建库时只建了这一个 superuser。

**探针 (a)：非 superuser 执行 `ALTER ROLE current_user NOSUPERUSER`**

```sql
CREATE ROLE mb_probe_tmp LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE;
SET ROLE mb_probe_tmp;              -- current_user=mb_probe_tmp, usesuper=false
ALTER ROLE current_user NOSUPERUSER;
```

实际报错：

```
InsufficientPrivilege: permission denied to alter role
DETAIL:  Only roles with the SUPERUSER attribute may change the SUPERUSER attribute.
```

（探针角色已 `DROP ROLE` 清理，无残留。）

**附带确认**：`public` 下唯一的表 `alembic_version` 属主是 `memory_bank`。

**结论**

- 就地降权不可行：`memory_bank` 是集群唯一 superuser，降权后集群再无 superuser；`NOCREATEDB` 还会堵死 T6.6 的临时库恢复演练。
- 降权写进 Alembic 迁移会自毁验收序列：首次 `upgrade head` 已把 `current_user` 降权，`downgrade -1` 之后的第二次 `upgrade head` 以非 superuser 执行 `ALTER ROLE ... NOSUPERUSER`，按探针 (a) 必然报 `permission denied to alter role`；`downgrade` 对角色状态也无定义。
- 裁决：另建非 superuser 应用角色 `mb_app`（一次性幂等脚本 `scripts/init_pg_role.py`，不进 Alembic），`DATABASE_URL` 换 `mb_app`，`memory_bank` 保留为管理员角色（`docker exec mb-postgres psql -U memory_bank`）；`alembic_version` 属主转给 `mb_app`。

## §T3.1 情景检索验收（T3.1）

- 环境：Milvus v2.6.27、PostgreSQL 16.16（`mb-postgres`）、百炼 `text-embedding-v4`
- 命令（工作目录 `backend`）：`uv run python scripts/smoke_test.py --probe episodic`
- 样本：1 个 session / 4 轮 / 4 条 chunk + 2 条 fact（1 active、1 retracted，evidence 分别指向第 3 轮与第 1 轮）；2 个检索式

**实际输出**

| 检查 | 实际结果 |
|---|---|
| dense 索引 `metric_type` | `COSINE` |
| 配额（每个 检索式 × 路） | `q0 dense` chunk=4 fact=2、`q0 sparse` chunk=4 fact=0、`q1 dense` chunk=4 fact=2、`q1 sparse` chunk=3 fact=2；两路 `sparse_raw` 均 0/0（中文检索式，与 §S3 一致） |
| 候选池 | 6 条，其中 chunk 4 条（≥ `RETRIEVE_CHUNK_MIN`=3） |
| 主流程（门槛留空） | 返回 5 条（= `RETRIEVE_TOP_K`）；retracted fact 先进候选池、未出现在结果里 |
| 否认标注 | 覆盖被撤回事实的 chunk 带上"⚠️ 该轮部分信息已被用户后续否认/更新，以当前档案为准" |
| 时间有界加分 | 窗口命中 2 条，`final = rrf × (1 + α)` |
| 门槛填值 0.99 | 返回 0 条（留空时 5 条），日志里出现 `kept_by_floor=False` |
| 门槛规则（含无 dense 命中） | 无 dense 命中 → True；dense 0.5 / 门槛 0.99 → False；dense 0.995 / 0.99 → True；门槛留空 → True |
| 加固回写 | active fact `recall_count` 递增、`last_recalled_at` 非空 |

**结论**

- §5.3 的三路召回、按 kind 分路配额、加权 RRF、唯一承重门槛、时间有界加分、top-k、标注与加固全部落地。
- 门槛规则抽成纯函数 `passes_floor()` 后单独验证：无 dense 命中的候选放行（§C V40），不靠凑排序分歧去触发分支。
- 配套单测：`tests/test_episodic.py`（`apply_time_boost` / `passes_floor` / `rrf_fuse`，用 `SimpleNamespace` 顶替 `Settings`，不读 `.env`）、`tests/test_embedding.py`（分片与顺序、返回条数不符抛错）；`pytest -q` 23 passed。

## §S6 PG 部分唯一索引 + `ON CONFLICT ... WHERE` 推断（T2.2）

- 环境：PostgreSQL 16.16（`mb-postgres`），连接角色 `mb_app`
- 命令（工作目录 `backend`）：`uv run python scripts/smoke_test.py --probe facts`
- 索引：`CREATE UNIQUE INDEX uq_facts_active ON public.facts USING btree (subject, predicate, object) WHERE (status = 'active'::text)`

**实际输出**

| 用例 | 实际结果 |
|---|---|
| 带 `WHERE status='active'` 的 `ON CONFLICT (subject, predicate, object) ... DO UPDATE` | 成功；返回同一 `id`，`confirm_count` 0 → 1，`last_confirmed_at` 从 1 小时前刷新到当前，该三元组仍只有 1 行 |
| 同三元组插入 `status='retracted'` | 成功，与 active 行共存（该 object 共 2 行） |
| **不带 WHERE 的 `ON CONFLICT (subject, predicate, object) DO UPDATE`** | **`InvalidColumnReference: there is no unique or exclusion constraint matching the ON CONFLICT specification`** |
| 插入 `status='bogus'` | `CheckViolation` |

**结论**

- 不带 `WHERE` 的 `ON CONFLICT` **报错**（`there is no unique or exclusion constraint matching the ON CONFLICT specification`），与 §5.2 的预期一致——PG 的 inference 规则要求带上部分索引的 WHERE 条件才能命中该索引。实现里必须写 `ON CONFLICT (subject, predicate, object) WHERE status='active'`。
- 部分索引语义成立：唯一性只在 `status='active'` 内生效，`retracted` / `superseded` 行不占用唯一槽位。
- 重复确认走 upsert 而不是报错：同一 `id`、`confirm_count` 递增、`last_confirmed_at` 刷新、不新增行。
- 附带：`alembic downgrade -1`（0003 → 0002）再 `upgrade head` 往返退出码均为 0，共享序列 `mb_entity_id` 不受影响。

## §T6.2 评测运行、V42/V43 实测与死代码检测（T6.2）

- 时间：2026-12-16；命令（工作目录 `backend`）：`uv run python ../eval/metrics.py --run --split dev`
- 最终通过运行 ID：`20261216-162221`（V79 标注更新后复跑）；原始分数与逐条判决：`data/eval/20261216-162221-dev.json`（`data/` 已忽略）
- 隔离（V70）：每段对话独立建 `__eval__:<dialogue_id>:<run_id>` session，跑完单段即清理 PG（session 级联 + facts）与 Milvus 实体；入口先清理历史 `__eval__:*` 残留，并要求库/集合为空（仅 persona），否则中止不触碰已有数据
- 结果：**通过（passed=True）**——7 条回归断言全 PASS、8 个死代码机制差异比例均 > 0、清理残留全 0、persona 未变；`--run --split dev` 退出码 0

### 指标汇总（真实 LLM/PG/Milvus，带样本量）

| 指标 | 数值 | 样本量 / 说明 |
|---|---|---|
| 抽取 micro precision / recall | 0.991 / 0.981 | n_expected=107, n_actual=106, tp=105, fp=1, fn=2 |
| 抽取 macro precision / recall | 0.972 / 0.956 | n_dialogues=12（空-空对话按完美弃权计） |
| 误记率 | 0.012 | violations=1 / n=81（73 空预期轮 + 8 被否定/替代旧事实） |
| 检索 profile 档 hit@1 / hit@k(5) | 0.346 / 0.731 | n=26；目标 fact 进入档案段比例=0.962（25/26） |
| 检索 chunk 档 hit@1 / hit@k(5) | 0.765 / 1.000 | n=17 |
| no-profile full retrieval_any hit@1 / hit@k(5) | 0.884 / 1.000 | n=43；验收 1（3/3 hit@5，均 rank=1）；验收 3（3/3 hit@5，均 rank=1） |
| no-profile pinned-only retrieval_any hit@1 / hit@k(5) | 0.884 / 1.000 | n=43；profile hit@1 / hit@k(5)=0.077 / 0.154（n=26）；验收 1/3 同为 3/3 hit@5 |
| V40 无 dense 命中进入 top-5 占比 | 0.000 | 0 / 215 top-k 召回候选 |

抽取 fp=1 / fn=2 明细（V79 已把 4 条合法抽取变体并入 expected，剩余差异来自 LLM 抽取波动）：fp `D02 likes 苹果`（已撤回旧事实被再次写回 active）；fn `D02 dislikes 苹果相关的甜点`、`D11 user.sister name 小雨`（本轮未抽到）。
误记 1 条：D02 `likes 苹果`（被否定旧事实又 active）；其余空预期轮负例无抽取。

### 回归断言（7 条，全 PASS）

| tag | 结果 | 证据 |
|---|---|---|
| `soft_delete_chunk_annotation` | PASS | 6/6：`d02_apple_chunk` 第 1 轮 chunk rank=4 且带否认标注；`d03_strawberry`、`d09_old_city`、`d10_negation_chunk`（rank=1）、`d12_allergy_old`、`d12_green_tea` 目标 chunk 均带标注 |
| `stale_summary_reflection` | PASS | D03 summary_versions=2、reflection_versions=2、latest_stale=False、forbidden 草莓不在 active |
| `time_chat_regression` | PASS | `d05_movie` time_range 非空且 top1=chunk 第 10 轮 |
| `dual_channel_midrank` | PASS | `d06_map` chunk_rank=1，dense 与 bm25 同时命中 |
| `fact_81` | PASS | 阿甲 likes 下棋不在 profile 注入（in_profile=False），fact_rank=1 经 fact 索引召回 |
| `scenario_chunk_quota` | PASS | `d07_hotpot` top-5 含 4 个 chunk，目标第 10 轮 chunk rank=1 |
| `identifier_sparse_raw` | PASS（含 V43） | `d08_id_dash`/`d08_id_plain`/`d08_id_content` 最终 top-k hit@1（chunk_rank=1，dense_hit=True）；`d08_balatro` rank=1（要求 hit@5） |

### V42 / V43 实测

- **V42**：dev 时间表达式查询 5 条，确定性规则命中 4 条（`d01_time_sister` 前天、`d05_movie` 昨天、`d07_hotpot_time` 上周、`d11_time_mother` 上周），`d09_time_complex`（大概三周前）解析为 None 走复杂改写路径；命中率 **4/5 = 0.800**（rule_tagged=4, llm_tagged=1）。
- **V43**：订单号两种写法最终 top-k 均 **hit@1**（`SKU-20261208-A7`、`SKU20261208A7`，`d08_id_content` 也 hit@1）；目标候选 dense 路均命中（dense_hit=True）。冷门英文名 `Balatro` 也 rank=1。V43 断言通过，不改冻结权重/RRF。

### 死代码开/关差异比例（8 机制，均 > 0）

| 机制 | ratio | changed / n | 范围 |
|---|---|---|---|
| `cosine_floor`（临时阈值 0.99 vs None，正式值留 T6.3） | 1.000 | 43 / 43 | dev_queries |
| `time_boost_alpha`（cfg 0.4 vs 0） | 0.047 | 2 / 43 | dev_queries |
| `vocab_interception`（表外 predicate/subject 拦截开/关） | 0.500 | 2 / 4 | probe_candidates |
| `stale_annotation`（召回标注开/关） | 0.140 | 6 / 43 | dev_queries |
| `summary_reextract`（陈旧摘要强制全文重算开/关） | 0.047 | 2 / 43 | dev_queries |
| `sparse_raw_path`（第三路开/关） | 0.023 | 1 / 43 | dev_queries |
| `fact_quota`（fact 候选 3 vs 10） | 0.140 | 6 / 43 | dev_queries |
| `fact_index_stage`（fact 索引开/关） | 0.814 | 35 / 43 | dev_queries |

机制开关均在 eval 侧 monkeypatch/参数注入实现，不改生产接口；`vocab_interception` 用 4 条探针候选（2 合法 + 2 表外）测得变化 2/4。`sparse_raw_path` 仅 1 条查询改变，但满足「改变最终输出的比例 > 0」。

### 清理与隔离

- 12 段对话逐段清理，残留均为 `sessions=0 / turns=0 / messages=0 / chunks=0 / facts=0 / jobs=0 / summaries=0 / reflections=0 / milvus=0`；`persona_unchanged=True`。

### 首跑失败与 V78 修复记录

- 首跑 `20261216-154623`：6/7 回归 PASS，`soft_delete_chunk_annotation` FAIL（`d02_apple_chunk`、`d10_negation_chunk`）。按卡片失败处理停在 §C V78，未改冻结权重/RRF/打分公式。
- 根因①：D02 T5「我再也不吃苹果了」抽取候选，但 `profile._NEGATION_PATTERNS` 只匹配“我现在/目前/已经?不(再)?…了”词序，不匹配“再也不…了”→ 判 `complex`，LLM 裁决判 `ADD dislikes 苹果` 而非 DELETE 旧 `likes 苹果`。
- 根因②：D10 T7「我现在不讨厌熬夜了」抽取返回 `[]`，旧 `dislikes 熬夜` 从未进入消解故未撤回。
- 用户裁决选 V78(a)：2026-12-16 修复 `backend/app/memory/profile.py`：① `_NEGATION_PATTERNS` 覆盖「不再/再也不/再不…」词序并把「讨厌」纳入否定动词；② `_build_prompt` 增加“否定/放弃/撤回句也要输出候选（predicate 用被否定信息对应谓词、object 为被否定事物）”指令（根因②抽取空候选所需的最小 (b) 类 prompt 补充，随 (a) 实现一并落地）；③ 否定分支仍走规则 DELETE 且不按原候选新增。补充 `tests/test_resolve.py` / `tests/test_profile.py` 单测。
- V79 已按用户裁决（"改成合法的"）落盘：D02#6 `dislikes 苹果相关的甜点`、D07#1 `likes 牛油锅底`、D11#1 `user.sister name 小雨`、D11#8 `user.mother likes 桂花糕` 并入 `expected_facts`；D11#8 原文改为「我妈特别喜欢吃桂花糕。」；标注统计变为 expected_facts 127、dev 负例 81（空预期轮 73 + 旧事实 8）、冲突条目 20。复跑 `20261216-162221`：`passed=True`，7 条回归全 PASS、死代码 8/8 > 0、清理全 0、`job_failure_count=0`。
- 修复后多次复跑均 `passed=True`（`20261216-155505`、`20261216-161045`、`20261216-162221`；LLM 抽取仍有轻微随机波动，回归/死代码结论稳定）。

### 结论

- T6.2 评测驱动、指标、隔离清理、8 个死代码机制、V42/V43 实测全部通过并留有原始 JSON；V78 已按用户裁决修复并复跑通过。
- §C V79 已关闭：T6.1 标注与 D11#8 语料已按用户裁决更新，最终运行 `20261216-162221` 剩余 fp/fn 为 LLM 抽取波动本身。

## §S7 dense 余弦分布（T6.3，dev 查询候选池）

- 时间：2026-12-17；最终标定运行 ID `20261217-131610`；命令（`backend/`）：`uv run python ../eval/metrics.py --calibrate --split dev`
- 原始结果：`data/eval/20261217-131610-calibrate-dev.json`
- 采集口径（V72）：仅 `split="dev"` 的 43 条查询；按标注判定候选相关/不相关；`dense_cosine=None` 单列 `dense=miss` 不计入分布

| 样本 | n | min | median | max |
|---|---|---|---|---|
| 相关 | 70 | 0.3416 | 0.6644 | 0.8411 |
| 不相关 | 401 | 0.1263 | 0.3613 | 0.8970 |

- `dense=miss`：总计 7（相关 0 / 不相关 7）
- 分界候选区：`min_相关=0.3416`、`max_不相关=0.8970`，两类**重叠**
- 朴素规则（仅最大化 balanced accuracy、并列取高）首轮选出 `0.53`，与硬回归/α 死代码断言冲突（见下方首轮冲突记录）；按用户裁决 V72(a) 改为**可行性约束下最大化 balanced accuracy**：要求 7 条回归 + V43 PASS 且 floor/α 开/关差异比例均 > 0；80 个候选中被约束否决 32 个较高阈值（如 0.55/0.53 因 `soft_delete_chunk_annotation` 失败 + `alpha_diff_ratio_zero` 被否，0.56 还触发 `identifier_sparse_raw` 失败），最终选出 **`RETRIEVE_COSINE_FLOOR = 0.34`**（balanced accuracy=0.7219）
- 已写回：`.env` 与 `.env.example` 同步为 `RETRIEVE_COSINE_FLOOR=0.34`、`TIME_BOOST_ALPHA=0.4`（字段值一致）

## §T6.3 COSINE_FLOOR 与 α 标定

- 最终标定运行 ID `20261217-131610`；`status=ok`；原始结果 `data/eval/20261217-131610-calibrate-dev.json`
- 选定：`RETRIEVE_COSINE_FLOOR=0.34`（旧值留空）、`TIME_BOOST_ALPHA=0.4`（旧值 0.4，并列优先保持当前值）
- α 网格（floor=0.34）：

| α | 时间类 hit@1 | hit@k(5) | n | time_chat_regression |
|---|---|---|---|---|
| 0.3 | 1.000 | 1.000 | 5 | PASS |
| 0.4 | 1.000 | 1.000 | 5 | PASS |
| 0.5 | 1.000 | 1.000 | 5 | PASS |

### 标定参数红线验证（floor=0.34 / alpha=0.4）

| 检查 | 结果 |
|---|---|
| 7 条回归断言 | 全部 PASS（含 `soft_delete_chunk_annotation` 6/6、`identifier_sparse_raw` 含 V43） |
| COSINE_FLOOR 开/关差异比例 | 0.535（23/43 > 0） |
| TIME_BOOST_ALPHA 开/关差异比例 | 0.047（2/43 > 0） |
| 标定前后 top-k 变化比例 | 0.535 |
| V40 标定后 dense=miss 进入 top-5 | 2/186 = 0.011 |
| V42 时间解析命中率 | 4/5 = 0.800 |
| V43 订单号/标识符 | `SKU-20261208-A7`、`SKU20261208A7`、`d08_id_content` 均 chunk_rank=1 / dense_hit=True（hit@1 PASS）；Balatro rank=1 |
| 清理与隔离 | 残留全 0；persona_unchanged=True；job_failure_count=0 |
| 配置写回 | `.env` 与 `.env.example` 字段值一致=True（只打印字段名与数值：floor 0.34、alpha 0.4） |

### 首轮冲突与 V72(a) 修复记录

- 首轮 `20261217-131013` 朴素规则选出 floor=0.53（`status=conflict`）：`soft_delete_chunk_annotation` 中 `d02_apple_chunk`/`d09_old_city` 目标 chunk 被 0.53 门槛滤出 top-5，且 floor=0.53 下 α 开/关差异比例为 0/43（T6.2 floor=None 时为 2/43）。按卡片未写回配置，登记 §C V72。
- 用户裁决选 V72(a)：`eval/metrics.py` 新增 `cosine_floor_candidates()` 与可行域约束搜索（7 回归+V43 PASS、floor/α 开/关差异>0，再按 balanced accuracy 降序 / 阈值降序）；`--calibrate` 只选第一个可行阈值；复跑 `20261217-131610` `status=ok` 并写回配置。

### 标定后复跑 `--run --split dev`（运行 `20261217-131950`）

- 原始结果：`data/eval/20261217-131950-dev.json`；`passed=True`
- 抽取：micro precision=1.000 / recall=0.991（n_expected=107, n_actual=106, tp=106, fp=0, fn=1）；macro precision=1.000 / recall=0.983（n=12）
- 误记率：0/81 = 0.000
- 检索 profile 档：hit@1=0.346 / hit@k(5)=0.731（n=26；进入档案段 0.962）；chunk 档：hit@1=0.765 / hit@k(5)=1.000（n=17）
- no-profile-injection full / pinned-only：retrieval_any hit@1=0.884 / hit@k(5)=1.000（n=43）；验收 1、验收 3 均 3/3 hit@5（全部 rank=1）；pinned-only profile hit@1=0.077 / hit@k(5)=0.154（n=26）
- 7 条回归断言全 PASS；V40 2/186=0.011；V42 4/5=0.800；V43 两种订单号写法 hit@1（dense_hit=True）
- 死代码 8/8 > 0：cosine_floor 0.535（23/43）、time_boost_alpha 0.047（2/43）、vocab_interception 0.500（2/4）、stale_annotation 0.140（6/43）、summary_reextract 0.047（2/43）、sparse_raw_path 0.023（1/43）、fact_quota 0.116（5/43）、fact_index_stage 0.814（35/43）
- 清理残留全 0；persona_unchanged=True；job_failure_count=0

### 标定后 `--run --split heldout`（仅报数，不参与调参，运行 `20261217-132454`）

- 原始结果：`data/eval/20261217-132454-heldout.json`
- n=10 查询；抽取 micro precision=1.000 / recall=1.000（n_expected=5, n_actual=5, tp=5, fp=0, fn=0）；误记率 0/3
- 检索 profile 档 hit@1=0.167 / hit@k(5)=1.000（n=6）；chunk 档 hit@1=0.750 / hit@k(5)=1.000（n=4）
- full / pinned-only retrieval_any hit@1=0.800 / hit@k(5)=1.000（n=10）；V40 0/34；V42 1/1
- 清理残留全 0；persona_unchanged=True；job_failure_count=0；heldout 不参与拟合与判定（LLM 抽取有轻微波动，另一次运行 `20261217-132348` 抽取 fp=1、profile hit@k=0.833、V40 0/36）

## §T6.4 60 轮 soak 压测（T6.4，最终通过运行）

- 时间：2026-12-17；命令（`backend/`）：`uv run python ../eval/soak.py --turns 60 --kill-at 30`
- 最终运行 ID `20261217-143451`；原始结果：`data/eval/20261217-143451-soak.json`；**passed=True**
- 前序基线运行 `20261217-140824`（raw `data/eval/20261217-140824-soak.json`）：暴露摘要保守估计红线，登记 §C V74，按用户裁决选 (a) 修正后产出最终通过结果

### 注入 token 曲线（V6/V73）

- 口径：`inject_tokens = estimate_tokens(system 各段) + estimate_tokens(date_reminder)`，由 `/api/debug/last-turn` 每轮快照计量；同步打印主聊天 `prompt_tokens`
- 最终运行关键点：R01=96、R10=223、R30=391、R60=654，峰值 865；主聊天 `prompt_tokens` 97→751
- 平台判据（V73）：31–45 段峰值 757 / 中位 599，46–60 段峰值 865 / 中位 705；peak_growth=1.143、median_growth=1.177（均 ≤1.2）→ `growth_ok=True`
- 上限固化：基线 `20261217-140824` 峰值 989 → `SOAK_INJECT_TOKEN_CAP = ceil(989 × 1.2) = 1187`；最终运行 `peak=865 ≤ 1187` → `cap_ok=True`

### 第 30 轮 kill/重启（不丢不重）

- 被杀时 job 状态：turn30 四个 stage（embed 5454 / extract 5455 / resolve 5456 / fact_index 5457）均为 `pending`；`_stop_backend` 强杀后同端口重启（`JOB_HEARTBEAT_TIMEOUT_SEC=120` 等待上限 240s）
- 恢复耗时 `recovery_seconds=5.97s`；所有 job 最终 `done`，无 failed/partial
- 恢复一致性断言 PASS：PG chunks 无重复 `(turn_id, seq)`、PG chunks 数 = Milvus chunk 实体数、active facts 无重复三元组、Milvus fact 数 = PG active facts 数、single 谓词每 `(subject,predicate)` ≤1 条 active、turn30 预期事实（`likes 麻辣火锅`、`likes 牛油锅底`）均在 active 且未多抽；第 31–60 轮继续完成，最终 history 轮数=60

### 摘要长度与重复度（V74(a)）

- 14 版摘要：**真实模型 `completion_tokens` 最大 214（≤400）**；保守 `estimate_tokens` 最大 297（仅诊断展示，不再判定失败）
- 相邻版本字符 bigram 重合率最大 **0.878（≤0.9）**；无连续 3 版完全一致；全部版本 stale=False
- 各版（version actual_completion_tokens / estimate_diagnostic / overlap）：v1 61/87/0.000、v2 85/123/0.513、v3 106/151/0.625、v4 60/76/0.545、v5 96/131/0.344、v6 60/81/0.397、v7 121/163/0.451、v8 85/116/0.278、v9 84/123/0.458、v10 151/203/0.204、v11 193/263/0.798、v12 214/297/0.878、v13 69/98/0.313、v14 92/128/0.535
- V74(a) 实现：`usage_meter` 记录 summarize 调用 `meta.version`（`short_term._generate_summary`），`soak` 按版本号关联实际 `completion_tokens` 并断言 ≤ `SUMMARY_MAX_TOKENS(400)`；同时保留 `estimate_tokens` 诊断输出

### 验收 1–5 关键状态断言（全部 PASS）

- 验收 1 跨轮记忆：active required=7/7（林澄 / 猫毛 / 香蕉 / 麻辣火锅 / 牛油锅底 / 红茶 / 苦瓜），forbidden 旧事实（草莓 / 绿茶 / 花生）均不在 active
- 验收 2 否定不复活：active 无 `likes 草莓`；manual search「草莓」命中带 `⚠️ 该轮部分信息已被用户后续否认/更新` 标注的 chunk（第 9 轮原文）
- 验收 3 情景召回：search「雾港旧梦」命中电影 chunk、search「渝火巷」命中火锅店 chunk（均 top-k selected）
- 验收 4 精准名词：`SKU-20261208-A7`、`SKU20261208A7`、`Balatro` 三种查询均命中对应 chunk（订单号两种写法命中同一 chunk）
- 验收 5 快照：`/api/debug/last-turn` 返回 200 且含 messages/sections/recalls/queries/time_range/deep_thinking=false，system 含「林澄/猫毛/香蕉」

### 成本记账（V75）

- 采集：`EVAL_USAGE_LOG_PATH` 仅压测开启的只读埋点（`app/usage_meter.py`，未设置时生产 no-op），覆盖 `chat_main` + `rewrite/extract/resolve/summarize/reflect`；压测下主聊天流式请求加 `stream_options.include_usage=true`
- 60 轮共 203 次调用：`rewrite=60, chat_main=60, extract=60, summarize=14, reflect=8, resolve=1`
- token：prompt=94,875，completion=6,681；全部落在高峰时段（period=peak）
- 费用（估算，假设单价 CNY/百万 token：输入 2.0、输出 8.0、缓存命中 0.5；闲时 00:30–08:30 北京时间 5 折；来源标注日期 2026-12-17）：**¥0.2205**

### 清理与隔离

- 内置 `finally` 清理 soak session：PG（session 级联 + facts）与 Milvus 实体残留全部为 0；`persona_unchanged=True`；仅使用 `__soak__:<run_id>` 会话，空库/空集合前置检查通过

### 基线失败与 V74 修复记录

- 首跑 `20261217-140824`：注入曲线（修正平台判据后）、kill/重启、验收 1–5、成本、清理均通过；但摘要保守估计 v9=432/v14=436 >400 触发 V74，按卡片停下未自行放宽。
- 用户裁决选 V74(a)：摘要长度改用真实模型 `completion_tokens` 校验（API `max_tokens=400` 已强制），保守 `estimate_tokens` 仅作诊断展示；重跑 `20261217-143451` 全部通过。

## §T6.5 PostgreSQL 备份与保留策略（T6.5）

- 时间：2026-12-17；命令（工作目录 `backend/`）：
  - `uv run python scripts/backup.py --trigger manual`
  - `uv run python scripts/backup.py --trigger manual --dry-run`
  - `docker exec -i mb-postgres pg_restore --list < data/backups/memory-bank-20261217-163318.dump`
- 实现：`backend/scripts/backup.py`（`dump_postgres` / `export_json` / `select_retention` / `run_backup`）+ `app.main.lifespan` 后台启动备份 `_run_startup_backup`；13 个纯单测（`backend/tests/test_backup.py`）

### 手动备份（真实输出，原样粘贴）

```
=== 备份报告（trigger=manual, manual/startup, timestamp=20261217-163318）===
备份目录：E:\Memory_Bank\data\backups
  dump：E:\Memory_Bank\data\backups\memory-bank-20261217-163318.dump（25976 bytes）
  json：E:\Memory_Bank\data\backups\memory-bank-20261217-163318.json（四键计数 {'facts': 0, 'turns': 0, 'summaries': 0, 'reflections': 0}）
保留计划：keep=['memory-bank-20261217-162944.dump', 'memory-bank-20261217-162944.json', 'memory-bank-20261217-163318.dump', 'memory-bank-20261217-163318.json'] delete=[]
已删除：[]
```

- dump：容器内 `mb-postgres` 管理员 `memory_bank` 执行 `pg_dump -U memory_bank -Fc memory_bank`，`pg_restore --list` 可读（Dump Version 1.15-0、Format CUSTOM、73 TOC entries、Dumped from/to 16.16）；`pg_restore` 退出码 0
- JSON：顶层键 `exported_at/facts/reflections/schema_version/summaries/turns`；四键计数与当时库实际统计一致（当前库为空：facts/turns/summaries/reflections 均为 0，sessions=0）；`exported_at=2026-12-17T16:33:19+08:00`
- 保留：同一天已有 `162944` 一份，两个同时间戳 dump/json 成对保留；命名 `memory-bank-<YYYYmmdd-HHMMSS>.dump/json`

### dry-run（真实输出，原样粘贴）

```
=== 备份报告（trigger=manual, DRY-RUN（未写入）, timestamp=20261217-163320）===
备份目录：E:\Memory_Bank\data\backups
  将创建：memory-bank-20261217-163320.dump
  将创建：memory-bank-20261217-163320.json
保留计划：keep=['memory-bank-20261217-162944.dump', 'memory-bank-20261217-162944.json', 'memory-bank-20261217-163318.dump', 'memory-bank-20261217-163318.json', 'memory-bank-20261217-163320.dump', 'memory-bank-20261217-163320.json'] delete=[]
dry-run：未删除任何文件
```

- dry-run 不调用 dump/JSON、不写文件、不删除；计划文件计入保留评估；单测另覆盖“存在可删旧文件时 dry-run 不删除且只报告 delete 计划”

### 保留策略与安全

- `select_retention`：最近 `BACKUP_KEEP_DAYS` 天内每天最后一份 ∪ 最近 `BACKUP_KEEP_RECENT` 次运行；同时间戳 dump/json 成对同进退；只处理匹配自身命名模式且时间戳合法文件，未知文件不删除；单测覆盖跨天/同日多份/N 小于日保留数/未知文件/非法时间戳/负参数
- 原子写：临时文件 → fsync → `os.replace`；失败清理临时文件且不留半截目标；单测 mock `os.replace` 失败验证
- JSON 读取一致性：同步 psycopg 连接 `connect_timeout=10`，事务首条语句 `SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY`，五条 SELECT 共享同一只读快照（真实连接 `export_json` 临时导出验证通过）
- 失败路径：docker 不可用/非零退出/空输出/JSON 连接或查询失败均抛 `BackupError`，CLI 非零退出；`BACKUP_KEEP_DAYS=0` 且 `BACKUP_KEEP_RECENT=0` 拒绝运行；lifespan 启动自动备份异常只 `logger.warning`（单测覆盖成功/失败），不阻塞服务启动；关停 cancel 任务（`to_thread` 线程不能强杀，但原子写保证不会留下半截文件）
- 忽略检查：`git status --porcelain` 不出现 `data/backups/`；`git check-ignore -v data/backups/...` 命中 `.gitignore:22:data/`

### 结论

- T6.5 验收命令与期望输出全部满足；备份 dump/JSON/保留策略/启动自动备份/V76 口径已落地，待独立审计复核（已修 §T6.5 逐字输出、REPEATABLE READ/READ ONLY、保留参数校验与 dry-run 不删除测试）。下一步 T6.6 恢复演练。

## §T6.6 恢复演练（临时库 pg_restore + eval 一致 + Milvus 从 PG 重建）

- 时间：2026-12-17；命令（工作目录 `backend/`）：
  - `uv run pytest tests/test_restore_drill.py -q`
  - `uv run python scripts/restore_drill.py`
  - `uv run python scripts/restore_drill.py --dump ../data/backups/drill/memory-bank-drill-20261217-170025.dump`（额外验证 `--dump` 分支）
  - `uv run pytest -q`
- 实现：`backend/scripts/restore_drill.py`（`run_restore_drill` / `DrillReport` / `evaluate_passed` / `diff_json` / `compare_table_counts` / `cleanup_temp_resources` / 确定性夹具与只读确定性 eval）+ `backend/tests/test_restore_drill.py`（18 个纯单测，mock 外部依赖，不读 `.env`/不连服务）

### 默认演练真实输出（run_id=20261217-170025，原样粘贴）

```
=== T6.6 恢复演练（run_id=20261217-170025）===
dump：E:\Memory_Bank\data\backups\drill\memory-bank-drill-20261217-170025.dump（38825 bytes；合成夹具备份=True）
临时源库=memory_bank_drill_20261217170025_src；临时目标库=memory_bank_drill_20261217170025_dst；临时 collection：memory_bank_chunks_drill_20261217170025_base / memory_bank_chunks_drill_20261217170025_rest
备份前各表行数：{'sessions': 12, 'turns': 111, 'messages': 222, 'chunks': 111, 'facts': 113, 'summaries': 2, 'reflections': 2, 'memory_jobs': 0, 'persona': 1}
恢复后各表行数：{'sessions': 12, 'turns': 111, 'messages': 222, 'chunks': 111, 'facts': 113, 'summaries': 2, 'reflections': 2, 'memory_jobs': 0, 'persona': 1}
alembic：head=0007, 源=0007, 恢复=0007
重建（源）：{'chunks': 111, 'active_facts': 105, 'milvus': {'chunks': 111, 'facts': 105, 'total': 216}}
重建（恢复）：{'chunks': 111, 'active_facts': 105, 'milvus': {'chunks': 111, 'facts': 105, 'total': 216}}
eval 基线：data\eval\20261217-170025-restore-drill-baseline.json
eval 恢复：data\eval\20261217-170025-restore-drill-restored.json
eval diff 条数：0
回归断言：soft_delete_chunk_annotation=PASS，stale_summary_reflection=PASS，time_chat_regression=PASS，dual_channel_midrank=PASS，fact_81=PASS，scenario_chunk_quota=PASS，identifier_sparse_raw=PASS
里程碑检查：counts_equal=True，alembic_head_equal=True，chunks_milvus_equal_pg=True，facts_milvus_equal_active=True，facts_only_active_subset=True
正式库/正式 collection 前后一致：True；before={'counts': {'sessions': 0, 'turns': 0, 'messages': 0, 'chunks': 0, 'facts': 0, 'summaries': 0, 'reflections': 0, 'memory_jobs': 0, 'persona': 1}, 'live_collection_entities': 0, 'eval_or_drill_sessions': 0} after={'counts': {'sessions': 0, 'turns': 0, 'messages': 0, 'chunks': 0, 'facts': 0, 'summaries': 0, 'reflections': 0, 'memory_jobs': 0, 'persona': 1}, 'live_collection_entities': 0, 'eval_or_drill_sessions': 0}
清理（kept_temp=False）：{'collection:memory_bank_chunks_drill_20261217170025_base': 'dropped', 'collection:memory_bank_chunks_drill_20261217170025_rest': 'dropped', 'db:memory_bank_drill_20261217170025_src': 'dropped', 'db:memory_bank_drill_20261217170025_dst': 'dropped'}
passed=True
```

### 夹具、eval 与隔离口径（V77）

- **为何默认合成夹具 dump**：本地正式库为空（只有 persona），最新正式备份没有任何对话/facts，无法验证恢复后检索与回归；而真实 LLM 抽取/摘要不可逐字节重复。默认从 T6.1 dev 语料+标注确定性灌入临时源库（无 LLM）：12 sessions、111 turns/messages、113 facts（105 active、8 retracted/superseded）、D03 summaries/reflections 各 2 版；每轮 `created_at` 随 `turn_index` 递增（分钟级）；**chunks 不在夹具 INSERT，由 `rebuild --only index` 从 turns/messages 生成 111 条**。容器 `mb-postgres` 内 `pg_dump -U memory_bank -Fc` 导出到 `data/backups/drill/memory-bank-drill-20261217-170025.dump`（38,825 bytes，独立 `drill/` 子目录、`memory-bank-drill-` 前缀，不匹配正式备份保留/最新 dump 规则），随后 `pg_restore --exit-on-error` 恢复到临时目标库；`--dump` 分支先恢复到临时源副本，再恢复目标并比较（`--dump ...170025.dump` run `20261217-170159` 同样 `passed=True`、diff 0）。
- **确定性 eval（V70 沿用）**：`--eval-only --eval-now <固定时间>` 子进程只读，不调任何 LLM（仅检索 query 向量化调用 DashScope embedding）；输出含表计数、facts/chunks/summaries/reflections 全量状态、逐对话 active facts、43 条 dev query 的召回明细/profile 名次、7 回归断言与汇总指标。为与 T6.2 逐对话隔离状态等价，检索时按 query 所属对话 `session_id` 过滤 Milvus（`_search_path` 的 eval 局部包装），profile 仍读全库 active，`dialogue_states.active_facts` 取证据轮属于该对话的 active facts。基线（temp 源库 + base collection）与恢复后（temp 目标库 + rest collection）逐字段 `diff_json` = 0（两份 JSON 182,263 bytes 逐字节相同）；本次确定性指标摘要：抽取 micro P=1.0/R=.9813（n_expected=107, n_actual=105）、profile hit@1=.0385（1/26）、hit@k=.1538（4/26）、chunk hit@1=.7647/hit@k=1.0（n=17）、V40 dense_miss=1/185、V42 时间解析 4/5=.8；绝对指标因合成全局夹具（profile 全库 active、105 条）与 T6.2 隔离实跑不同，仅用于基线 vs 恢复一致性比对。
- **隔离与清理**：临时库 `memory_bank_drill_<ts>_src/_dst` 由管理员 `memory_bank` 创建（OWNER `mb_app`），`_create_database`/`_drop_database` 强制校验 `memory_bank_drill_` 前缀且拒绝正式库；临时 collection `memory_bank_chunks_drill_<ts>_base/_rest` 按 `init_milvus` 同 schema 创建；`scripts/rebuild.py --only index` 通过子进程环境变量 `DATABASE_URL`/`MILVUS_COLLECTION` 指向临时资源重建 chunks + active facts；`finally` 先删临时 collection 再 `DROP DATABASE ... WITH (FORCE)`，异常路径仍清理并把清理结果/失败与正式快照输出到 stderr 与 logger。实际清理 4 项全 `dropped`；演练后复查 `pg_database` 无 `memory_bank_drill_%`、Milvus 仅 `memory_bank_chunks`、正式库 `__eval__/__drill__` session 计数 0。
- **正式零改动**：演练前后 `_snapshot_formal` 快照完全相等（9 表行数 sessions/turns/messages/chunks/facts/summaries/reflections/memory_jobs 全 0、persona=1；正式 collection 实体 0；`__eval__/__drill__` 0），`formal_unchanged=True`。
- **单测与全量回归**：`tests/test_restore_drill.py` 18 passed（命名、dump 选择/时间戳校验、行数比对、JSON diff、清理顺序与失败继续、live collection 拒绝删除、快照 mock 零改动守卫生效、`evaluate_passed` 聚合、`_run_rebuild` 环境变量覆盖与失败、数据库前缀/正式库拒绝守卫、异常路径仍清理并输出（含清理失败分支）、报告格式化）；全量 `uv run pytest -q`：262 passed, 3 deselected。

### 审计修复（独立审计 P1/P2）

- P1-1：默认合成 dump 从 `BACKUP_DIR/memory-bank-<ts>.dump` 改为 `BACKUP_DIR/drill/memory-bank-drill-<ts>.dump`，避免被正式备份保留策略计为每日最后一份/占用最近 N 次名额或被 `select_latest_dump` 选中；清理了旧残留 3 个合成 dump，`data/backups` 顶层仅剩正式备份 `162944`/`163318` 的 dump+json 对。
- P1-2：异常路径在 `finally` 输出清理结果/失败与正式快照到 stderr，并用 `logger.warning` 记录清理失败；新增单测覆盖。
- P2：修正文档 hit@1 数值（.0385，hit@k=.1538）；文档明确 chunks 由 rebuild 生成、eval 仅调用 embedding；`dialogue_states.active_facts` 改为按对话证据轮归属；`_snapshot_formal` 库名不再硬编码；`_create_database`/`_drop_database` 加前缀与正式库守卫；补齐 `evaluate_passed`/env 覆盖/异常清理/守卫单测。

### 结论

- T6.6 验收命令与期望输出满足（默认合成夹具 dump 38,825 bytes，恢复各表行数与备份前一致、alembic head=0007、chunk 111=111、fact 105=active 105、eval diff 0 且两份 JSON 逐字节相同、7 回归全 PASS、临时资源清理完成、正式库与正式 collection 前后零改动），审计 P1/P2 已修复，提交后复核。

## §T7.1 公开仓库与推送前审计（T7.1）

- 时间：2026-12-17；工作目录 `E:\Memory_Bank`
- 用户确认：明确指示"开始7.1 你push吧 但是push前先审计一下 不要让我的信息泄露了"；另确认 `backend/app/main.py` 的用户阅读注释直接提交（`b2d2f3d docs(memory): add reading note for FastAPI app creation`，仅规范 `# ` 空格，内容不变）
- 公开前审计（全部只读，未找到真实密钥/个人身份信息）：
  - 跟踪文件与全历史文件名：仅 `.env.example` 命中 `.env` 检查；`git log --all --oneline -- .env` 为空；无 `data/`、`*.dump`、`.env`、私钥文件进入过历史；`.env` 与 `data/backups/*.dump` 均被 `.gitignore` 忽略
  - git 身份：`git log --all --format='%an <%ae> | %cn <%ce>' | sort -u` 唯一为 `LT326 <LT326@users.noreply.github.com>`；仅 `refs/heads/main`，无标签
  - 实际密钥比对（不打印值）：读取本地 `.env` 的 `DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY` / `POSTGRES_PASSWORD` / `MB_APP_PASSWORD` / `DATABASE_URL` 中口令，在全部 103 个提交的 462 个唯一 blob 中精确查找 → **NONE**（0 命中）
  - 个人信息模式扫描（全部历史 blob）：无 `C:\Users\*` / `C:/Users/*` / `/home/*/` 本机用户路径、无主机名/用户名命中、无中国身份证号；邮箱仅 `test@example.com`（单测占位）与 `i@izs.me`（`package-lock.json` 的 npm 公开作者）；手机号仅 `13800138000`（单测占位，`uv.lock` 中 `17032264085` 为版本串误报）
  - 密钥模式扫描：`sk-probe-invalid-key`（`smoke_test.py` 探针故意置无效 Key）与 `sk-secret-123456`（`test_health.py` 脱敏单测占位）、`.env.example` 的 `sk-your-deepseek-key`/`sk-your-dashscope-key`/`CHANGE_ME` 均为占位符；无真实 `sk-*`/GitHub token/AWS key/私钥/JWT/Bearer
  - gitleaks v8.30.1（官方 windows_x64 版本，临时目录运行）`gitleaks git E:/Memory_Bank --log-opts="--all" --redact --verbose --report-format json --report-path ...`：`103 commits scanned. scanned ~2220641 bytes (2.22 MB) in 874ms`、`no leaks found`、退出码 0、报告 `[]`
  - 已存在文档中的 `E:\Memory_Bank` 为项目通用的盘符/目录写法（无用户名、主机名或账号信息），保留不动
- 建库与推送（用户确认后执行）：
  - `gh repo create LT326/memory-bank --public --description "Memory Bank：三层记忆 + 混合检索的长期陪伴型 AI（FastAPI / Vue3 / PostgreSQL / Milvus）"` → `https://github.com/LT326/memory-bank`
  - `git remote add origin https://github.com/LT326/memory-bank.git`；`git push -u origin main`（HTTPS + gh 凭据，未打印 token）
  - 校验：`gh repo view LT326/memory-bank --json nameWithOwner,visibility,defaultBranchRef,url` → `{"defaultBranchRef":{"name":"main"},"nameWithOwner":"LT326/memory-bank","url":"https://github.com/LT326/memory-bank","visibility":"PUBLIC"}`；推送 HEAD `b2d2f3dab38dc1040baf98e28a8db86ad57d5842` 与 `git ls-remote origin refs/heads/main` 一致（提交数 104）

## §T7.2 backend CI job（T7.2）

- 时间：2026-12-17；产出：`.github/workflows/ci.yml`（backend job）
- 提交：`ec26fda` 初版 workflow；`45fa7ba` 所有 `uv run` 加 `--frozen`；`46ec4f6` 修复测试的 `.env` 依赖；文档证据见本提交
- 版本 pin（V13 / V81）：`actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1`（v7.0.1）、`astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951`（v10.4.2）；setup-uv `version: "0.12.13"`、`python-version: "3.12"`（runner 实际 `Using CPython 3.12.14`）；mypy 临时安装 `mypy==1.18.2`（不进 `uv.lock`）；触发 `push`(main)+`pull_request`，`permissions: contents: read`，`concurrency: ci-${{ github.workflow }}-${{ github.ref }}` `cancel-in-progress: true`，`ubuntu-latest`，`timeout-minutes: 10`
- 本地预检（无 `.env` / 真实工作树）：
  - `uv run --frozen ruff check .` → `All checks passed!`
  - `uv run --frozen ruff format --check .` → `61 files already formatted`
  - 临时移开仓库根 `.env`（跑完已还原）后 `uv run --frozen pytest -q` → `262 passed, 3 deselected in 3.26s`
  - `uv run --with mypy==1.18.2 mypy app` → `Found 64 errors in 10 files (checked 19 source files)`、退出码 1（类型错误，advisory）；`mypy app scripts` 因 `backup` 模块重名退出 2（因此只纳入 `app`）
- CI 运行记录：
  - 首跑 `50039804578`（main@`45fa7ba`）→ **failure**：`Pytest` 步 `test_embed_texts_batches_and_preserves_order`（`tests/test_embedding.py:54`）触发 `Settings` 42 个字段缺失的 `ValidationError`——该测试未 mock `get_settings()`，本机因存在 `.env` 被掩盖；结果 `1 failed, 260 passed, 1 skipped, 3 deselected in 2.96s`。修复（`46ec4f6`）：仅在 `_patch_client` 中 monkeypatch `embedding.get_settings` 返回 `SimpleNamespace(embedding_batch_size=10, embedding_model="test-embedding", embedding_dim=4)`，不改生产代码；随后本机无 `.env` 复跑 `262 passed, 3 deselected`
  - 绿跑 `50040212576`（main@`46ec4f6`）→ **success**，backend 31s 全绿（https://github.com/LT326/memory-bank/actions/runs/50040212576）：`Ruff check` `All checks passed!`、`Ruff format check` `61 files already formatted`、`mypy 1.18.2 (compiled: yes)`、`Found 64 errors in 10 files (checked 19 source files)`、`mypy advisory exit=1 (0=clean, 1=type errors, non-blocking)`、`261 passed, 1 skipped, 3 deselected in 3.14s`（1 skipped 为 runner UTC 时区下 `test_tz_aware_now_is_converted_to_local`）
  - 变红演练 `50040450193`（draft PR #1，分支 `ci-red-probe`@`a2c4da1`，在 `backend/app/__init__.py` 加未使用 `import os`；本地 `ruff check` 报 `F401` 退出 1）→ **failure**：backend job conclusion=failure，唯一失败步骤 `Ruff check`（`Process completed with exit code 1`）。演练后已关闭 PR #1 并删除 `ci-red-probe` 远端/本地分支，GitHub 分支仅剩 `main`；main 最新绿跑保持 `50040212576`
- 结论：T7.2 验收命令与期望输出全部满足；V13 关闭、V81 已裁决并落盘。
- 独立审计加固（`220e7f2`，非阻塞建议）：job 级 `env.MYPY_VERSION: "1.18.2"` 统一三处版本引用；advisory 步骤在退出码 1 时追加校验 `mypy.log` 含 `Found N errors` 或 `Success: no issues found`，避免 `uv run --with` 自身失败（实测 exit 1）被误当类型错误放行。加固后 run `50041825689`（main@`220e7f2`）→ **success**，backend 32s 全绿。

## §T7.3 security CI job（T7.3）

- 时间：2026-12-17；产出：`.github/workflows/ci.yml` 新增 `security` job
- 提交：`824a536` 新增 security job；`575430a` 修复 gitleaks 解压后同路径 install 失败；文档证据见本提交
- 固定版本：gitleaks `8.30.1`（官方 `gitleaks_8.30.1_linux_x64.tar.gz`，SHA256 `551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb`，解压到 `$RUNNER_TEMP` 并加入 `GITHUB_PATH`）；bandit `1.9.4`；pip-audit `2.10.1`（均 `uv run --frozen --with ...` 临时安装，不污染 `uv.lock`）
- gitleaks：`fetch-depth: 0` 全历史；`gitleaks git --redact --verbose --log-opts="--all"`；无 allowlist（本机 v8.30.1 与 CI 均 0 泄漏）
- bandit：本地 `bandit -r app -ll` → Low 4 / Medium 7 / High 0；`bandit -r scripts -ll` → Low 19 / Medium 12 / High 0；Medium 全为 `B608:hardcoded_sql_expressions`。逐条审阅 `app/main.py:631/648/657/818`、`app/memory/jobs.py:352/397/430`、`scripts/backup.py:306/308/311/316/320`、`scripts/rebuild.py:83/183`、`scripts/restore_drill.py:290/471/747`、`scripts/smoke_test.py:4360/4634`：均为静态列名/表名/where 片段插值，用户值全部走 psycopg `%s` 参数绑定，属误报；故门禁用 `bandit -r app scripts -ll -s B608`（跳过项仅 B608，无 `# nosec`），本地与 CI 均 rc=0、0 issues（Low 23 不计入门禁）
- pip-audit：
  - 审计对象：`uv export --frozen --no-hashes --no-emit-project --all-groups -o "$RUNNER_TEMP/requirements-audit.txt"`（50 个 pinned 依赖，含 dev、不含项目自身）；命令 `pip-audit -r <file> --no-deps --disable-pip --vulnerability-service osv`
  - 首次本地实测 **rc=1**：`Found 4 known vulnerabilities in 1 package` — `orjson 3.13.0`：`PYSEC-2026-4403`（别名 `CVE-2026-111182`/`GHSA-8w9h-qcf8-jg86`，loads hash collisions）、`PYSEC-2026-4404`（`CVE-2026-111186`/`GHSA-gxwc-9pfr-x84p`，dumps heap buffer overflow）、`PYSEC-2026-4405`（`CVE-2026-111189`/`GHSA-xx49-6mph-j9xm`，loads use-after-free）、`PYSEC-2026-4406`（`CVE-2026-120506`/`GHSA-x24x-6cph-g679`，dumps heap buffer overflow）；4 项 `fix_versions` 均空；`orjson` 是 `pymilvus 2.6.18` 的直接传递依赖；GitHub releases 最新仍为 `3.13.0`（2026-10-07）。按卡片停下登记 §C V82
  - 用户裁决（2026-12-17）：选 (a) **显式忽略并记录**——workflow 中逐条 `--ignore-vuln PYSEC-2026-4403/4404/4405/4406` 并注释风险接受理由（本地 Milvus、数据自产、待上游修复后移除复核），不改冻结的 pymilvus 2.6 线、不静默忽略；本地复跑 rc=0：`No known vulnerabilities found, 4 ignored`
- CI 运行：
  - 首跑 `50076263562`（main@`824a536`）：backend 27s 全绿，security 4s **failure**——`Install gitleaks` 步 `install: 'gitleaks' and '/home/runner/work/_temp/gitleaks' are the same file`（解压后已同目录再 install）；修复 `575430a`（改为 `chmod +x gitleaks`、移除 install）
  - 绿跑 `50076511279`（main@`575430a`）→ **success**：backend 33s 全绿；security 22s 全绿，日志：gitleaks `113 commits scanned`、`no leaks found`；bandit `1.9.4`、`Code scanned: Total lines of code: 14192`、`Low: 23 / Medium: 0 / High: 0`；pip-audit `2.10.1`、`No known vulnerabilities found, 4 ignored`
- 结论：T7.3 验收命令与期望输出满足；V82 已裁决并落盘（含 orjson 风险接受记录）。
- 审计收尾（非阻塞建议，已合并入下一次提交）：gitleaks 解压目录改为 `$RUNNER_TEMP/bin` 且只将该子目录加入 `GITHUB_PATH`；workflow 注释补齐"本地 Milvus、数据自产"风险理由；V82 追加 B608 后续项与 win32 环境标记说明。另记：`gitleaks` 日志显示 `113 commits scanned` 而仓库有 114 个提交，差 1 为纯重命名/无内容 diff 的 `bc63871`（gitleaks 只统计有内容变更的提交），非漏扫。

## §T7.4 frontend CI job（T7.4）

- 时间：2026-12-17；产出：`.github/workflows/ci.yml` 新增 `frontend` job；提交 `edd9fb5`（文档证据见本提交）
- 固定版本（V13 / V83）：`actions/setup-node@8fccf151e3ba8038c300f83b40c8fd1e94f9c5ce`（v7.2.0）；`actions/checkout` 复用 v7.0.1 pin；Node 版本由 `node-version-file: frontend/.nvmrc`（内容 `22`）解析；`cache: npm`、`cache-dependency-path: frontend/package-lock.json`；`working-directory: frontend`、`timeout-minutes: 10`；无 Secret，不调用 `scripts/smoke.mjs`
- 步骤：`npm ci` → `npm run typecheck`（`vue-tsc --noEmit`）→ `npm run test`（vitest，全 mock）→ `npm run build`（`vue-tsc --noEmit && vite build`）
- 本地验收（Node v24.15.0 / npm 11.16.0；工作目录 `frontend`）：
  - `npm ci` → `added 98 packages, and audited 99 packages`；`5 moderate severity vulnerabilities`（npm audit 提示，未纳入本卡门禁，记为已知边界）
  - `npm run typecheck` → 退出码 0（无输出）
  - `npm run test` → `Test Files 12 passed (12)`、`Tests 118 passed (118)`、`Duration 1.65s`
  - `npm run build` → `✓ 44 modules transformed`、`dist/index.html 0.69 kB`、`dist/assets/index-BXuzPDA3.css 15.79 kB (gzip 3.29 kB)`、`dist/assets/index-DxLqs3Nx.js 115.47 kB (gzip 40.30 kB)`、`✓ built in 285ms`
- CI 绿跑 `50078940675`（main@`edd9fb5`）→ **success**（https://github.com/LT326/memory-bank/actions/runs/50078940675）：backend 33s、security 28s、frontend 19s 全绿；frontend 关键日志：`Found in cache @ /opt/hostedtoolcache/node/22.23.5/x64`、`node: v22.23.5`、`added 98 packages, and audited 99 packages in 3s`、typecheck 通过、`Test Files 12 passed (12)`、`Tests 118 passed (118)`、`Duration 3.15s`、build 产物与本地一致（`built in 255ms`）
- 结论：T7.4 验收命令与期望输出全部满足；V83 已裁决并回填，V13 补充 setup-node pin。
- 审计备注（非阻塞）：本地验收使用系统 Node v24.15.0 / npm 11.16.0，CI 门禁运行时为 Node 22.23.5 / npm 10.9.9（Node 22 路径已由 CI run 覆盖）；日志 `Found in cache @ /opt/hostedtoolcache/node/22.23.5/x64` 是 setup-node 命中 runner 预装 toolcache，不是 npm 缓存命中（首次运行 `npm cache is not found` 属正常）；`npm run typecheck` 与 `npm run build` 内的 `vue-tsc --noEmit` 重复执行约 2s，按卡片要求保留。

## §T7.5 README（T7.5）

- 时间：2026-12-17；产出：根目录 `README.md`（350 行，中文）
- 提交：`08281fe docs: add README with deployment guide, eval results and CI badge`；文档证据（V84 回填 + 本节）见后续提交
- 内容核对：部署步骤按仓库实际入口核对（`docker compose up -d` → `cd backend && uv sync --frozen` → `init_milvus.py` → `init_pg_role.py` → `alembic upgrade head` → `uv run python -m app.main`；前端 `npm ci && npm run dev` 至 `127.0.0.1:5173`；preview `127.0.0.1:4173`；V64 生产形态写为静态托管 `dist` + `/api` 反代、后端不 CORS 不托管 dist）；端口/版本/脚本参数（backup `--trigger/--dry-run`、rebuild `--only`、restore_drill `--dump`、metrics `--validate/--run/--calibrate/--split`、soak `--turns/--kill-at`、smoke 探针名）均与源码/配置一致
- 评测表数据来源：`docs/spike-results.md` 最终运行（均 2026-12-17）——`20261217-131610`（S7：相关 n=70 min .3416/median .6644/max .8411；不相关 n=401 min .1263/median .3613/max .8970；dense_miss 7；floor=0.34 balanced acc .7219；α 网格 0.3/0.4/0.5 时间 hit@1 1.000 n=5 → 保持 0.4）、`20261217-131950`（dev：micro P=1.000/R=0.991 n=107/106；macro 1.000/0.983 n=12；误记 0/81；profile .346/.731 n=26，chunk .765/1.000 n=17；full/pinned-only retrieval_any .884/1.000 n=43；V40 2/186=.011；V42 4/5=.800；V43 hit@1；7 回归 PASS；死代码 8/8）、`20261217-132454`（held-out 仅报数：抽取 n=5 P/R 1.000；误记 0/3；profile .167/1.000 n=6；chunk .750/1.000 n=4；full/pinned-only .800/1.000 n=10；V40 0/34；V42 1/1；注明另次运行波动）、`20261217-143451`（soak：peak 865≤1187，R10/R30/R60=223/391/654，growth 1.143/1.177；kill@30 恢复 5.97s；14 版摘要 actual completion max 214、diag 297、bigram max .878；验收 1–5 PASS；203 调用 prompt 94,875/completion 6,681；¥0.2205 全高峰，按 V75 假设价 2.0/8.0/0.5、日期 2026-12-17、闲时 00:30–08:30 五折、非官方账单）、`20261217-170025`（恢复演练：dump 38,825 bytes；12/111/222/111/113/2/2/1；alembic 0007；chunks 111/111、active facts 105/105、Milvus 216；eval diff 0 两份 182,263 bytes 逐字节相同；7 回归 PASS；4 资源 dropped；正式零改动）；明确合成语料、held-out 不参与拟合、无 v1.4→v1.5 历史对比（项目从 v1.7 起建，不伪造）
- 卫生与链接检查：
  - `grep -nE 'E:\|C:\|/home/|sk-[A-Za-z0-9_-]{16,}' README.md` → 无命中（NONE）
  - 本地链接 `搭建方案.md`、`docs/开发文档.md`、`docs/spike-results.md`、`.github/workflows/ci.yml` 全部存在
  - `gh api repos/LT326/memory-bank/actions/workflows/ci.yml` → `{"name":"CI","state":"active"}`；`curl -sIL .../badge.svg` → `HTTP/1.1 200 OK`
- CI：README 提交 `08281fe` 的 run `50080824218` → **success**，backend / security / frontend 三 job 全绿（https://github.com/LT326/memory-bank/actions/runs/50080824218）；security 全历史扫描 README 后仍 0 泄漏
- 已知边界已写入 README：LLM 波动、合成集规模、V42 时间解析边界、V29/V34①、CI 不做 PG service/docker-build、mypy advisory、npm audit 5 moderate 未纳入门禁、orjson 4 PYSEC 显式忽略待上游修复、单用户本机无鉴权形态
- 审计收尾（非阻塞建议，已合并入下一次提交）：① `--only facts` 经核对实现/V53 确为「仅重灌 active facts 索引、不重放 LLM 抽取/消解」，README 原表述正确，但 `backend/scripts/rebuild.py` 顶部模块 docstring 与实现/V52/V53 矛盾（旧写"重新抽取+消解"/"index 清 stale"），已同步修正为与 `rebuild()` docstring 一致；README 运维命令注释补充「不清 stale / 不重跑 LLM / --only summary 重算摘要反思」；② dev / held-out / 恢复演练表的时段列「非计费」改为「未记录（未纳入成本核算）」；③ 反思画像更正为每 10 轮触发（增量=上一版画像+新原文；每 5 版或 stale 时全量原文重算）；④ 情景记忆顺序更正为「三路分路召回（每路按 kind 配额）→ 加权 RRF → 余弦门槛 → 时间加分 → top-5」，并补充标定 JSON 文件名 `-calibrate-` 中缀。

## §结项整理（2026-12-17）

- 用户指示：补一份详细介绍架构与项目的说明文档（README 类）；其余两项由主代理按专业判断处理。
- 新增 `docs/架构与面试要点.md`（补齐 `搭建方案.md` §8 目录树）：项目定位与 5 条硬验收证据、总体架构与聊天/流水线时序、PostgreSQL 9 表与 Milvus schema、三层记忆（短期/事实档案/情景检索/反思/Prompt 组装）、幂等与事务边界、API/SSE/前端、评测与压测/备份恢复、CI 工程化、关键取舍与踩坑、面试高频问答、代码阅读路线、已知边界；根 README 文档索引已加入链接。无密钥/本机绝对路径，链接均为仓库内相对路径。
- §C 取舍项正式收口（依据用户授权按专业判断）：**V29** 接受为 v1.7 已知边界（`stale_reason` 单值，多事实先后触发时保留最后一条 fact id；`stale=true` 与重算机制不受影响）；**V34①** 接受为 v1.7 已知边界（chunk 侧不新增 `last_recalled_at`/`recall_count` 列，防霸榜由 `COSINE_FLOOR` + kind 配额 + top-k 承担）；**V42** 接受为 v1.7 已知边界（保留保守规则解析 + LLM 兜底，不引入分词/新依赖；dev 4/5、held-out 1/1）。
- npm audit 处置：本地 `npm audit --json` 显示 5 moderate（0 high / 0 critical）全部来自 devDependency `@vue/test-utils@2.6.0` 的测试链（`js-beautify` → `editorconfig` / `glob` / `minimatch`），`fixAvailable` 是把 `@vue/test-utils` 降到 `2.4.11`（semver-major 旧版本），不强制执行、不引入 breaking 降级；前端 CI 增加 `npm audit --audit-level=high` 门禁（本地实测 rc=0，只放行 moderate、阻断 high/critical），README 与 §C V83 已同步。
- 可选进阶维持设计口径：CI 启动 PostgreSQL service、docker-build job、semgrep 一期不做；orjson `PYSEC-2026-4403/4404/4405/4406` 维持显式 `--ignore-vuln`，待上游发布修复版本后升级并移除忽略项。
