# 笔记续写服务（短语约束 / 可中断恢复 / 动态合批）

一个用 FastAPI + NumPy 实现的词级文本生成试跑服务。内置**固定权重**的小型
RNN（权重由硬编码种子确定性生成，无需训练），按用户提供的**种子**采样生成
指定长度的 token。面向值班交接场景：续文可以要求**包含指定状态短语**、
**避开已停用说法（禁用短语）**。重点能力：

- 试跑页可选填 **1 条必含短语**和最多 **3 条禁用短语**；每条由现有词表中的
  **1～4 个词**组成，约束只作用于生成段（提示词不参与约束判定）；
- 提交时先做**恰好长度可行性检查**：不存在满足全部约束的续文时，返回
  中文原因并**拒绝接单**（不写入请求）；
- 每一步先筛出「仍能按指定长度满足全部约束」的 token，把模型概率在候选集上
  **归一化后再采样**；自动机 + 记忆化 DP 保证每条最终序列必然满足约束；
- 约束不同的请求可以**合批**：共享同一次批前向，逐请求过滤/采样；
- 同一输入（含短语约束）和种子，**单跑、混批、重启续写**的 token 序列
  逐 token 完全一致；
- 生成过程中可以随时插入新请求，动态**合批**；
- 进度持久化到 SQLite，网页凭**请求号 + 最后收到的序号**续读，不重号、不跳号；
- 服务重启后从已存进度接着生成，**不重算**任何已保存的 token，最终结果与
  全程不中断时逐个一致；
- 每生成 4 个 token 至少落盘一次（完成/停止时再强制落盘一次）。

## 目录结构

```
app/
  vocab.py        固定词表与文本编解码（含值班状态/停用词，均为追加，旧 id 不变）
  constraints.py  短语解析校验、禁用短语 AC 自动机、必含短语 KMP、
                  恰好长度可行性 DP、逐 token 过滤-归一化-采样
  model.py        固定权重 RNN（NumPy），保证与批次形状无关的位级确定性
  db.py           SQLite 持久层（请求 / token / 生成状态 / 约束参数）
  scheduler.py    后台单 worker：合批推进、约束过滤、按 4 token 落盘、重启恢复
  main.py          FastAPI 应用工厂、JSON API 与试跑网页
scripts/
  build_weights.py    生成确定性权重文件 weights.npz
  smoke_real_server.py 对真实 uvicorn 进程的黑盒自测（混批/约束/重启/硬杀）
tests/           pytest：模型确定性、API、合批一致性、约束、重启恢复
Dockerfile, docker-compose.yml
```

## 用 Docker Compose 启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

SQLite 数据库位于命名卷 `note-data:/data`，因此容器重启或重建后进度仍在。
健康检查访问 `GET /api/requests`。

网页上可以：

1. 输入提示词、种子、生成长度，可选填一条**必含短语**和最多三条**禁用短语**
   （每条 1～4 个词，词必须来自 `/api/vocab` 返回的固定词表；页面内嵌词表与
   可点击示例），提交后通过长轮询流式读取；
2. 短语不合法或在指定长度下无解时，提交会收到 HTTP 400 与中文原因
   （例如长度短于必含短语词数、必含短语本身包含禁用短语），页面红字提示且
   不会生成请求；
3. 生成完成后页面会对照短语做一次客户端校验并显示通过/未通过横幅；
4. 在「断点续读」区填入请求号（如 `R000001`）和最后收到的序号，从该序号
   之后继续读取已保存的 token；
5. 连接中断（含服务重启）后，页面会按当前游标自动重连，不丢、不重、不跳。

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/generate` | 入参 `{prompt, seed, length, required_phrase?, forbidden_phrases?}`，返回 `request_id` |
| GET  | `/api/vocab` | 固定词表 `words` 与短语条数/词数上限 |
| GET  | `/api/requests/{id}` | 查状态、已保存 token 数与约束参数 |
| GET  | `/api/requests/{id}/tokens?after_seq=N&wait=S` | 读 `seq > N` 的已存 token；`wait` 为长轮询秒数（内部上限 10s） |
| GET  | `/api/requests` | 列出全部请求 |

`POST /api/generate` 的短语字段：

- `required_phrase`：字符串，可省略；一条由 1～4 个词组成的短语，其 token id
  序列必须在生成段中**连续出现至少一次**。
- `forbidden_phrases`：字符串数组，可省略/空；最多 3 条，每条 1～4 个词；
  其 token 序列在生成段中**一次都不得出现**（单词禁用短语即禁用该词）。
- 为兼容不同试跑客户端，接口还接受别名：`required_phrases` / `must_include` /
  `must_contain` / `required`，`forbidden` / `banned_phrases` /
  `exclude_phrases` 等，以及嵌套的 `constraints: {required, forbidden}`。
- 校验或可行性失败返回 `400 {"detail": "中文原因"}`；成功创建后返回
  `200 {"request_id": "R000001", "status": "queued"}`。

token 序号 `seq` 从 1 开始连续编号。续读只需要把上一次收到的最大 `seq`
作为 `after_seq` 传回即可。

## 短语约束的求解与确定性

- **匹配状态**：禁用短语构建 Aho-Corasick 自动机（≤3 条 × ≤4 词），
  任何一步转移落到终态即说明该 token 会完成一条禁用短语，直接不可选；
  必含短语用 KMP 跟踪前缀匹配，完成后置 `required_seen` 并按 border 回退，
  因此自重叠短语（如 `a a` 出现在 `a a a`）也能正确计数。
- **恰好长度可行性**：对 `(自动机状态, KMP 位置, 已含必含)` 有限状态空间做
  长度维布尔 DP `can[r][state]`。提交前用它判断 `can[length][初始状态]`，
  无解即拒绝接单并给出定位原因；生成时每一步对每个候选 token 查
  `can[remaining_after][next_state]`，只保留可行 token。
- **采样**：`q = probs[kept] / sum(probs[kept])`，随后每个 token 仍只调用
  一次请求专属 `Generator.choice`。由于被选中的 token 必在可行集内，归纳
  可知最终序列一定满足全部约束；随机性只决定在合法续文中的选择。
- **合批**：一个批次里每个请求可以有不同约束；批前向仍是同一条形状无关的
  显式归约路径，过滤与采样逐请求独立进行，不触碰其他请求的 RNG。
- **重启恢复约束状态**：约束参数随请求存入 `requests.constraints_json`
  （旧库启动时自动 `ALTER TABLE` 补列）。重启后从 SQLite 重建 RNG/RNN
  状态，并**重放已保存 token** 重建短语匹配状态；已保存 token 永不重算，
  崩溃时未落盘的在途 token 从上个检查点重生成，与约束自动机状态严格对齐。

## 确定性设计要点（为什么单跑和混跑一致）

- 所有线性层都用**显式特征轴归约**
  `np.sum(x[..., :, None] * W, axis=-2)`，而不是 `dot/matmul`，累加顺序
  只取决于特征维、与批次维无关；偏置显式 reshape 成 `(1, O)`，避免
  `(B,O)+(O,)` 广播在不同 B 下走不同的成对加法路径。
- 单请求就是批次大小为 1 的同一条代码路径，不存在两套实现。
- 每个请求持有独立的 `numpy.random.Generator`，每个生成 token 只调用一次
  `choice`；合批/插入/退出都不会触碰其他请求的 RNG 状态。
- 提示词只做前向（不采样、不消耗 RNG），因此生成流是 `(种子, 提示词)`
  的纯函数。

## 持久化与恢复

- 三张表：`requests`（请求参数与状态）、`tokens`（按 `(request_id, seq)`
  主键，天然防重号）、`gen_state`（RNG 状态 pickle、RNN hidden、上一 token、
  下一序号）。
- 落盘在单条事务里完成 token 写入、状态更新和状态机切换，读到的快照不会
  出现「状态已 done 但 token 没写完」。
- 重启时对仍是 `running` 的请求，从 `gen_state` 重建 RNG/hidden/prev，从
  `next_seq` 继续；崩溃时未落盘的在途 token（不足 4 个）会从上个检查点重新
  生成，已保存的 token 永不重算。

## 本地自测（无 Docker 时）

依赖安装到独立目录（或虚拟环境）后：

```bash
python scripts/build_weights.py app/weights.npz
python -m pytest tests/
SMOKE_PYLIBS=<依赖目录> python -I scripts/smoke_real_server.py
```

`smoke_real_server.py` 会真实拉起/杀掉 uvicorn 子进程（入口与容器内
`uvicorn app.main:app` 完全一致），覆盖：单跑/混批 token 一致性、游标续读、
生成中途重启、三次连续重启后的逐 token 一致性，以及新增的**短语约束**场景：
约束不同的两个请求混批后与各自直跑参考逐 token 一致、必含/禁用短语语义
校验、非法/无解订单的 400 中文原因、以及带约束请求被 **SIGKILL 硬杀**后从
SQLite 恢复并与不中断参考序列逐 token 一致（含短语跨边界重叠）。

约束功能的单元/集成测试集中在 `tests/test_constraints.py`（26 个用例，
含 5 组短语重叠形态 × 3 个种子、API 拒单不落库、异构混批、两次重启恒等）。

## 可调环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `APP_DATA_DIR` | `/data` | SQLite 存放目录 |
| `APP_WEIGHTS_PATH` | 应用目录下 `weights.npz` | 固定权重文件 |
| `APP_TICK_INTERVAL` | `0.05` | 每个批次步的间隔秒数（自测可调慢以便中途杀进程） |
