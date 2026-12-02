# 交付说明：值班交接短语约束续写

日期：2026-12-02　分支：`main`（工作区改动，未提交）

## 1. 需求与实现对照

| 需求（值班交接续文） | 实现 |
| --- | --- |
| 续文使用指定状态短语、避开已停用说法 | 新增短语约束解码：1 条**必含短语** + 最多 3 条**禁用短语**，每条 1～4 个词且必须来自固定词表 |
| 短语由现有词表的 1～4 个词组成 | `app/constraints.py: parse_phrase/build_constraints`，复用 `app/vocab.py` 的分词正则与 `TOKEN_TO_ID`；词表仅**追加** 30 个值班/状态/停用词（duty/shift/handover/complete/clear/ready/legacy/deprecated/obsolete/retired 等），原有 107 个词的 id 全部不变（词表 107 → 137） |
| 约束只作用于生成段 | 匹配器在提示词 prime 之后才启动，只跟踪采样出的 token；提示词中的短语不计入满足条件（有专门测试 `test_constraints_apply_to_generated_segment_only`） |
| 没有恰好达到长度且满足约束的续文时提示原因并拒绝接单 | 提交时用长度维布尔 DP 做可行性预检 `preflight()`；无解返回 `HTTP 400 {"detail": 中文原因}`，且**不写 requests 行**（测试断言请求数不增加）。原因可定位：长度短于必含词数、必含短语本身包含禁用短语、长度恰等于短语时触发禁用等 |
| 每步先筛出仍能按指定长度满足全部约束的 token，概率归一化后再采样 | `FeasibilityTable.allowed_ids` + `choose_constrained_token`：AC 自动机（禁用）+ KMP（必含，支持自重叠）+ `can[r][state]` DP 筛选；`q = probs[kept]/sum` 后一次 `Generator.choice` |
| 约束不同的请求可以合批 | 调度器仍对整批做一次形状无关的 `forward`，随后逐请求用各自的 `ConstraintSet/FeasibilityTable/匹配状态/RNG` 过滤采样；测试用 2 个不同约束请求 + 1 个无约束请求同批验证 |
| 同输入同种子：单跑 / 混批 / 重启续写 token 序列一致 | 批前向位级确定性沿用基线设计；约束过滤是 `(约束, 前缀状态, 剩余长度)` 的纯函数；每 token 仍只一次 RNG 调用。新增测试把 API 序列与独立直线参考 `reference_constrained` 逐 id 比对，并覆盖异构混批、1 次与 2 次重启；真实 uvicorn 冒烟覆盖 SIGTERM 与 **SIGKILL 硬杀**后的约束重启 |
| 重启后从已保存生成进度继续 | 约束参数存入 `requests.constraints_json`（旧库自动 `ALTER TABLE` 补列）；重启重建 RNG/RNN 状态后**重放已保存 token** 重建短语匹配状态；已保存 token 不重算，未落盘在途 token 从上一检查点重生成 |
| 用 Docker Compose 启动试跑页 | `docker compose up --build`（配置已校验；本沙箱无 docker CLI/daemon，未能实际执行，见第 4 节）；试跑页新增短语输入、词表/示例、400 原因展示与完成后的约束校验横幅 |
| 交付前核对、试跑短语重叠和中途重启、写明内容/结果/未完成项 | 见第 2～4 节；短语重叠（自重叠、跨边界重叠、必含是禁用前缀等 5 组形态 × 多种子）与中途重启（TestClient 模拟 + 真实进程 SIGKILL）均已实测 |

## 2. 改动文件

**新增**

- `app/constraints.py`（约 470 行）：短语解析与中文校验错误；`ConstraintSet`；
  禁用短语 Aho-Corasick 自动机（带全局缓存）；必含短语 KMP（含 border 回退，
  支持重叠出现）；`FeasibilityTable` 恰好长度可行性 DP 与逐步候选筛选；
  `preflight()` 拒绝原因诊断；`choose_constrained_token()` 过滤-归一化-采样
  共享实现（调度器与测试参考共用同一规范路径）。
- `tests/test_constraints.py`（38 个用例/参数化）：解析规则、预检拒单、
  重叠形态不变量、纯引擎确定性、API 拒单不落库、别名字段、`/api/vocab`、
  单跑参考一致性、异构混批一致性、约束重启恒等、两次重启恒等、生成段边界。
- `DELIVERY.md`（本文件）。

**修改**

- `app/vocab.py`：追加 30 个值班交接/状态/停用词（旧 id 不变）。
- `app/db.py`：`requests` 增加 `constraints_json` 列（建表语句 + 旧库
  `PRAGMA table_info` 后 `ALTER TABLE` 迁移）；`RequestRecord.constraints`；
  `create_request(..., constraints=)`；行映射统一为 `_record_from_row`。
- `app/scheduler.py`：`_Job` 持有 `ConstraintSet/FeasibilityTable/matcher`；
   pickup/recover 从持久化载荷重建约束，recover 时重放 token 重建匹配状态；
  `_advance_batch` 改为一次共享 `forward` 后逐请求采样——无约束请求走与基线
  完全相同的 `rng.choice(V, p=probs)` 路径（保证旧参考序列不变），有约束请求
  走筛选+归一化路径；序号/剩余长度按 `next_seq + len(pending)` 精确计算。
- `app/main.py`：`GenerateRequest` 增加 `required_phrase/forbidden_phrases`
  及多种别名（`must_include`/`banned_phrases`/`constraints:{...}` 等）与
  字符串→列表兼容；POST 先解析校验、再预检，400 返回中文原因后才建单；
  新增 `GET /api/vocab`；请求详情/列表返回约束摘要；试跑页 HTML 增加
  必含 1 框 + 禁用 3 框、可展开词表与可点击示例、客户端同规则校验、
  400 `detail` 展示、完成后短语约束复核横幅；内联 JS 通过 `node --check`。
- `scripts/smoke_real_server.py`：新增第 5 组黑盒场景（约束异构混批双请求
  对参考、短语语义校验、400 拒单、带约束请求 SIGKILL 硬杀重启后逐 token
  恒等与约束校验）及 `reference_constrained/contains_phrase/check_constraints`。
- `README.md`：能力、目录、页面/API、约束求解与确定性、自测说明同步更新。

`Dockerfile`、`docker-compose.yml`、`requirements.txt`、`pytest.ini`、
`.dockerignore` 未改逻辑（compose YAML 已用 PyYAML 解析通过；Dockerfile 的
权重烘焙命令与依赖安装在本地以同版本依赖等价验证）。

## 3. 实测结果（本环境：Python 3.11.2 + 项目钉版依赖，装入 `/workspace/.venv`）

### 3.1 自动化测试

- `python -m compileall app scripts tests`：通过。
- `python -m pytest tests/`：**37 passed, 1 warning**（基线 10 个 +
  约束新增 27 个；warning 仅为 Starlette TestClient 的 anyio 弃用提示）。
- 关键覆盖结果：
  - 5 组短语重叠形态（`shift handover complete`+双禁用、自重叠 `a a`、
    共享尾词 `new model`/`old model`、跨边界 `all systems clear` 与
    禁用 `clear status`、必含是禁用前缀 `duty`/`duty roster`）× 3 种子，
    直线参考两次运行逐 id 相同且必含出现/禁用缺席；
  - API 拒单 5 类（长度不足、必含含禁用、未知词、5 词、4 条禁用）均 400
    且请求表行数不增加；
  - 异构混批（约束 A / 约束 B / 无约束 C）三个序列分别等于各自参考；
  - TestClient 模拟重启（1 次与 2 次）后合并序列等于约束参考、seq 连续。

### 3.2 真实 uvicorn 黑盒冒烟（`scripts/smoke_real_server.py`，ALL PASS）

```
[mixed-batch] R000001: PASS (28 tokens)
[mixed-batch] R000002: PASS (28 tokens)
[resume-cursor] PASS (cursor=28, total=28)
[restart] killing server at 4 saved tokens (of 60)
[restart] saved tokens unchanged: PASS
[restart] seq continuity: PASS; token identity vs uninterrupted run: PASS
[multi-restart] restarts=3; seq continuity: PASS; identity: PASS
[constrained-mixed] A R000005: PASS solo/mixed identity (36 tokens)
[constrained-mixed-A] required phrase present: PASS 'shift handover complete'
[constrained-mixed-A] forbidden phrase absent (131, 132): PASS   # legacy deprecated
[constrained-mixed-A] forbidden phrase absent (133,): PASS        # obsolete
[constrained-mixed] B R000006: PASS solo/mixed identity (36 tokens)
[constrained-mixed-B] required phrase present: PASS 'all systems clear'
[constrained-mixed-B] forbidden phrase absent (115, 113): PASS    # clear status 跨边界
[constrained-mixed-B] forbidden phrase absent (118,): PASS        # standby
[constrained-reject] status=400 reason='无法接单：指定长度为 2 个 token，而必含短语…有 3 个词…' -> PASS
[constrained-hard-restart] SIGKILL at 4 saved tokens (of 60) for R000007
[constrained-hard-restart] saved prefix unchanged: PASS
[constrained-hard-restart] seq continuity: PASS; token identity vs uninterrupted constrained run: PASS
[constrained-hard-restart] required phrase present: PASS 'shift handover complete'
[constrained-hard-restart] forbidden phrase absent (131, 132): PASS
[constrained-hard-restart] forbidden phrase absent (115, 113): PASS
=== SMOKE RESULT === ALL PASS
```

### 3.3 以容器同一入口手工起服务（`uvicorn app.main:app --host 127.0.0.1 --port 8000`）

- `GET /` → 200（13.8 KB），页面包含 `reqPhrase/fb0/fb1/fb2`、「必含短语」
  「禁用短语」、词表加载与约束复核脚本；内联脚本抽取后 `node --check` 通过
  （含 Python 三引号转义后的真实 JS）。
- `GET /api/vocab` → `vocab_size=137, words=135, max_phrase_words=4,
  max_forbidden_phrases=3`，含 `shift/deprecated`。
- 三条拒单均为 400 + 中文原因（长度 / 冲突 / 未知词）。
- 提交 `seed=909, length=48, required="shift handover complete",
  forbidden=["legacy deprecated","clear status"]` → `R000001`，流式收齐
  48 token、seq 1..48；实际续文末尾为 `…an shift handover complete`，
  两条禁用短语均未出现；`GET /api/requests/R000001` 正确回显约束 id。
- 最坏性能（L=512、1 条 4 词必含 + 3 条 4 词禁用）：预检 ~21 ms、DP 建表
  ~12 ms、单次候选筛选 ~8.6 µs。

## 4. 未完成项与限制（如实说明）

1. **本沙箱没有 Docker CLI 也没有 daemon（无 `docker`/`docker-compose`
   二进制、无 `/var/run/docker.sock`、无 root/sudo），因此未能在本机实际执行
   `docker compose up --build`。** 已完成的等价验证：compose YAML 解析通过；
   Dockerfile 内的依赖安装（requirements 钉版在 venv 中安装成功）与
   `python scripts/build_weights.py <path>/weights.npz` 烘焙步骤均实际执行
   成功；容器 CMD（`uvicorn app.main:app`）由 `scripts/smoke_real_server.py`
   以同一入口真实拉起/杀进程做了黑盒验证（含重启与硬杀）。在有 Docker 的
   环境执行 `docker compose up --build` 后打开 http://localhost:8000 即可。
2. 未用真实浏览器做点击级 E2E（环境无浏览器自动化）；页面 JS 已通过
   `node --check`，其短语解析/包含判定与后端同正则、同语义，且后端 API 已
   全部实测；页面的完成后约束横幅为 best-effort 展示，真正的约束保证在服务端。
3. 为运行验证在 `/workspace/.venv` 建了虚拟环境（已被 `.gitignore`/
   `.dockerignore` 排除）；验证用的 `app/weights.npz` 与 `__pycache__`
   已清理——镜像构建时会重新烘焙，直接 `uvicorn` 启动时 lifespan 也会在
   权重缺失时自动生成。
4. 仓库 git 索引在交付环境快照中为空（HEAD 中基线文件在 `git status` 里
   表现为 staged-deleted、工作区文件为 untracked），这是环境初始状态，
   非本次改动所致；按约定未执行 commit。改动可直接在工作区审查，
   与 HEAD 基线的逐文件对比可用 `git show HEAD:<path>` 后 diff。
5. 模型仍是基线那个固定权重的小型 RNN：约束是**硬解码保证**（合法序列必满足
   短语），但短语出现的具体位置/措辞分布仍由固定模型概率与种子决定；未做
   训练或权重更新（符合基线设计）。

## 5. 复现命令

```bash
# Docker（交付目标方式）
docker compose up --build        # 打开 http://localhost:8000

# 无 Docker 的本地验证
python scripts/build_weights.py app/weights.npz
python -m pytest tests/                       # 37 passed
python scripts/smoke_real_server.py           # === SMOKE RESULT === ALL PASS
```

页面示例：必含 `shift handover complete`；禁用 `legacy deprecated`、
`obsolete`（或 `clear status` 等跨边界重叠短语）；长度建议 ≥ 12 且不小于
必含短语词数。故意提交长度 2 + 3 词必含短语，可看到 400 中文拒单提示。
