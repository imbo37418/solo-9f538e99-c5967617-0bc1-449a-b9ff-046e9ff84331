# 工件三分类复判台（Flask + NumPy + 两路名额调度）

产线用 **C1/C2/C3 三款内置 NumPy 权重的二分类器**复判工件，推理机全局只能同时跑
**两路**。本项目提供一个 Flask 本地网页：可连续提交工件特征与判定时限、逐路设置
推理延时或模拟故障；服务端用两个工作线程的全局池模拟两个名额，按规则计票、计时、
调度，并在页面上展示每路推理的起止时刻、名额占用和回报先后。

- 两票一致 → **立即回报**；时限（自收件算起）到期仍未凑齐两票一致 → **标记待人工复检**
- 回报 / 转人工后，迟到票只记录、**不改结果**；该件尚未开始的路线 **取消派发**
- 所有工件共享两个名额；推理任务**实际退出**（含延时结束、故障抛出）才释放名额
- 启动方式：`docker compose up --build` → http://localhost:8000

实测：`tests/run_checks.py` 拉起真实服务跑 **47 项断言全部通过**，覆盖
「两票判件 / 两件争用 / 超时未退出」三个规定场景及迟到票、故障、取消派发、
重置、参数校验。完整数据见 [`docs/实测记录.md`](docs/实测记录.md) 与
[`docs/实测记录.txt`](docs/实测记录.txt)。

---

## 1. 需求 → 实现对照

| 需求 | 实现位置 | 实测证据 |
|---|---|---|
| Flask 本地网页、可连续提交特征与时限 | `app/web.py`（页面 + `POST /api/jobs`）、`app/templates/index.html`、`app/static/app.js` | S0/S1/S2 连续提交 J0001~J0008 |
| 三路各自内置二分类权重、NumPy 真实推理 | `app/classifiers.py`（`MODELS` 权重 + `infer()`） | 模型自检标签表；票内返回 p/score |
| 每路延时 / 模拟故障可设置 | `POST /api/routes/config`、页面路线设置卡 | S2 延时 1.5s、S3 延时 4s、S5 故障 |
| 推理机同时只跑两路、各件共享 | `app/engine.py`：`ThreadPoolExecutor(max_workers=2)` + `active` 登记表 | S2 采样 95 次峰值 2/2、从未超 2 |
| 推理实际退出才腾位 | 工作体 `try/finally` 在结果/异常两条路径都注销 `active` | S3 超时后 C3 仍占名额，4000ms 退出后才 `active=0` |
| 时限从收件算起 | `deadline_at = received_at + deadline_sec`；50ms 巡检线程 `_deadline_loop` | S3 收件后 1.7s 观察到已转人工 |
| 两票一致立即回报 | `_finalize_vote()` 锁内计票，同标签≥2 即 `reported` 并分配全局序号 | S1 回报延迟 101ms；S4 151ms |
| 到期未凑齐 → 待人工复检 | `_expire_job()`，原因区分无票/不足两票/分歧/仍在运行 | S3、S6 均验证 `manual` 与原因文案 |
| 迟到票不能改结果 | 终态后到达的票置 `late=True`，不再进入计票 | S4 慢 C3 相反票到达后结果/序号/时刻不变 |
| 尚未运行的模型不再派发 | `_cancel_queued()` 对队列 Future 调 `cancel()`，成功则记 `cancelled` | S6 Y 件三路全部 `cancelled` 且未占名额 |
| 页面显示各路起止与回报先后 | 工件卡片路线表（起止到毫秒+耗时）、甘特图、右侧回报序号列表、事件流 | 页面字段全部来自 `/api/state` |
| Docker Compose 启动 | `Dockerfile` + `docker-compose.yml`（含健康检查） | YAML 已校验；入口/依赖已在本机同版本实跑（见第 6 节待补） |

---

## 2. 目录结构

```
/workspace
├── Dockerfile              # python:3.11-slim + 固定依赖，CMD python -m app.web
├── docker-compose.yml      # 8000:8000，健康检查，Asia/Shanghai
├── requirements.txt        # flask==3.1.3, numpy==2.4.6（本机实测版本）
├── .dockerignore
├── README.md               # 本文件（实现 / 实测 / 待补）
├── app/
│   ├── __init__.py
│   ├── classifiers.py      # 6 维特征定义、3 套内置 NumPy 权重、sigmoid 推理、校验
│   ├── engine.py           # 调度引擎：2 名额池、时限巡检、计票状态机、取消/迟到
│   ├── web.py              # Flask 路由与 JSON API、create_app()、main()
│   ├── templates/
│   │   └── index.html      # 单页工作台
│   └── static/
│       ├── app.js          # 轮询渲染、表单、场景脚本、甘特图（零依赖）
│       └── style.css
├── tests/
│   └── run_checks.py       # 端到端实测（拉起真实服务子进程，47 项断言）
└── docs/
    ├── 实测记录.md          # 分场景实测报告（含时序数据）
    └── 实测记录.txt         # 最近一次完整原始输出
```

---

## 3. 实现说明

### 3.1 三款分类器与内置权重（真实 NumPy 推理）

6 项特征均定义为“越大越差”的偏差/缺陷程度，输入有物理量程与范围校验：

| # | 特征 | 单位 | 量程 scale | 允许范围 |
|---|---|---|---|---|
| 0 | 尺寸偏差绝对值 | mm | 0.50 | 0–0.5 |
| 1 | 表面粗糙度 Ra | μm | 3.00 | 0–3 |
| 2 | 重量偏差绝对值 | g | 2.00 | 0–2 |
| 3 | 硬度偏差绝对值 | HRC | 3.00 | 0–3 |
| 4 | 图像缺陷得分 | 分 | 1.00 | 0–1 |
| 5 | 电参数偏差绝对值 | % | 10.00 | 0–10 |

每条路线是一个线性二分类器，权重为 `app/classifiers.py` 中的出厂常量：

```
xn_i = x_i / scale_i
z    = bias - Σ_i w_i · xn_i
p    = 1 / (1 + exp(-z))
label = 1 (合格 PASS) 若 p ≥ 0.5，否则 0 (不合格 FAIL)
```

| 路线 | 权重侧重 `w`（特征 0..5） | bias | 风格 |
|---|---|---|---|
| C1 尺寸复判器 | `[2.2, 0.6, 0.8, 0.5, 1.2, 0.7]` | 2.2 | 尺寸/重量严 |
| C2 外观视觉复判器 | `[0.6, 2.0, 0.5, 0.8, 2.4, 0.6]` | 2.0 | 粗糙度/图像严 |
| C3 综合均衡复判器 | `[1.2, 1.2, 1.0, 1.0, 1.2, 1.0]` | 2.8 | 均衡、略宽 |

页面「内置二分类权重」折叠区可查看每张权重表与公式；提交后每条票都带回
`probability / score / label`，证明结论来自实际推理而非模拟。四个预置样本
（清晰合格 / 清晰不合格 / 分歧 / 迟到争议）的标签表见实测文档第 1 节。

### 3.2 两名额全局调度

- `Engine` 内唯一的 `ThreadPoolExecutor(max_workers=2)` 就是两个推理名额；
  引擎在整个 Flask 进程中只创建一次（`create_app()` 默认构造单例），
  因此**所有工件、所有网页请求共用同一对名额**。
- 每件工件收件时一次性向池中提交 C1/C2/C3 三个任务；池队列 FIFO，
  多件连续提交时自然形成跨件争用与排队。
- 名额占用以 `Engine.active: {(job_id, route_id): started_at}` 为准：
  工作体 `_run_route()` 真正开始时登记，在正常返回与异常两条路径的
  `finally` 等价区块中 `pop` 注销。模拟延时 `time.sleep(delay)` 与故障
  抛出都发生在登记之后、注销之前，所以“推理实际退出才腾位”。
- 页面名额条与 `/api/state.active / active_count / queue_depth` 直接来自该登记表。

> 说明：Python 线程无法被强杀。若回报/超时发生时某路线已经被工作线程取走
> （`Future.cancel()` 对运行中任务返回 False），它会继续跑完并占住名额，
> 结果按迟到票处理——这正是需求要求的语义，S3/S4 实测覆盖了该竞态。

### 3.3 工件状态机与计票规则

```
                 提交（收件 t0，deadline = t0 + limit）
                            │
                            ▼
                       ┌─────────┐  某标签累计 ≥2 张成功票
                       │ pending │ ───────────────────────────► reported（立即回报，分配全局回报序号）
                       └─────────┘                                   │
                            │ 巡检线程每 50ms 发现 now ≥ deadline      │ 取消该件仍在队列的 Future
                            ▼                                         │ 运行中的路线跑完后记 late
                       ┌─────────┐                                    ▼
                       │ manual  │ ◄──────── 终态：迟到票只记录，不改状态
                       └─────────┘
```

- 计票与终态转换都在 `Engine.lock`（RLock）内完成，票到达与时限巡检不会
  产生“已一致却被超时改写”之类的竞态。
- 故障票（`status=error`）不计入共识，但会显示原因并同样释放名额。
- 进入终态时对 `status=queued` 的票调用 `future.cancel()`：取消成功 →
  票状态 `cancelled`（页面显示“已取消 · 未派发”）；取消失败说明已开跑，
  走迟到票路径。
- 时限原因会区分：三路无返回 / 成功票不足两张 / 已返回但 1:1 或其他分歧 /
  仍有路线运行中，便于产线人工复检。
- `POST /api/reset` 清空页面记录与序号（队列任务取消、运行任务不打断），
  供演示与复测使用。

### 3.4 HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 工作台页面 |
| GET | `/api/health` | 健康检查（Compose healthcheck 用） |
| GET | `/api/meta` | 特征定义、路线元数据、预置样本 |
| GET | `/api/state` | 全量快照：服务器时间、名额占用、队列深度、路线配置+权重、全部工件与票、回报顺序、最近 80 条事件 |
| POST | `/api/jobs` | 提交：`{"features":[6 个数], "deadline_sec": 5}` → 201 工件快照；非法 → 400 |
| POST | `/api/routes/config` | 设置：`{"routes":{"c1":{"delay_sec":1.5,"fault":"none"},"c2":{...},"c3":{...}}}`；`fault` 为 `none`/`error`，延时 0–120s |
| POST | `/api/reset` | 清空记录 |

前端每 500ms 轮询 `/api/state`，并用服务器时间校准浏览器时钟做倒计时；
所有动态区域（名额条、工件卡片、路线表、甘特图、回报顺序、事件流、权重表）
均由原生 JS 渲染，无 CDN / 构建步骤，离线可用。

### 3.5 页面怎么用

1. 左侧「① 提交工件」：6 个特征输入框（带单位/量程），可点预置胶囊
   （清晰合格 / 清晰不合格 / 分歧样本 / 迟到争议样），设判定时限后提交；
   可连续提交多件。
2. 「② 路线延时 / 故障」：分别调 C1/C2/C3 的延时与故障注入，点应用。
3. 「③ 实测场景一键复现」：四个按钮分别自动配置并提交
   **两票判件 / 两件争用 / 超时未退出 / 迟到票不改结果**，可直接在页面上
   观察与 `tests/run_checks.py` 相同的时序。
4. 顶部名额条看两个车道；中间工件卡片看每路状态、起止毫秒、耗时、NumPy
   判定、甘特时序（橙线=时限、黑线=终态）与结论；右上「回报先后顺序」
   按全局序号列出每次回报；右下事件流记录提交/开始/完成/故障/取消/回报/
   超时/迟到。

---

## 4. 启动方式

### 4.1 Docker Compose（交付方式）

```bash
cd /workspace
docker compose up --build
# 浏览器打开 http://localhost:8000
# 停止：docker compose down
```

- 容器内服务监听 `0.0.0.0:8000`，宿主机映射 `8000:8000`；
- 内置 `HEALTHCHECK` 调 `/api/health`；`TZ=Asia/Shanghai`；
- 应用状态在进程内存中，容器重建 / 重启即清空（本需求为本地复判演示，
  不要求持久化；见待补事项）。

> 注意：`Engine` 的两名额池是**进程内单例**。当前 Compose 只启动 1 个
> 容器、容器内只用 Flask 单进程（`python -m app.web`，`threaded=True`）。
> 若将来改用 gunicorn 多 worker 或多副本，必须先把名额调度改为外部
> （Redis/数据库 + 锁或独立调度服务），否则两个名额会按进程翻倍。

### 4.2 本地直接运行（本环境实测方式）

```bash
python3 -m pip install -r requirements.txt   # 已在 Python 3.11.2 验证
python3 -m app.web                           # 默认 0.0.0.0:8000；PORT 可改
# 打开 http://localhost:8000
```

### 4.3 跑自动化实测

```bash
python3 tests/run_checks.py
# 自动选空闲端口、子进程启动 python -m app.web、执行 47 项断言后关闭服务
# 期望末行：实测断言合计 47 项：PASS 47，FAIL 0，退出码 0
```

---

## 5. 实测结果摘要（交付前已执行）

最近一次完整运行（最终代码）：**47 项断言 PASS / 0 FAIL，退出码 0**。

规定的三个场景：

1. **两票判件**：`clear_pass` 三路 NumPy 均判合格；C1+C2 在收件后约
   **100 ms**（两次运行实测 101/102 ms）一致回报 `合格`（#1），结论与权重计算一致，起止/耗时齐全。
2. **两件争用**：A、B 相隔 0.15s 提交、各路 1.5s；50ms 采样 95 次，
   并发峰值 **2/2 且从不超限**；A 路线 0ms 开跑，B 最早路线相对 A 收件
   **1.50s** 才启动、最晚路线相对自身收件排队 **2.85s**；A(#2) 先于 B(#3)
   回报，收尾 `active=0, queue=0`。
3. **超时未退出**：分歧样 + C3 延时 4s + 时限 1s；到期转 `manual`
   （原因记录 1:1 分歧且 C3 在跑）；收件后 1.7s 时 C3 仍 `running`、
   名额 `active=1` 指向 `J0004/C3`；C3 满 **4000ms** 退出后才
   `active=0`，其相反票记 `late=True`，工件保持待人工复检、回报数不增。

额外验证：迟到相反票不改结果（S4，回报延迟 151ms，C3 3s 后到达被忽略）、
模拟故障路径与名额释放（S5）、争用中到期的三路确定性 `cancelled`（S6）、
reset 序号重置（S7）、首页/静态资源/四类 400 校验（S0/S5）。

交付前改动核对：

- `python3 -m py_compile app/*.py tests/run_checks.py` 通过；
- `node --check app/static/app.js` 通过；
- `docker-compose.yml` 经 PyYAML 解析，服务/端口/构建段正确；
- 8000 端口独立启动冒烟通过（健康检查、首页、提交、回报、中文 JSON）；
- `git status` 显示新增文件均在工作区（本任务未要求提交，故未创建 commit）。

---

## 6. 待补事项 / 已知限制

1. **Docker Compose 未在本沙箱实跑**：环境无 `docker`/`docker compose`
   二进制且无 root/sudo，无法执行 `docker compose up --build`。已用
   YAML 解析校验 compose，并以同一 Python 3.11.2 + 同一固定依赖版本
   直接运行 `python -m app.web` 完成全部实测；交付环境请首次执行
   `docker compose up --build` 并确认 `/api/health` 与容器健康状态。
   Dockerfile 依赖层使用的 `flask==3.1.3 / numpy==2.4.6` 即本机
   已成功安装并运行的版本（x86_64 + cp311 wheel）。
2. **Flask 内置开发服务器**仅适合本地产线演示/复判工位；若要长期运行，
   建议换 gunicorn（**必须 `--workers 1`** 或把调度外置），并加
   `--threads` 与超时配置；当前后台调度线程与 Flask 线程模型已验证可用。
3. **状态仅存内存**：重启/重建容器后工件、票、事件清空，无持久化、
   无登录鉴权与操作审计。若产线需要留痕，建议加 SQLite/PostgreSQL 落库、
   人工复检确认接口（`POST /api/jobs/<id>/review`）与用户鉴权。
4. **权重与样本为演示内置常量**：三套权重用于真实 NumPy 推理与可复现
   场景，尚未对接真实模型文件 / 模型服务；接产线时把 `classifiers.MODELS`
   替换为实际导出的权重（或 ONNX / 推理服务）即可，调度层无需改动。
5. **前端未做浏览器自动化截图**（环境无 Chromium）；JS 仅通过语法检查
   与 API 级联调，建议交付环境用页面上四个一键场景按钮做一次人工目视
   验收（重点看甘特图与毫秒时间）。
6. 模拟延时通过 `time.sleep` 占位，精度受调度影响（实测 4000ms 档位
   记账 4000ms、断言容差 ±800ms）；若需要更精确的时序标定，可改为
   可配置的模拟推理时钟或注入真实推理负载。
7. 未提供 CI / 测试依赖清单；`tests/run_checks.py` 仅依赖标准库 +
   flask/numpy（被测服务所需），可在 CI 中 `pip install -r requirements.txt`
   后直接执行并以退出码判定。
