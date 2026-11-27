# Market Radar 本地迁移与下一会话交接文档（Handoff）

> 本文档供**本地环境的新 AI 会话**在启动时第一时间阅读，用来在 30 秒内完整对齐项目唯一目标、已完成资产、工程规范与下一步执行顺序，避免重复讨论和返工。

---

## 1. 项目的唯一目标与核心战略（不可偏离）

- **唯一目标**：利用开发者的**逆向与系统底层经验优势**，**寄生已有强付费意愿的软件生态**，快速创造**真实现金流**（72 小时验证闭环，当前聚焦**国内人民币市场**）。
- **战略转向结论（已完成复盘）**：
  1. **放弃“先拍脑袋选私域社区 → 被动拉官方论坛”的旧思路**（此前 `Cursor`/`Obsidian` 已隔离，`n8n` 偏开源运维 Sidecar，未能打满逆向/底层非对称壁垒）。
  2. **转向“公域大平台主动三层侦察 → 倒推高利寄生宿主”**：
     - **第一层（`layer1_paid_demand`）**：找已经在掏钱求助、找人写脚本、或评论区密集问价/求链接的现成买单点；
     - **第二层（`layer2_competitor_pain`）**：找已经卖起来但老客在骂娘（太贵/导出受限/卡死/不稳定）的商用软件/插件，走 `BENCHMARK` 通道用底层能力降维截胡；
     - **第三层（`layer3_workflow_bottleneck`）**：找靠软件挣钱人群（电商/剪辑/设计/财税/外贸/工程）在闭源客户端上的结构性本地卡点，兼做交叉验真与 L5 冷启动阵地。
  3. **国内第一站**：**小红书**（同时覆盖三层信号 + 自带 30 秒演示录屏 72 小时收款闭环）；**第二站预留**：**闲鱼 + 淘宝追评**（底层的 `OpenCLI` 已自带 `xianyu` 与 `taobao` 适配器，等小红书跑出高潜宿主后再切入定客单与看追评差评）。
- **国内合规生死线（必须严格执行）**：
  - **绝不碰**：破解官方 VIP/付费墙、逆向国内大厂（微信/抖音/淘宝/小红书等）云端私有协议做群控/自动私信/抢单/未授权抓他人隐私数据、内存 Hook 强风控社交电商客户端。
  - **只做高壁垒安全区**：① 纯本地只读解析用户自有数据/工程文件/本地 DB 导出与无损迁移；② 系统级原生高性能本地工具（解决大表/海量素材/批量音视频卡死）；③ 基于本地文件监听/标准 UIA/剪贴板/本地端口桥接的稳定桌面 Sidecar。

---

## 2. 当前仓库已完成的全部资产

- **代码仓库**：`git@github.com:baixobai/market_radar.git`（`main` 分支，离线单测 10/10 全通过）
- **核心架构**：4 阶段 + 2 支撑包，单向依赖，所有规则见 [ENGINEERING_STANDARDS.md](./ENGINEERING_STANDARDS.md)。
- **已就绪的小红书第一版能力**：
  - [config/probes.yaml](../config/probes.yaml)：`xhs_cn_v1` 三层主动侦察词表（每层 6 组种子词，默认 `interval_sec: 12.0` 节流）。
  - [core/collect/adapters.py](../core/collect/adapters.py)：已注册 `xiaohongshu` 适配器与补抓器，通过子进程调用 **`Agent-Reach 1.6+`**（底层走 `OpenCLI + CloakBrowser`），支持单行 JSON 解析、中文计数解析（`1.2万`/`350+`）、跨词 `note_id` 去重、正文+评论+楼中楼补抓、`NEED_LOGIN` 优雅中断，以及按需调用 `opencli xiaohongshu download` 下载笔记截图的 `download_xiaohongshu_media()`。
  - [plugins/commercial/cn_cashflow.yaml](../plugins/commercial/cn_cashflow.yaml) & [plugins/technical/cn_local_moat.yaml](../plugins/technical/cn_local_moat.yaml)：国内人民币变现 + 合规逆向安全区双轨插件。
  - [run.py](../run.py)：已接通 `probe` 命令，自动串联 `检索入库 -> Decision Model 分诊 -> 对 PAIN / COMPETITOR_BENCHMARK / BUDGET_DEMAND 三类钱味信号精准补抓正文与评论 -> 输出三层高亮榜单`。
  - [docs/XHS_CN_PLAYBOOK.md](./XHS_CN_PLAYBOOK.md)：本地安装与全命令操作手册。
- **注意（未入 Git 的运行期文件）**：`.env`、`data/radar.db`、`data/evolution.jsonl` 在 `.gitignore` 中，本地需新建 `.env` 并填入 `DASHSCOPE_API_KEY`。

---

## 3. 本地新会话的标准执行顺序（严禁跳步）

### Step 1：检查并补齐本地运行环境
1. 确认 Python 3.10+、Node.js 22+、`uv` 可用；
2. 创建 `.venv` 并安装 `requirements.txt`，确认 `.env` 中 `DASHSCOPE_API_KEY` 已就绪；
3. 运行 `.venv/bin/python -m unittest discover -s tests -v`（Windows 用 `.venv\Scripts\python`）确认基线 10/10 通过。

### Step 2：安装并验活 `Agent-Reach` 小红书通道
1. 务必从 GitHub Release 安装（**禁止** `pip install agent-reach`，PyPI 同名包非本项目）：
   ```bash
   uv tool install https://github.com/Panniantong/Agent-Reach/releases/latest/download/agent-reach.zip
   agent-reach setup
   agent-reach add xiaohongshu
   ```
2. 执行 `agent-reach login xiaohongshu`，由用户本人在弹出的专用浏览器窗口中用**小红书小号**扫码登录一次；
3. 跑最小验活命令：
   ```bash
   agent-reach xiaohongshu search "批量导出 工具" --limit 2
   ```
   确认返回 `{"ok": true, ...}` 并检查真实返回字段名是否与 `core/collect/adapters.py` 中 `_build_xiaohongshu_event` / `fetch_xiaohongshu_detail` 完全匹配；若上游字段名有细微差异，先做最小修补并补齐单测。

### Step 3：先跑一轮极小脉冲试探，再跑三层侦察
1. **先用 `--query` 小批量实测全链路**（避免第一次就跑 18 个词撞字段差异或风控）：
   ```bash
   .venv/bin/python -u run.py probe --plan xhs_cn_v1 --query "剪映 草稿 批量导出" --limit 5 --enrich-top 3
   ```
2. 确认正文、评论区、分诊入库全部正常后，再逐层跑 `layer1_paid_demand` → `layer2_competitor_pain` → `layer3_workflow_bottleneck`；
3. 跑聚类与国内双轨盲测：
   ```bash
   .venv/bin/python -u run.py cluster --ecosystem xhs_cn
   .venv/bin/python -u run.py eval --ecosystem xhs_cn --top 8 --comm-plugin cn_cashflow --tech-plugin cn_local_moat
   ```
4. **按需看图（只对 Top 高潜标的）**：遇到正文很短但评论区钱味很浓、关键软件界面/报错/价格表全在截图里的笔记，用 `opencli xiaohongshu download "<url>" --output ./data/media/<id>` 拉图后读取分析。

### Step 4：锁定 1~2 个高潜宿主后立刻停抓，转入 L5 验证
- 发现营销引流号或伪需求，立刻跑 `run.py reflect` 沉淀进 `cn_cashflow.yaml`；
- 发现已赚钱标杆，立刻跑 `run.py benchmark` 拆解降维切入点；
- 跑出 1~2 个**真实多独立用户喊痛 + 吃满底层安全区壁垒**的标的，立刻停止扩展爬虫基建，推进 72 小时最小原型 + 小红书录屏测私信/收款，用 `run.py telemetry --auto-reflect` 拿到第一笔真实市场反馈。

---

## 4. 给下一个会话 Agent 的工作约束

1. **不要推倒重构 `market_radar`**：当前 12 模块架构已很干净，改动只聚焦真实数据接入校准、词表迭代与选品落地，且严格遵守 [ENGINEERING_STANDARDS.md](./ENGINEERING_STANDARDS.md)。
2. **不要无限囤数据**：脉冲式低频采样（默认间隔 ≥ 12s），每次挑出最值得追查的 1–2 个具体宿主软件做第二跳深挖（配合 `Jina Reader` 查官网定价与 API 限制 + 用户本地 10 分钟逆向/底层探查）。
3. **遇登录/风控绝不试图绕过验证码**：一旦出现 `NEED_LOGIN` 或安全验证提示，立即暂停并让用户本人在专用浏览器中处理。
