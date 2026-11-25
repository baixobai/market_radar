# Market Radar v2 — 控制论自进化商业机会发现框架

> **从“盲目找痛点”到“双轨盲测 + 反思自进化”的 Micro-SaaS 机会雷达**

---

## 1. 项目缘起与核心背景（Why We Built This）

### 1.1 独立开发者与系统工程师的“选品困境”
在构建高客单价 Micro-SaaS 或独立软件工具时，开发者极易陷入两个极端误区：
1. **“锤子找钉子”的技术自嗨：** 看到某个软件本地存了 SQLite/LevelDB、或者有 IPC 进程通信、私有协议可以逆向，就兴奋地认为是一个大机会——结果做出来才发现，目标用户根本不愿意为第三方工具掏一分钱（例如开源白嫖文化极重的极客工具），或者这只是原厂近期刚发布的实验性 Bug，官方下周修完你的产品直接归零。
2. **“信息茧房”与静态爬虫局限：** 依赖预设关键词（如搜索 `"is there a tool"`）只能抓到已知的浅层需求，无法发现跨多个不同表述背后的群体共振痛点；而单次运行、无状态记忆的脚本，无法区分“昨天刚爆发的服务器临时宕机”和“持续半年的 B2B 业务流程卡点”。

### 1.2 核心破局思路
我们的目标不是做一个“全网无限抓数据的信息垃圾场”，而是构建一个**具备控制论闭环（Closed-Loop Control）的轻量化决策框架**：
* **利用非对称工程优势：** 专门筛选普通 Web 全栈开发者只靠公开 REST API 写不出来、必须通过**底层系统穿透（本地存储取证、IPC/stdio 拦截、私有协议还原）**或**高并发强一致性架构**才能解决的真实商业痛点。
* **像大厂一样做无监督聚类，像单兵一样做长尾收割：** 绕过巨头因为“市场规模不够大”而砍掉的高净值长尾 B2B/Agency 需求，在 72 小时内完成“信号发现 $\rightarrow$ 逆向破局 $\rightarrow$ 原帖投放收款”的资金闭环。

---

## 2. 系统设计哲学（Design Philosophy）

本框架建立在四条核心架构公理之上：

1. **正交盲测公理（Orthogonal Blind Evaluation）：**
   商业审计与技术壁垒评估必须在**完全隔离的上下文**中独立运行。
   * **商业审计轨道**看不到任何底层技术术语，只冷酷审视：谁在流血？他靠这个软件赚钱吗？这是原厂欠修的 Bug 还是长期能力盲区？首批 100 名种子用户怎么零成本触达？
   * **技术壁垒轨道**不考虑商业吹嘘，只评估：普通全栈能否用公开 API 复制？必须穿透哪一层系统边界？目标接口会不会随官方周更剧烈漂移？
2. **短板乘法裁决律（Bottleneck Multiplicative Scoring）：**
   商业闭环是必要条件串联，而非加法补偿。只要 `is_vendor_bug_or_outage == True`、`willingness_to_pay_score < 6` 或 `moat_score < 6`，综合分直接归零淘汰；通过门槛后按木桶短板公式排序：
   $$\text{Score} = \left(\frac{\text{WTP}}{10}\right)^{1.5} \times \left(\frac{\text{Moat}}{10}\right) \times \left(\frac{\text{Stability}}{10}\right) \times \left(0.65 + 0.35 \cdot \frac{\text{Reachability}}{10}\right) \times \log_{10}(\text{Views} + 10) \times 100$$
3. **双源信号驱动公理（Pain + Alpha Benchmark）：**
   * `PAIN` 通道（社区抱怨）：证明存在摩擦，需验证付费意愿与分发渠道。
   * `BENCHMARK` 通道（已验证赚钱标杆）：证明商业闭环已 100% 成立，框架自动拆解现有工具因依赖公开 API 导致的“功能残缺/体验天花板”，寻找用底层系统能力降维切走高客单价客群的机会。
4. **策略插件化与半衰期自进化（Pluggable Personas + Time-Decay Reflection）：**
   商业流派与技术武器均以外部化 YAML 插件存在，支持热切换。人工纠偏（`reflect`）与标杆投喂（`benchmark`）通过元反思器提炼为通用选品公理，并遵循半衰期衰减公式防止规则膨胀与过拟合：
   $$W_{\text{effective}} = W_{\text{base}} \times (0.5)^{\frac{\Delta t}{45\text{d}}} \times (1 + 0.15 \ln(1 + \text{hit\_count}))$$

---

## 3. 全链路架构与数据流转（Architecture & Data Flow）

```text
[L1 信号接入层 (Adapters)] ──(SHA256 去重)──▶ raw_signals (type: PAIN / BENCHMARK)
       │
       ▼
[L2 向量归因层 (Cluster Engine)] ◀── SQLite Float32 向量缓存 (零重复 API 费用)
       │                            └── 对比 NOISE 负样本黑名单簇中心 (sim >= 0.88 直接拦截)
       ▼
  clusters 表 (生成稳定 cluster_id + 热度增长斜率 velocity_score)
       ├── 命中噪点引力场 ──▶ status: IGNORED_NOISE (省掉 LLM Token)
       └── 通过预筛 ────────▶ status: PENDING_EVAL
                                   │
                                   ▼
[L3 双轨正交评估内核] ◀── 动态编译 [商业插件 YAML] + [技术插件 YAML] + [局部相似记忆]
       │
       ├── 轨道 A: CommercialVerdict (付费主体 / 官方Bug一票否决 / 分发通道与首批100人打法)
       └── 轨道 B: TechnicalVerdict  (穿透层级 / 非对称壁垒 / 接口反脆弱稳定性)
       │
       ▼ 短板乘法裁决律
  evaluations 表 (记录插件版本快照与裁决状态: CANDIDATE_MVP / DISCARD_*)
       │
       ├──▶ [L4 元反思进化器] ◀── 人工纠偏 (reflect) & 赚钱标杆 (benchmark)
       │         ├── 注入全局公理 ──▶ 更新 plugins/*.yaml (半衰期衰减 + 审计日志)
       │         ├── 注入语义记忆 ──▶ 写入 calibration_memory (局部相似激活)
       │         └── 标记基准集 ────▶ cluster.status = GOLDEN_CASE (供回归防退化验收)
       │
       └──▶ [L5 市场遥测闭环] ──▶ mvp_telemetry 表 (追踪真实投放点击、线索与首笔收款)
                 └── 收到真实付款 ──▶ cluster.status = REVENUE_VERIFIED
```

---

## 4. 目录结构与模块职责

详见工程规范 [ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md)，全项目按单向依赖收敛为 4 个业务阶段 + 3 个基础支撑包，所有核心模块严格控制在 300 行以内：

```text
market_radar/
├── run.py                          # 薄 CLI 启动入口 (46 行)
├── requirements.txt                # Python 依赖清单
├── .env.example                    # 环境变量配置模板
├── config/
│   └── sources.yaml                # 信号源生命周期配置 (active / quarantined / disabled)
├── core/
│   ├── cli/                        # CLI 参数解析 (parser.py)、看板输出 (inspect.py)、管线调度 (commands.py)
│   ├── common/                     # 基础设施：config.py / schema.py / http.py / llm.py / decision_client.py
│   ├── storage/                    # 数据层：database.py / vectors.py / signal_store.py / cluster_store.py / feedback_store.py / repository.py
│   ├── collect/                    # 阶段 1：adapters.py / screener.py (高置信>=0.75) / enricher.py (精准补抓)
│   ├── cluster/                    # 阶段 2：metrics.py (零正则纯数学) / clusterer.py (纯净聚类 + 旧簇归档)
│   ├── evaluate/                   # 阶段 3：plugins.py (半衰期插件存储) / evaluator.py (双轨正交并发评估)
│   └── evolve/                     # 阶段 4：reflector.py (人工纠偏、外部标杆与 L5 现金流反哺)
├── plugins/
│   ├── commercial/                 # b2b_micro_saas.yaml, indie_cashflow.yaml
│   └── technical/                  # b2b_ops_sidecar.yaml, reverse_engineering.yaml, high_concurrency.yaml
├── tests/                          # 离线确定性单测 (test_collect.py / test_closed_loop.py)
├── docs/                           # ARCHITECTURE.md & ENGINEERING_STANDARDS.md
├── data/                           # 运行期数据目录（已加入 .gitignore：radar.db、evolution.jsonl）
└── archive/                        # 历史原型归档（已加入 .gitignore：v1_prototype/）
```

---

## 5. 快速上手指南（Quick Start）

### 5.1 环境准备
本项目采用纯云端推理 + 本地轻量计算架构（无需本地 GPU，不依赖重型 PyTorch）：
* Python 3.10+
* 核心依赖：`requests`, `numpy`, `scikit-learn`, `openai`, `pydantic`, `python-dotenv`, `pyyaml`

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
.venv/bin/pip install requests numpy scikit-learn openai pydantic python-dotenv pyyaml

# 2. 配置环境变量（支持阿里云百炼 DashScope 或任意 OpenAI 兼容端点）
cp .env.example .env
# 编辑 .env 填入你的 DASHSCOPE_API_KEY
```

### 5.2 全链路标准操作流（CLI）

```bash
# Step 1 [L1]: 采集指定生态原始信号并去重写入 SQLite
.venv/bin/python -u run.py ingest --ecosystem n8n

# Step 2 [L2]: 基于缓存的 1024 维语义向量执行无监督层次聚类与噪点过滤
.venv/bin/python -u run.py cluster --ecosystem n8n

# Step 3 [L3]: 运行双轨正交盲测评估（可自由组合商业插件与技术插件）
.venv/bin/python -u run.py eval --ecosystem n8n --top 5 \
  --comm-plugin b2b_micro_saas \
  --tech-plugin reverse_engineering

# Step 4 [L4 - 纠偏进化]: 发现误判时，用一句话教系统进化（自动更新 YAML 插件与向量记忆）
.venv/bin/python -u run.py reflect \
  --cluster-id clu_cursor_xxxx \
  --verdict REJECT \
  --reason "这是原厂近期实验性功能的崩溃Bug，用户只等官方免费修复，不会向第三方付费" \
  --noise

# Step 5 [L4 - 标杆吸收]: 看到别人已赚到钱的案例，投喂拆解降维切入点
.venv/bin/python -u run.py benchmark \
  --ecosystem n8n \
  --title "n8n 客户 OAuth 一键授权代管工具" \
  --desc "独立开发者通过简化 Agency 给客户配置 Google OAuth 流程月入 $3k，但目前只支持手动贴 JSON"

# Step 6 [L5 - 市场遥测与现金流闭环反哺]:
# 6a. 测试期记录过程数据（状态保持 MVP_TESTING，不会误标为已收款）
.venv/bin/python -u run.py telemetry \
  --cluster-id clu_n8n_xxxx \
  --mvp-name "n8n-oauth-bridge" \
  --clicks 40 --leads 5

# 6b. 收到真实付款，自动触发 L5 -> L4 高权重正向反哺（写入自有收款标杆锚点）
.venv/bin/python -u run.py telemetry \
  --cluster-id clu_n8n_xxxx \
  --mvp-name "n8n-oauth-bridge" \
  --clicks 120 --leads 14 --paid 3 --revenue 147.0 \
  --notes "Agency 客户直接买单，最痛的是多客户 OAuth 过期静默中断" \
  --auto-reflect

# 6c. 若投放后零付费确认失败，标记 --failed 并触发 L5 -> L4 高权重负反馈防再踩坑
.venv/bin/python -u run.py telemetry \
  --cluster-id clu_obsidian_xxxx \
  --mvp-name "vault-helper" \
  --clicks 95 --leads 2 --paid 0 --revenue 0 \
  --notes "大家只想要免费开源插件，不愿掏 $15" \
  --failed --auto-reflect

# 查看全局信号、候选机会与真实收款看板 / 查看插件半衰期有效权重
.venv/bin/python -u run.py status
.venv/bin/python -u run.py plugins

# 黄金基准回归验收（检验最新反思规则是否提升判断且无退化）
.venv/bin/python -u run.py eval --ecosystem n8n --golden-only
```

---

## 6. 当前系统的已知局限与演进边界（Known Limitations）

为了保持框架的客观与工程克制，开发者在使用或二次开发时必须清醒认识以下边界：

1. **不能替代真实的“收款验证”：**
   本框架是一个高精度的**机会雷达与排雷器**，它能帮你过滤掉 90% 的“伪痛点”和“白嫖社区”，但它产出的最高分依然只是**假设（Hypothesis）**。严禁在没有完成 L5 市场遥测（发帖回复真实用户、拿到预付款或强烈求购信号）前，陷入长达数周的重型开发。
2. **依赖大模型的推理深度与领域先验：**
   双轨评估质量高度依赖底层决策模型（当前推荐 `qwen3.8-max` 级别旗舰推理模型）对目标软件架构的了解程度。如果扫描极其冷门的私有闭源工业软件，模型可能无法准确判断其本地存储或 IPC 机制，此时需要开发者先做 10 分钟手动探查后，通过 `reflect` 注入领域知识。
3. **单一采集源的视野盲区：**
   默认内置的 Discourse 和 GitHub 适配器主要反映公开社区的显性讨论。许多高客单价 B2B 痛点隐藏在封闭的 Slack/Discord 社群、外包接单平台（如 Upwork 需求帖）或搜索引擎长尾报错词中，需要按需扩展 `core/adapters.py`。
4. **合规与平台风控边界（ToS Boundary）：**
   当技术插件建议通过“逆向私有协议”或“Hook 客户端进程”切入时，开发者必须自行评估目标平台的 ToS 封号风险与合规边界——**坚持“本地只读取证、用户自有数据自动化桥接”的安全区，严禁触碰未授权云端撞库、绕过付费鉴权或恶意破坏。**
5. **谨防“无限囤积数据”的基建陷阱：**
   建议严格执行**脉冲式采样（Pulse Sampling）**：每次针对 2~3 个生态抓几百条高互动样本即可，一旦跑出 1~2 个双高候选簇，立刻停止采集，把 80% 的精力投入到 MVP 原型交付与收款测试中。
