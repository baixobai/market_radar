# Market Radar v2 — 控制论自进化商业机会发现框架设计文档

## 1. 核心设计哲学（解决什么本质问题）

传统需求挖掘脚本之所以普遍陷入“技术自嗨”或“把官方崩溃 Bug 当商业机会”的误区，根源在于**评估视角耦合**与**缺少负反馈调节回路**。本框架基于控制论（Control Theory）与策略模式（Strategy Pattern）构建，确立四大架构公理：

1. **正交盲测公理（Orthogonal Blind Evaluation）：**
   商业审计轨道与技术壁垒轨道必须在隔离上下文中独立运行。商业审计员看不到任何底层技术术语，只评估“谁在流血、愿不愿意掏钱、是否为官方欠修的 Bug、首批 100 名种子用户怎么低成本触达”；技术架构师不考虑商业吹嘘，只评估“普通全栈能否用公开 API 复制、必须穿透哪一层系统边界、目标接口是否会随版本周更频繁失效”。
2. **短板乘法裁决律（Bottleneck Multiplicative Scoring）：**
   商业闭环是必要条件串联，而非加法补偿。只要 `is_vendor_bug_or_outage == True`、`willingness_to_pay_score < 6` 或 `moat_score < 6`，总分直接归零淘汰；通过门槛后按以下公式排序：
   $$\text{Score} = \left(\frac{\text{WTP}}{10}\right)^{1.5} \times \left(\frac{\text{Moat}}{10}\right) \times \left(\frac{\text{Stability}}{10}\right) \times \left(0.65 + 0.35 \cdot \frac{\text{Reachability}}{10}\right) \times \log_{10}(\text{Views} + 10) \times 100$$
3. **双源信号驱动公理（Pain + Alpha Benchmark）：**
   * `PAIN` 通道（社区抱怨）：证明存在摩擦，需验证付费意愿与分发渠道。
   * `BENCHMARK` 通道（已验证赚钱标杆）：证明商业闭环已 100% 成立，重点拆解现有工具因依赖公开 API 导致的“功能残缺/体验天花板”，寻找用底层逆向或高并发架构切走高客单价客群的机会。
4. **策略插件化与半衰期自进化（Pluggable Personas + Time-Decay Reflection）：**
   商业流派与技术武器均以外部化 YAML 插件存在，支持随时切换或叠加。人工纠偏（`--reflect`）与标杆投喂（`--benchmark`）通过元反思器提炼为通用选品公理，并遵循半衰期衰减公式防止规则膨胀与过拟合：
   $$W_{\text{effective}} = W_{\text{base}} \times (0.5)^{\frac{\Delta t}{45\text{d}}} \times (1 + 0.15 \ln(1 + \text{hit\_count}))$$

---

## 2. 全链路数据流转与状态机设计

```text
[L1 信号接入层] ──(SHA256 去重)──▶ raw_signals (status: NEW | type: PAIN / BENCHMARK)
       │
       ▼
[L2 向量归因层] ◀── SQLite Float32 向量缓存 (零重复 API 费用)
       │             └── 对比 NOISE 负样本黑名单簇中心 (sim >= 0.88 直接拦截)
       ▼
  clusters 表 (生成稳定 cluster_id + 热度斜率 velocity_score)
       ├── 命中噪点引力场 ──▶ status: IGNORED_NOISE (省掉 LLM Token)
       └── 通过预筛 ────────▶ status: PENDING_EVAL
                                   │
                                   ▼
[L3 双轨正交评估内核] ◀── 动态编译 [商业插件 YAML] + [技术插件 YAML] + [局部相似记忆]
       │
       ├── 轨道 A: CommercialVerdict (付费主体 / 官方Bug一票否决 / 分发通道与首批100人打法)
       └── 轨道 B: TechnicalVerdict  (穿透层级 / 非对称壁垒 / 接口反脆弱稳定性)
       │
       ▼
  evaluations 表 (记录插件版本快照与裁决状态: CANDIDATE_MVP / DISCARD_*)
       │
       ├──▶ [L4 元反思进化器] ◀── 人工纠偏 (--reflect) / 赚钱标杆 (--benchmark)
       │         ├── 注入全局公理 ──▶ 更新 plugins/*.yaml (半衰期衰减 + 审计日志)
       │         ├── 注入语义记忆 ──▶ 写入 calibration_memory (局部相似激活)
       │         └── 标记基准集 ────▶ cluster.status = GOLDEN_CASE (供回归防退化验收)
       │
       └──▶ [L5 市场遥测闭环] ──▶ mvp_telemetry 表 (追踪真实投放点击、线索与首笔收款)
                 └── 收到真实付款 ──▶ cluster.status = REVENUE_VERIFIED
```

---

## 3. 目录与分层依赖架构

```text
run.py (薄 CLI 入口)
  └── core/cli/          (parser, inspect, commands)
        ├── core/collect/   (adapters, screener, enricher)
        ├── core/cluster/   (metrics, clusterer)
        ├── core/evaluate/  (plugins, evaluator)
        └── core/evolve/    (reflector)
              └── core/storage/  (database, vectors, signal_store, cluster_store, feedback_store, repository)
                    └── core/common/ (config, schema, http, llm, decision_client)
```

* `config/sources.yaml`：信号源配置及 `active` / `quarantined`（错误暂缓源）/ `disabled` 生命周期管理。
* `data/radar.db`：SQLite WAL 单文件状态库，存储原始信号、1024 维 `float32` 向量 BLOB 缓存、聚类与商业意图分、双轨评估历史、轨道隔离校准记忆库及 L5 市场遥测数据。
* `plugins/commercial/*.yaml`：可插拔商业流派策略库（`b2b_micro_saas`、`indie_cashflow`）。
* `plugins/technical/*.yaml`：可插拔技术护城河武器库（`b2b_ops_sidecar`、`reverse_engineering`、`high_concurrency`）。
* `data/evolution.jsonl`：插件策略每次演化的 Append-Only 审计日志，支持溯源与回滚。
