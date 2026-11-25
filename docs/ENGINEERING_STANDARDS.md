# Market Radar 软件工程规范（Engineering Standards）

> 本文档定义 Market Radar 项目的架构分层、命名规范、模块化边界、容错与测试标准。所有新增与重构代码必须严格遵守本规范，确保代码库长期保持**清晰、薄、低耦合、易扩展**，服务于唯一业务目标——**持续提升微生意选品的正向现金流命中率**。

---

## 1. 架构分层与单向依赖铁律

系统收敛为 **4 个业务阶段 + 3 个基础支撑包**，严禁跨层逆向依赖与循环引用：

```text
run.py (薄入口)
  └── core/cli/          # CLI 参数解析与命令分发（不承载核心业务算法）
        ├── core/collect/   # 阶段 1：信号采集、高置信决策分诊、精准正文补抓
        ├── core/cluster/   # 阶段 2：纯净痛点聚类、纯数学排序、旧簇归档
        ├── core/evaluate/  # 阶段 3：可插拔策略编译、双轨正交深度终判、黄金回归
        └── core/evolve/    # 阶段 4：人工反思、标杆拆解、L5 真实现金流反哺
              │
              ▼ （以上业务层仅可向下依赖）
        core/storage/       # SQLite WAL 连接/迁移、向量检索、领域仓储（无业务推理逻辑）
              │
              ▼
        core/common/        # 配置、契约/枚举、HTTP 客户端、LLM/SystemOne 协议客户端（零业务依赖）
```

### 依赖禁令
1. `core/common/` **不得** import 任何其他 `core.*` 模块。
2. `core/storage/` **只可**依赖 `core/common/`。
3. `core/collect/` 中的抓取适配器（`adapters.py`）**不得**依赖 `core/storage/`（通过参数注入 `skip_enrich_ids` 与 `http_client` 实现解耦）。
4. `core/cli/` 之外的任何模块**不得**直接解析 CLI 参数；`core/cli/` **不得**编写原始 SQL（全部经由 `RadarRepository` 调用）。

---

## 2. 目录与文件命名规范

- **包名**：统一使用**单个简洁小写英文词**（`cli`、`common`、`storage`、`collect`、`cluster`、`evaluate`、`evolve`）。
- **文件名**：统一 `snake_case`，控制在 **1~2 个精准名词**以内，**禁用**含义模糊或长短不一的混杂后缀（禁止混用 `*_utils`、`*_engine`、`*_manager`、`*_helper`）。
- **单文件行数上限**：硬上限 **300 行**（建议 ≤ 250 行），超过即按职责拆分。

### 标准目录映射

```text
market_radar/
├── run.py                          # 薄 CLI 启动入口 (<= 30 行)
├── requirements.txt                # 依赖清单
├── config/
│   └── sources.yaml                # 信号源生命周期配置 (active / quarantined / disabled)
├── core/
│   ├── cli/
│   │   ├── parser.py               # CLI 参数定义
│   │   ├── inspect.py              # 只读看板与报告输出处理器
│   │   └── commands.py             # 核心管线子命令处理器
│   ├── common/
│   │   ├── config.py               # 路径、环境变量、数据源配置加载
│   │   ├── schema.py               # Pydantic 契约与全局状态常量/枚举
│   │   ├── http.py                 # 共享 HttpClient（限速/重试/连接池）与 HTML 清洗
│   │   ├── llm.py                  # 生成式 LLM 结构化 JSON 重试调用封装
│   │   └── decision_client.py      # 阿里云 System One (decision-model-preview) 协议客户端
│   ├── storage/
│   │   ├── database.py             # SQLite WAL 连接管理、建表与幂等迁移
│   │   ├── vectors.py              # Float32 BLOB 向量存取与内存余弦点积检索
│   │   ├── signal_store.py         # 信号表持久化仓储
│   │   ├── cluster_store.py        # 需求簇状态机与旧簇归档仓储
│   │   ├── feedback_store.py       # 评估、记忆、遥测与看板仓储
│   │   └── repository.py           # 统一 RadarRepository 门面（Facade）
│   ├── collect/
│   │   ├── enricher.py             # ThreadReply 统一格式编排与精选 Top-N 深度补抓
│   │   ├── adapters.py             # 可插拔信号源适配器注册表 (discourse/github_issues/benchmark)
│   │   └── screener.py             # Decision Model 高置信分诊 (confidence >= 0.75 防误杀)
│   ├── cluster/
│   │   ├── metrics.py              # 纯数学统计（独立作者数、时间动量、回复密度、优先级分）
│   │   └── clusterer.py            # 向量缓存、Ward 聚类、质心 ID 继承、旧簇归档、噪点屏蔽
│   ├── evaluate/
│   │   ├── plugins.py              # YAML 插件加载、半衰期衰减、相似规则强化与审计日志
│   │   └── evaluator.py            # 双轨正交并发评估、短板乘法公式、黄金回归校验
│   └── evolve/
│       └── reflector.py            # 人工纠偏、外部标杆拆解、L5 现金流硬事实反哺
├── plugins/                        # 商业与技术策略 YAML 插件
├── tests/                          # 离线确定性单元测试与全链路闭环测试
└── docs/
    ├── ARCHITECTURE.md             # 架构设计说明
    └── ENGINEERING_STANDARDS.md    # 本文档
```

---

## 3. 类、函数与变量命名规范

### 3.1 类命名（`PascalCase`）
- 契约模型：名词短语（`SignalEvent`、`CommercialVerdict`、`TechnicalVerdict`）
- 服务/组件：精准职责名词，避免过度泛化（`HttpClient`、`SystemOneClient`、`VectorStore`、`RadarRepository`、`SignalScreener`、`SemanticClusterer`、`PluginStore`、`OrthogonalEvaluator`、`ReflectionService`）

### 3.2 函数与方法命名（`snake_case`，严格“动词 + 宾语”）
| 动词前缀 | 适用语义 | 示例 |
| :--- | :--- | :--- |
| `fetch_*` | 外部网络/API 拉取 | `fetch_discourse`、`fetch_github_issues` |
| `load_*` / `save_*` | 磁盘文件或数据库读写 | `load_plugin`、`save_cluster`、`save_evaluation` |
| `get_*` / `list_*` / `find_*` | 只读查询（单条 / 批量 / 条件匹配） | `get_cluster`、`list_clusters_for_eval`、`find_matching_cluster_id` |
| `compute_*` | **无副作用纯数学计算** | `compute_velocity`、`compute_priority`、`compute_effective_weight` |
| `build_*` | 纯对象/Prompt/参数构建 | `build_system_prompt`、`build_parser` |
| `screen_*` / `cluster_*` / `evaluate_*` / `reflect_*` | 核心业务阶段执行 | `screen_ecosystem`、`cluster_ecosystem`、`evaluate_cluster` |
| `handle_*` | CLI 子命令入口处理器 | `handle_ingest`、`handle_eval`、`handle_telemetry` |

### 3.3 变量命名统一词表（严禁随意缩写与单字母业务变量）
- **禁止**在业务逻辑中使用无意义缩写或单字母变量：`cid`、`sid`、`tid`、`bid`、`crow`、`erow`、`ev`、`c`、`t`、`p`、`r`、`w`、`b`、`kw`、`fn`、`cnt`、`p_ing`、`p_ev`。
- **统一使用完整且一致的领域词汇**：
  - 标识类：`signal_id`、`cluster_id`、`topic_id`、`memory_id`、`telemetry_id`
  - 实体类：`signal`、`cluster`、`evaluation`、`plugin`、`rule`、`benchmark`、`memory`、`telemetry`、`reply`
  - 数值类：`weight`、`score`、`confidence`、`similarity`、`count`、`views`、`replies`、`likes`
  - 数据库/集合类：`row`、`rows`、`signals`、`clusters`、`vector`、`centroid`、`matrix`
- 仅在极短的列表推导式或数学公式局部允许 `idx`、`item`、`value`。

### 3.4 常量与魔法值禁止
- 所有业务状态字符串必须在 `core/common/schema.py` 集中定义为枚举/常量（`SignalType`、`ClusterStatus`、`VerdictStatus`、`TelemetryOutcome`、`SourceStatus`、`PluginTrack`），严禁在 SQL 或条件分支中手写裸字符串。
- 所有关键阈值（如 `MIN_ROUTING_CONFIDENCE = 0.75`、`NOISE_SIMILARITY_CUTOFF = 0.88`、`CLUSTER_MATCH_CUTOFF = 0.85`、`MARKET_FEEDBACK_WEIGHT = 1.5`）统一提取为具名常量。

---

## 4. 实现与模块化规范

1. **函数粒度**：单个函数控制在 **≤ 45 行**，只做一件事；若同时包含数据组装、远程调用和落库，必须拆分为清晰子方法。
2. **零硬编码原则**：
   - 严禁硬编码本地绝对路径（统一通过 `core/common/config.py` 基于 `PROJECT_ROOT` 推导）。
   - 严禁在评分模块硬编码特定语言或特定行业的关键词正则词表（语义判断交给 Decision Model 或 LLM，数学模块只保留跨语言通用统计量）。
   - 严禁硬编码 API Key 或将 `.env` 提交入库。
3. **导入与类型规范**：
   - 所有模块顶部统一 `from __future__ import annotations`。
   - 导入严格分三段空行隔开：`标准库` → `第三方库` → `本地 core.*`，严禁未使用的 import。
   - 所有公共函数与方法必须写全参数类型与返回值类型注解。
4. **保守门控与容错规范**：
   - 任何前置自动化分流（Decision Model 筛查）必须遵守**高置信度门控（`confidence >= 0.75`）**：低于阈值一律保守保留在 `PAIN` 池，宁可多评一条，绝不静默漏杀高价值机会。
   - 外部 HTTP 与模型调用必须经过统一的超时、重试退避与结构化校验封装，批处理中单条异常不得中断整批任务。
   - SQLite 写入必须在主线程执行（并发请求仅并发网络 I/O，结果回主线程统一落库）。
5. **可测试性规范**：
   - 所有外部依赖（`HttpClient`、`DecisionBackend`、`OpenAI`、`RadarRepository`）必须支持构造函数或参数注入。
   - 每个业务阶段都必须有离线确定性单元测试（不依赖外网与真实 API 额度），每次重构后必须 `unittest` 全量通过方可提交。
