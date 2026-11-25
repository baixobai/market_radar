from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field


class SignalEvent(BaseModel):
    """L1 标准化原始信号契约"""
    signal_id: str
    source: str
    ecosystem: str
    author_hint: str = ""
    title: str
    content: str
    url: str = ""
    views: int = 0
    replies: int = 0
    likes: int = 0
    created_at: str = ""
    signal_type: Literal["PAIN", "BENCHMARK"] = "PAIN"


class CommercialVerdict(BaseModel):
    """L3 商业、付费意愿、变现速度与冷启动分发通道盲测结果"""
    category_name: str = Field(description="动态归纳的需求类别名称（简短中文）")
    is_valid_pain: bool = Field(description="是否为真实工作流卡点或效率缺口（排除纯闲聊、账号封禁申诉）")
    is_vendor_bug_or_outage: bool = Field(
        description="是否属于原厂自身的崩溃、宕机、计费显示错误等官方必须修复的Bug？（若是，用户期望官方免费修，设为True一票否决）"
    )
    payer_persona: str = Field(
        description="精准付费主体画像：[B2B企业/Agency交付方 | 直接创收商家/交易员 | 个人高客单价效率用户 | 免费开源白嫖党]"
    )
    pain_summary: str = Field(description="一句话概括核心业务卡点与真实经济/时间损失")
    willingness_to_pay_score: int = Field(
        ge=1, le=10,
        description="严苛付费意愿评分(1-10)：若社区期望免费开源插件或等官方修复，最高不得超过4分；能直接帮B2B/商家省工时或保业务才给7-10分"
    )
    # --- 现金流闭环核心维度 ---
    estimated_price_point: str = Field(
        default="未评估",
        description="可行的首单定价锚点与收款模式（如 '$29/月订阅'、'$19一次性买断'、'$99/套交付工具' 或 '$0(白嫖生态)'）"
    )
    payment_evidence: str = Field(
        default="",
        description="帖子中体现出的已有金钱流向证据（例如用户已雇人/外包、正在付费买竞品、或明确造成业务停摆损失；无则如实说明）"
    )
    mvp_effort_days: int = Field(
        default=7,
        ge=1, le=90,
        description="单兵做出可收款最小原型(MVP)并上线测试的预估天数(1-90天)，越快收到首笔钱越优"
    )
    # --- 分发通道与冷启动评估维度 ---
    distribution_channel: str = Field(
        description="首选零成本分发通道类型：[原帖/Issue精准回复截流 | 垂直Subreddit/社群对比评测 | GitHub开源平替引流 | B2B代理商/开发者定向触达 | 渠道模糊难触达]"
    )
    reachability_score: int = Field(
        ge=1, le=10,
        description="冷启动可触达度(1-10)：首批100个种子用户是否公开可见、可直接零广告费精准触达"
    )
    first_100_users_playbook: str = Field(description="具体的冷启动切入动作与首批100名种子用户获取路径")


class TechnicalVerdict(BaseModel):
    """L3 技术护城河轨道评估结果（独立评估非对称壁垒与长期维护反脆弱度）"""
    penetration_layer: str = Field(
        description="技术穿透层级：[公开API壳(无壁垒) | 本地存储解析(SQLite/LevelDB/加密库) | 进程通信/IPC与Hook | 私有协议与状态机 | 高并发与分布式一致性]"
    )
    moat_score: int = Field(
        ge=1, le=10,
        description="当前激活技术插件视角下的非对称壁垒评分(1-10)：普通全栈开发难以低成本复制的程度"
    )
    interface_stability_score: int = Field(
        ge=1, le=10,
        description="接口与切入点稳定性(1-10)：依赖的底层数据结构/协议越成熟稳定得分越高；若目标处于高频剧烈重构期则给低分(1-4)"
    )
    technical_architecture_hook: str = Field(description="具体的底层工程实现方案与最小原型(MVP)架构")
    fragility_warning: str = Field(description="潜在的维护脆弱点、版本漂移风险或风控对抗警告")


class BenchmarkAnalysis(BaseModel):
    """正向收益标杆案例的降维拆解结果"""
    benchmark_title: str
    monetization_model: str = Field(description="他如何收钱、客单价区间与目标客群")
    current_ceiling_or_flaw: str = Field(description="现有标杆方案的功能残缺、API限制或体验天花板")
    asymmetric_alpha_hook: str = Field(description="利用我们的底层技术优势进行降维打击或切走高客单价客群的具体切入点")
    transferable_rule: str = Field(description="可沉淀进商业/技术插件的通用选品经验公理")


class ReflectionOutput(BaseModel):
    """L4 反思器输出：将人工纠偏或真实市场盈亏转化为可插入系统的策略资产"""
    target_track: Literal["commercial", "technical", "both"] = Field(description="该反思主要修正商业轨道、技术轨道还是双轨")
    root_cause_diagnosis: str = Field(description="模型此前产生误判（或产品真实成败）的根本原因")
    abstract_policy_rule: str = Field(description="提炼出的与具体软件无关的通用判断公理（将写入插件YAML全局生效）")
    noise_pattern_keyword: str = Field(default="", description="若属于纯噪点，提取可用于前置拦截的特征短语")
    golden_expectation: Literal["REJECT", "APPROVE"] = Field(description="在黄金基准测试集中对该类样本的预期终判")
