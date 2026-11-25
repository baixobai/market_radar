from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class SignalType(str, Enum):
    RAW = "RAW"
    PAIN = "PAIN"
    COMPETITOR_BENCHMARK = "COMPETITOR_BENCHMARK"
    BUDGET_DEMAND = "BUDGET_DEMAND"
    VENDOR_SIGNAL = "VENDOR_SIGNAL"
    NOISE = "NOISE"
    BENCHMARK = "BENCHMARK"


class ClusterStatus(str, Enum):
    PENDING_EVAL = "PENDING_EVAL"
    EVALUATED = "EVALUATED"
    IGNORED_NOISE = "IGNORED_NOISE"
    GOLDEN_CASE = "GOLDEN_CASE"
    MVP_TESTING = "MVP_TESTING"
    REVENUE_VERIFIED = "REVENUE_VERIFIED"
    MARKET_FAILED = "MARKET_FAILED"
    ARCHIVED = "ARCHIVED"


PROTECTED_CLUSTER_STATUSES = frozenset({
    ClusterStatus.GOLDEN_CASE.value,
    ClusterStatus.MVP_TESTING.value,
    ClusterStatus.REVENUE_VERIFIED.value,
    ClusterStatus.MARKET_FAILED.value,
})


class VerdictStatus(str, Enum):
    CANDIDATE_MVP = "CANDIDATE_MVP"
    DISCARD_VENDOR_BUG = "DISCARD_VENDOR_BUG"
    DISCARD_INVALID_PAIN = "DISCARD_INVALID_PAIN"
    DISCARD_LOW_WTP = "DISCARD_LOW_WTP"
    DISCARD_LOW_MOAT = "DISCARD_LOW_MOAT"


class TelemetryOutcome(str, Enum):
    TESTING = "TESTING"
    REVENUE_VERIFIED = "REVENUE_VERIFIED"
    MARKET_FAILED = "MARKET_FAILED"


class SourceStatus(str, Enum):
    ACTIVE = "active"
    QUARANTINED = "quarantined"
    DISABLED = "disabled"


class PluginTrack(str, Enum):
    COMMERCIAL = "commercial"
    TECHNICAL = "technical"
    BOTH = "both"


class MemoryType(str, Enum):
    REVENUE_WIN = "REVENUE_WIN"
    MARKET_FAILURE = "MARKET_FAILURE"
    REFLECTION_NEG = "REFLECTION_NEG"
    REFLECTION_POS = "REFLECTION_POS"
    BENCHMARK_ALPHA = "BENCHMARK_ALPHA"


class EmbeddingType(str, Enum):
    SIGNAL = "SIGNAL"
    CLUSTER = "CLUSTER"
    NOISE = "NOISE"


SignalTypeLiteral = Literal[
    "RAW",
    "PAIN",
    "COMPETITOR_BENCHMARK",
    "BUDGET_DEMAND",
    "VENDOR_SIGNAL",
    "NOISE",
    "BENCHMARK",
]


class SignalEvent(BaseModel):
    """标准化原始信号契约（采集默认中立 RAW，经决策分诊后定性）。"""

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
    signal_type: SignalTypeLiteral = SignalType.RAW.value


class CommercialVerdict(BaseModel):
    """商业现金流、首单定价与冷启动分发通道盲测结果。"""

    category_name: str = Field(description="动态归纳的需求类别名称（简短中文）")
    is_valid_pain: bool = Field(description="是否为真实工作流卡点或效率缺口（排除纯闲聊、假设辩论与封禁申诉）")
    is_vendor_bug_or_outage: bool = Field(
        description="是否属于原厂自身的崩溃、宕机、计费显示错误等官方必须免费修复的 Bug"
    )
    payer_persona: str = Field(
        description="精准付费主体画像：[B2B企业/Agency交付方 | 直接创收商家/交易员 | 个人高客单价效率用户 | 免费开源白嫖党]"
    )
    pain_summary: str = Field(description="一句话概括核心业务卡点与真实经济/时间损失")
    willingness_to_pay_score: int = Field(ge=1, le=10, description="严苛付费意愿评分(1-10)")
    estimated_price_point: str = Field(default="未评估", description="可行的首单定价锚点与收款模式")
    payment_evidence: str = Field(default="", description="样本中体现出的已有金钱流向或付费证据")
    mvp_effort_days: int = Field(default=7, ge=1, le=90, description="单兵做出可收款最小原型的预估天数(1-90)")
    distribution_channel: str = Field(description="首选零成本冷启动分发通道")
    reachability_score: int = Field(ge=1, le=10, description="首批 100 名种子用户可触达度(1-10)")
    first_100_users_playbook: str = Field(description="具体冷启动切入动作与首批 100 名种子用户获取路径")


class TechnicalVerdict(BaseModel):
    """技术护城河与架构反脆弱性盲测结果。"""

    penetration_layer: str = Field(description="技术穿透或外部架构层级")
    moat_score: int = Field(ge=1, le=10, description="当前技术插件视角下的非对称壁垒评分(1-10)")
    interface_stability_score: int = Field(ge=1, le=10, description="切入点与接口反脆弱稳定性评分(1-10)")
    technical_architecture_hook: str = Field(description="具体工程实现方案与最小原型(MVP)架构")
    fragility_warning: str = Field(description="潜在维护脆弱点、版本漂移或风控对抗警告")


class BenchmarkAnalysis(BaseModel):
    """正向赚钱标杆案例的降维拆解结果。"""

    benchmark_title: str
    monetization_model: str = Field(description="收款模式、客单价区间与目标客群")
    current_ceiling_or_flaw: str = Field(description="现有标杆方案的功能残缺、API 限制或体验天花板")
    asymmetric_alpha_hook: str = Field(description="利用工程优势进行降维切入的具体切入点")
    transferable_rule: str = Field(description="可沉淀进商业/技术插件的通用选品公理")


class ReflectionOutput(BaseModel):
    """元反思输出：将人工纠偏或真实市场盈亏转化为可复用的策略公理。"""

    target_track: Literal["commercial", "technical", "both"] = Field(description="修正商业、技术或双轨")
    root_cause_diagnosis: str = Field(description="误判或市场成败的根本原因")
    abstract_policy_rule: str = Field(description="跨软件通用的选品/避坑公理（写入插件 YAML）")
    noise_pattern_keyword: str = Field(default="", description="若属纯噪点，提取特征短语")
    golden_expectation: Literal["REJECT", "APPROVE"] = Field(description="黄金回归集中的预期终判")
