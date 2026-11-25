import json
import hashlib
from typing import Dict, Any
from openai import OpenAI
from core.adapters import create_manual_benchmark
from core.config import call_structured_llm
from core.schema import ReflectionOutput, BenchmarkAnalysis
from core.storage import RadarStorage
from core.plugin_manager import PluginManager
from core.cluster_engine import SemanticClusterEngine


class ReflectionEngine:
    """L4 自进化反思与标杆吸收器：承接人工纠偏、外部标杆与 L5 真实市场现金流盈亏反哺"""

    def __init__(
        self,
        storage: RadarStorage,
        plugin_mgr: PluginManager,
        cluster_engine: SemanticClusterEngine,
        client: OpenAI,
        decision_model: str = "qwen3.8-max-0902",
    ):
        self.storage = storage
        self.plugin_mgr = plugin_mgr
        self.cluster_engine = cluster_engine
        self.client = client
        self.decision_model = decision_model

    def reflect_on_cluster(
        self,
        cluster_id: str,
        human_verdict: str,
        human_reason: str,
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
        mark_as_noise: bool = False,
    ) -> Dict[str, Any]:
        """对比系统原判与人工终判的偏差，生成全局公理 + 轨道隔离的局部语义记忆 + 可选噪点屏蔽"""
        cluster = self.storage.get_cluster(cluster_id)
        if not cluster:
            raise ValueError(f"未找到 cluster_id={cluster_id}")

        prev_eval = self.storage.get_latest_evaluation(cluster_id) or {}

        sys_prompt = (
            "你是 AI 决策系统的元学习反思架构师（Meta-Reflection Architect）。"
            "你的任务是对比【系统此前评估】与【人类专家终判】的认知偏差，提炼出一条跨软件通用的选品公理，用于升级系统策略。"
            "必须严格输出合法 JSON，字段: target_track ('commercial'|'technical'|'both'), "
            "root_cause_diagnosis (str), abstract_policy_rule (str), noise_pattern_keyword (str), "
            "golden_expectation ('REJECT'|'APPROVE')。"
        )
        user_prompt = (
            f"目标生态: {cluster['ecosystem']}\n"
            f"需求簇代表标题: {cluster['representative_title']}\n"
            f"样本内容: {cluster['sample_json'][:1200]}\n"
            f"系统此前打分与判断: {json.dumps(prev_eval, ensure_ascii=False)[:1200]}\n"
            f"人类专家终判: {human_verdict}\n"
            f"人类专家纠偏理由: {human_reason}"
        )

        ref_out = call_structured_llm(
            client=self.client,
            model=self.decision_model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            schema_cls=ReflectionOutput,
            temperature=0.1,
        )

        # 1. 注入全局插件 YAML 规则
        if ref_out.target_track in ("commercial", "both"):
            self.plugin_mgr.append_reflection_rule(
                "commercial", commercial_plugin, ref_out.abstract_policy_rule, cluster_id
            )
        if ref_out.target_track in ("technical", "both"):
            self.plugin_mgr.append_reflection_rule(
                "technical", technical_plugin, ref_out.abstract_policy_rule, cluster_id
            )

        # 2. 注入轨道隔离的局部语义免疫向量库
        cvec = self.storage.get_embedding(cluster_id)
        mem_id = f"ref_{hashlib.sha256(f'{cluster_id}:{human_reason}'.encode()).hexdigest()[:12]}"
        mem_type = "REFLECTION_NEG" if human_verdict.upper() == "REJECT" else "REFLECTION_POS"
        self.storage.add_calibration_memory(
            mem_id=mem_id,
            mem_type=mem_type,
            ecosystem=cluster["ecosystem"],
            summary=f"[{cluster['ecosystem']}] {cluster['representative_title']}",
            lesson=f"专家终判={human_verdict}。根因: {ref_out.root_cause_diagnosis} | 公理: {ref_out.abstract_policy_rule}",
            vec=cvec,
            weight=1.0,
            track=ref_out.target_track,
        )

        # 3. 噪点屏障 or 黄金回归基准集（持久化 expected_verdict 以支持自动回归验收）
        if mark_as_noise and cvec is not None:
            self.storage.save_embedding(f"noise_{cluster_id}", "NOISE", cvec)
            self.storage.update_cluster_status(cluster_id, "IGNORED_NOISE", expected_verdict="REJECT")
        else:
            expected = human_verdict.upper() if human_verdict.upper() in ("APPROVE", "REJECT") else ref_out.golden_expectation
            self.storage.update_cluster_status(cluster_id, "GOLDEN_CASE", expected_verdict=expected)

        return ref_out.model_dump()

    def reflect_from_telemetry(
        self,
        telemetry: Dict[str, Any],
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
    ) -> Dict[str, Any]:
        """L5 -> L4 现金流硬事实反哺：真实收款(REVENUE_VERIFIED)或真实投放失败(MARKET_FAILED)自动进化系统"""
        outcome = telemetry["outcome"]
        if outcome not in ("REVENUE_VERIFIED", "MARKET_FAILED"):
            return {"skipped": True, "reason": "当前仍处于 TESTING 阶段，待产出收款或确认失败后再反哺"}

        cluster_id = telemetry["cluster_id"]
        cluster = self.storage.get_cluster(cluster_id)
        if not cluster:
            raise ValueError(f"未找到 cluster_id={cluster_id}")
        prev_eval = self.storage.get_latest_evaluation(cluster_id) or {}

        is_win = outcome == "REVENUE_VERIFIED"
        verdict_label = "APPROVE" if is_win else "REJECT"

        sys_prompt = (
            "你是商业现金流验证系统的复盘架构师。现在收到了来自真实市场的硬事实结果（真金白银收款或真实投放零转化失败）。"
            "相比主观预测，真实市场结果具有最高权威。请提炼一条跨软件通用的选品/避坑公理，帮助系统提高未来做微生意的现金流命中率。"
            "必须严格输出合法 JSON，字段: target_track ('commercial'|'technical'|'both'), "
            "root_cause_diagnosis (str), abstract_policy_rule (str), noise_pattern_keyword (str), "
            "golden_expectation ('REJECT'|'APPROVE')。"
        )
        user_prompt = (
            f"目标生态: {cluster['ecosystem']}\n"
            f"需求簇代表标题: {cluster['representative_title']}\n"
            f"MVP 名称: {telemetry['mvp_name']}\n"
            f"真实市场结果: {outcome} | 点击={telemetry['clicks']} | 线索={telemetry['leads']} | "
            f"付费数={telemetry['paid_conversions']} | 实收=${telemetry['revenue_usd']}\n"
            f"一线复盘备注: {telemetry.get('notes', '')}\n"
            f"系统原评估快照: {json.dumps(prev_eval, ensure_ascii=False)[:1000]}"
        )

        ref_out = call_structured_llm(
            client=self.client,
            model=self.decision_model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            schema_cls=ReflectionOutput,
            temperature=0.1,
        )

        # 真实市场结果权重 1.5（显著高于纯主观人工纠偏的 1.0）
        market_weight = 1.5
        if is_win:
            # 真实收款：双轨注入自有收款标杆锚点 + 通用选品公理
            self.plugin_mgr.append_benchmark_anchor(
                "commercial",
                commercial_plugin,
                f"[实收${telemetry['revenue_usd']}] {telemetry['mvp_name']}",
                ref_out.abstract_policy_rule,
                base_weight=market_weight,
                origin="self_revenue",
            )
            if ref_out.target_track in ("technical", "both"):
                self.plugin_mgr.append_benchmark_anchor(
                    "technical",
                    technical_plugin,
                    f"[实收${telemetry['revenue_usd']}] {telemetry['mvp_name']}",
                    ref_out.abstract_policy_rule,
                    base_weight=market_weight,
                    origin="self_revenue",
                )
        else:
            # 真实市场失败（流量有但零付费）：高权重负反馈写入对应插件，防止再次踩同类伪痛点
            if ref_out.target_track in ("commercial", "both"):
                self.plugin_mgr.append_reflection_rule(
                    "commercial",
                    commercial_plugin,
                    ref_out.abstract_policy_rule,
                    cluster_id,
                    base_weight=market_weight,
                    origin="market_telemetry",
                )
            if ref_out.target_track in ("technical", "both"):
                self.plugin_mgr.append_reflection_rule(
                    "technical",
                    technical_plugin,
                    ref_out.abstract_policy_rule,
                    cluster_id,
                    base_weight=market_weight,
                    origin="market_telemetry",
                )

        cvec = self.storage.get_embedding(cluster_id)
        mem_type = "REVENUE_WIN" if is_win else "MARKET_FAILURE"
        mem_id = f"mkt_{telemetry['telemetry_id']}_{cluster_id}"
        self.storage.add_calibration_memory(
            mem_id=mem_id,
            mem_type=mem_type,
            ecosystem=cluster["ecosystem"],
            summary=(
                f"[真实市场:{outcome}] {telemetry['mvp_name']} "
                f"(点击:{telemetry['clicks']}, 付费:{telemetry['paid_conversions']}, 实收:${telemetry['revenue_usd']})"
            ),
            lesson=f"市场真值={verdict_label}。复盘根因: {ref_out.root_cause_diagnosis} | 公理: {ref_out.abstract_policy_rule}",
            vec=cvec,
            weight=market_weight,
            track=ref_out.target_track,
        )
        self.storage.mark_telemetry_reflected(telemetry["telemetry_id"])
        return {
            "outcome": outcome,
            "market_weight": market_weight,
            "reflection": ref_out.model_dump(),
        }

    def ingest_benchmark(
        self,
        ecosystem: str,
        title: str,
        description: str,
        url: str = "",
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
    ) -> Dict[str, Any]:
        """吸收正向赚钱标杆案例：同步落库 L1 BENCHMARK 信号、拆解降维切入点并双轨注入插件锚点"""
        # 1. 同步写入 L1 raw_signals (type='BENCHMARK')，打通双源信号记录
        for ev in create_manual_benchmark(ecosystem=ecosystem, title=title, content=description, url=url):
            self.storage.upsert_signal(ev.model_dump())

        sys_prompt = (
            "你是专精于逆向降维竞争的商业拆解专家。用户提供了一个已被市场验证赚到钱的产品/工具标杆案例。"
            "请拆解其商业模式、现有方案依赖公开API或表层技术导致的体验天花板，以及我们用底层系统/逆向技术进行降维切入的机会。"
            "必须严格输出合法 JSON，字段: benchmark_title (str), monetization_model (str), "
            "current_ceiling_or_flaw (str), asymmetric_alpha_hook (str), transferable_rule (str)。"
        )
        user_prompt = f"生态: {ecosystem}\n标杆标题: {title}\n详情与观察: {description}\n参考链接: {url}"

        bench = call_structured_llm(
            client=self.client,
            model=self.decision_model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            schema_cls=BenchmarkAnalysis,
            temperature=0.15,
        )

        # 2. 计算标杆语义向量并存入校准记忆库
        bid = f"bench_{hashlib.sha256(f'{ecosystem}:{title}'.encode()).hexdigest()[:12]}"
        vec = self.cluster_engine.embed_texts_cached([bid], [f"{title} | {description}"], item_type="BENCHMARK_ALPHA")[0]

        self.storage.add_calibration_memory(
            mem_id=bid,
            mem_type="BENCHMARK_ALPHA",
            ecosystem=ecosystem,
            summary=f"[成功标杆:{ecosystem}] {bench.benchmark_title} ({bench.monetization_model})",
            lesson=f"现有残疾点: {bench.current_ceiling_or_flaw} | 降维切入点: {bench.asymmetric_alpha_hook}",
            vec=vec,
            weight=1.1,
            track="both",
        )

        # 3. 同时把可迁移选品公理注入当前激活的商业插件与技术插件
        self.plugin_mgr.append_benchmark_anchor(
            "commercial", commercial_plugin, bench.benchmark_title, bench.transferable_rule
        )
        self.plugin_mgr.append_benchmark_anchor(
            "technical", technical_plugin, bench.benchmark_title, bench.asymmetric_alpha_hook
        )

        return bench.model_dump()
