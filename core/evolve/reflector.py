from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

from openai import OpenAI

from core.cluster.clusterer import SemanticClusterer
from core.collect.adapters import create_manual_benchmark
from core.common.clients import call_structured_llm
from core.common.schema import (
    BenchmarkAnalysis,
    ClusterStatus,
    EmbeddingType,
    MemoryType,
    PluginTrack,
    ReflectionOutput,
    TelemetryOutcome,
)
from core.evaluate.plugins import PluginStore
from core.storage.repository import RadarRepository

MARKET_FEEDBACK_WEIGHT = 1.5
BENCHMARK_MEMORY_WEIGHT = 1.1


class ReflectionService:
    """阶段 4 元反思与市场闭环进化服务：承接人工纠偏、外部标杆与真实收款/失败硬事实反哺。"""

    def __init__(
        self,
        repository: RadarRepository,
        plugin_store: PluginStore,
        clusterer: SemanticClusterer,
        openai_client: OpenAI,
        decision_model: str = "qwen3.8-max-0902",
    ) -> None:
        self.repository = repository
        self.plugin_store = plugin_store
        self.clusterer = clusterer
        self.openai_client = openai_client
        self.decision_model = decision_model

    def _inject_rules_by_track(
        self,
        target_track: str,
        rule_text: str,
        source_cluster: str,
        commercial_plugin: str,
        technical_plugin: str,
        base_weight: float = 1.0,
        origin: str = "human_reflect",
    ) -> None:
        if target_track in (PluginTrack.COMMERCIAL.value, PluginTrack.BOTH.value):
            self.plugin_store.append_reflection_rule(
                PluginTrack.COMMERCIAL.value,
                commercial_plugin,
                rule_text,
                source_cluster,
                base_weight=base_weight,
                origin=origin,
            )
        if target_track in (PluginTrack.TECHNICAL.value, PluginTrack.BOTH.value):
            self.plugin_store.append_reflection_rule(
                PluginTrack.TECHNICAL.value,
                technical_plugin,
                rule_text,
                source_cluster,
                base_weight=base_weight,
                origin=origin,
            )

    def reflect_on_cluster(
        self,
        cluster_id: str,
        human_verdict: str,
        human_reason: str,
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
        mark_as_noise: bool = False,
    ) -> Dict[str, Any]:
        """对比系统原判与人工终判的偏差，生成通用公理、轨道隔离记忆与黄金基准标记。"""
        cluster = self.repository.get_cluster(cluster_id)
        if not cluster:
            raise ValueError(f"未找到 cluster_id={cluster_id}")
        previous_eval = self.repository.get_latest_evaluation(cluster_id) or {}

        system_prompt = (
            "你是 AI 决策系统的元学习反思架构师（Meta-Reflection Architect）。"
            "对比【系统此前评估】与【人类专家终判】的认知偏差，提炼一条跨软件通用的选品公理。"
            "必须严格输出合法 JSON，字段: target_track ('commercial'|'technical'|'both'), "
            "root_cause_diagnosis (str), abstract_policy_rule (str), noise_pattern_keyword (str), "
            "golden_expectation ('REJECT'|'APPROVE')。"
        )
        user_prompt = (
            f"目标生态: {cluster['ecosystem']}\n"
            f"需求簇代表标题: {cluster['representative_title']}\n"
            f"样本内容: {cluster['sample_json'][:1200]}\n"
            f"系统此前打分与判断: {json.dumps(previous_eval, ensure_ascii=False)[:1200]}\n"
            f"人类专家终判: {human_verdict}\n"
            f"人类专家纠偏理由: {human_reason}"
        )
        reflection = call_structured_llm(
            client=self.openai_client,
            model=self.decision_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=ReflectionOutput,
            temperature=0.1,
        )

        self._inject_rules_by_track(
            target_track=reflection.target_track,
            rule_text=reflection.abstract_policy_rule,
            source_cluster=cluster_id,
            commercial_plugin=commercial_plugin,
            technical_plugin=technical_plugin,
        )

        cluster_vector = self.repository.get_embedding(cluster_id)
        digest = hashlib.sha256(f"{cluster_id}:{human_reason}".encode("utf-8")).hexdigest()[:12]
        memory_type = (
            MemoryType.REFLECTION_NEG.value
            if human_verdict.upper() == "REJECT"
            else MemoryType.REFLECTION_POS.value
        )
        self.repository.save_calibration_memory(
            memory_id=f"ref_{digest}",
            memory_type=memory_type,
            ecosystem=cluster["ecosystem"],
            summary=f"[{cluster['ecosystem']}] {cluster['representative_title']}",
            lesson=f"专家终判={human_verdict}。根因: {reflection.root_cause_diagnosis} | 公理: {reflection.abstract_policy_rule}",
            vector=cluster_vector,
            weight=1.0,
            track=reflection.target_track,
        )

        if mark_as_noise and cluster_vector is not None:
            self.repository.save_embedding(f"noise_{cluster_id}", EmbeddingType.NOISE.value, cluster_vector)
            self.repository.update_cluster_status(cluster_id, ClusterStatus.IGNORED_NOISE.value, expected_verdict="REJECT")
        else:
            expected = human_verdict.upper() if human_verdict.upper() in ("APPROVE", "REJECT") else reflection.golden_expectation
            self.repository.update_cluster_status(cluster_id, ClusterStatus.GOLDEN_CASE.value, expected_verdict=expected)
        return reflection.model_dump()

    def reflect_from_telemetry(
        self,
        telemetry: Dict[str, Any],
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
    ) -> Dict[str, Any]:
        """真实市场盈亏反哺：以 1.5 倍高权重将真实收款或零转化失败沉淀为插件资产。"""
        outcome = telemetry["outcome"]
        if outcome not in (TelemetryOutcome.REVENUE_VERIFIED.value, TelemetryOutcome.MARKET_FAILED.value):
            return {"skipped": True, "reason": "当前仍处于 TESTING 阶段，待收款或确认失败后再反哺"}

        cluster_id = telemetry["cluster_id"]
        cluster = self.repository.get_cluster(cluster_id)
        if not cluster:
            raise ValueError(f"未找到 cluster_id={cluster_id}")
        previous_eval = self.repository.get_latest_evaluation(cluster_id) or {}

        is_win = outcome == TelemetryOutcome.REVENUE_VERIFIED.value
        verdict_label = "APPROVE" if is_win else "REJECT"

        system_prompt = (
            "你是商业现金流验证系统的复盘架构师。现在收到了来自真实市场的硬事实结果（真实收款或零转化失败）。"
            "真实市场结果具有最高权威，请提炼一条跨软件通用的选品/避坑公理，提高未来微生意正向现金流命中率。"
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
            f"系统原评估快照: {json.dumps(previous_eval, ensure_ascii=False)[:1000]}"
        )
        reflection = call_structured_llm(
            client=self.openai_client,
            model=self.decision_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=ReflectionOutput,
            temperature=0.1,
        )

        if is_win:
            anchor_title = f"[实收${telemetry['revenue_usd']}] {telemetry['mvp_name']}"
            self.plugin_store.append_benchmark_anchor(
                PluginTrack.COMMERCIAL.value,
                commercial_plugin,
                anchor_title,
                reflection.abstract_policy_rule,
                base_weight=MARKET_FEEDBACK_WEIGHT,
                origin="self_revenue",
            )
            if reflection.target_track in (PluginTrack.TECHNICAL.value, PluginTrack.BOTH.value):
                self.plugin_store.append_benchmark_anchor(
                    PluginTrack.TECHNICAL.value,
                    technical_plugin,
                    anchor_title,
                    reflection.abstract_policy_rule,
                    base_weight=MARKET_FEEDBACK_WEIGHT,
                    origin="self_revenue",
                )
        else:
            self._inject_rules_by_track(
                target_track=reflection.target_track,
                rule_text=reflection.abstract_policy_rule,
                source_cluster=cluster_id,
                commercial_plugin=commercial_plugin,
                technical_plugin=technical_plugin,
                base_weight=MARKET_FEEDBACK_WEIGHT,
                origin="market_telemetry",
            )

        cluster_vector = self.repository.get_embedding(cluster_id)
        memory_type = MemoryType.REVENUE_WIN.value if is_win else MemoryType.MARKET_FAILURE.value
        self.repository.save_calibration_memory(
            memory_id=f"mkt_{telemetry['telemetry_id']}_{cluster_id}",
            memory_type=memory_type,
            ecosystem=cluster["ecosystem"],
            summary=(
                f"[真实市场:{outcome}] {telemetry['mvp_name']} "
                f"(点击:{telemetry['clicks']}, 付费:{telemetry['paid_conversions']}, 实收:${telemetry['revenue_usd']})"
            ),
            lesson=f"市场真值={verdict_label}。复盘根因: {reflection.root_cause_diagnosis} | 公理: {reflection.abstract_policy_rule}",
            vector=cluster_vector,
            weight=MARKET_FEEDBACK_WEIGHT,
            track=reflection.target_track,
        )
        self.repository.mark_telemetry_reflected(int(telemetry["telemetry_id"]))
        return {
            "outcome": outcome,
            "market_weight": MARKET_FEEDBACK_WEIGHT,
            "reflection": reflection.model_dump(),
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
        """吸收外部正向赚钱标杆：落库 BENCHMARK 信号、拆解降维切入点并双轨注入插件锚点。"""
        for event in create_manual_benchmark(ecosystem=ecosystem, title=title, content=description, url=url):
            self.repository.upsert_signal(event.model_dump())

        system_prompt = (
            "你是专精于非对称降维竞争的商业拆解专家。用户提供了一个已被市场验证赚到钱的产品/工具标杆案例。"
            "请拆解其商业模式、现有方案的天花板，以及我们用工程优势进行降维切入的机会。"
            "必须严格输出合法 JSON，字段: benchmark_title (str), monetization_model (str), "
            "current_ceiling_or_flaw (str), asymmetric_alpha_hook (str), transferable_rule (str)。"
        )
        user_prompt = f"生态: {ecosystem}\n标杆标题: {title}\n详情与观察: {description}\n参考链接: {url}"
        analysis = call_structured_llm(
            client=self.openai_client,
            model=self.decision_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=BenchmarkAnalysis,
            temperature=0.15,
        )

        digest = hashlib.sha256(f"{ecosystem}:{title}".encode("utf-8")).hexdigest()[:12]
        benchmark_id = f"bench_{digest}"
        vector = self.clusterer.embed_texts_cached(
            [benchmark_id],
            [f"{title} | {description}"],
            item_type=MemoryType.BENCHMARK_ALPHA.value,
        )[0]

        self.repository.save_calibration_memory(
            memory_id=benchmark_id,
            memory_type=MemoryType.BENCHMARK_ALPHA.value,
            ecosystem=ecosystem,
            summary=f"[成功标杆:{ecosystem}] {analysis.benchmark_title} ({analysis.monetization_model})",
            lesson=f"现有残疾点: {analysis.current_ceiling_or_flaw} | 降维切入点: {analysis.asymmetric_alpha_hook}",
            vector=vector,
            weight=BENCHMARK_MEMORY_WEIGHT,
            track=PluginTrack.BOTH.value,
        )
        self.plugin_store.append_benchmark_anchor(
            PluginTrack.COMMERCIAL.value, commercial_plugin, analysis.benchmark_title, analysis.transferable_rule
        )
        self.plugin_store.append_benchmark_anchor(
            PluginTrack.TECHNICAL.value, technical_plugin, analysis.benchmark_title, analysis.asymmetric_alpha_hook
        )
        return analysis.model_dump()
