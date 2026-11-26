from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from core.common.clients import call_structured_llm
from core.common.schema import (
    CommercialVerdict,
    MemoryType,
    PluginTrack,
    TechnicalVerdict,
    VerdictStatus,
)
from core.evaluate.plugins import PluginStore
from core.storage.repository import RadarRepository

MEMORY_TYPES = (
    MemoryType.REVENUE_WIN.value,
    MemoryType.MARKET_FAILURE.value,
    MemoryType.REFLECTION_NEG.value,
    MemoryType.REFLECTION_POS.value,
    MemoryType.BENCHMARK_ALPHA.value,
)
MIN_PASS_SCORE = 6
MEMORY_SIMILARITY_CUTOFF = 0.68

COMMERCIAL_OUTPUT_CONSTRAINT = (
    "\n\n【重要盲测约束】: 你只负责商业变现、付费主体、已有金钱流向证据、首单定价、MVP出活天数、"
    "非官方Bug甄别与冷启动分发通道评估，不要掺杂底层技术实现幻想。"
    "必须输出严格合法 JSON，字段: category_name (str), is_valid_pain (bool), "
    "is_vendor_bug_or_outage (bool), payer_persona (str), pain_summary (str), "
    "willingness_to_pay_score (int 1-10), estimated_price_point (str), payment_evidence (str), "
    "mvp_effort_days (int 1-90), distribution_channel (str), "
    "reachability_score (int 1-10), first_100_users_playbook (str)。"
)

TECHNICAL_OUTPUT_CONSTRAINT = (
    "\n\n【重要盲测约束】: 你只负责评估当前技术武器视角下的破局壁垒、切入架构与版本维护稳定性，不要考虑商业吹嘘。"
    "必须输出严格合法 JSON，字段: penetration_layer (str), moat_score (int 1-10), "
    "interface_stability_score (int 1-10), technical_architecture_hook (str), fragility_warning (str)。"
)


def compute_bottleneck_verdict(
    commercial: CommercialVerdict,
    technical: TechnicalVerdict,
    total_views: int,
) -> Tuple[str, float]:
    """执行二维正交短板乘法裁决律（含 7 天快现金流周期因子）。"""
    if commercial.is_vendor_bug_or_outage:
        return VerdictStatus.DISCARD_VENDOR_BUG.value, 0.0
    if not commercial.is_valid_pain:
        return VerdictStatus.DISCARD_INVALID_PAIN.value, 0.0
    if commercial.willingness_to_pay_score < MIN_PASS_SCORE:
        return VerdictStatus.DISCARD_LOW_WTP.value, 0.0
    if technical.moat_score < MIN_PASS_SCORE:
        return VerdictStatus.DISCARD_LOW_MOAT.value, 0.0

    wtp_factor = (commercial.willingness_to_pay_score / 10.0) ** 1.5
    moat_factor = technical.moat_score / 10.0
    stability_factor = technical.interface_stability_score / 10.0
    gtm_factor = 0.65 + 0.35 * (commercial.reachability_score / 10.0)
    effort_days = max(1, commercial.mvp_effort_days)
    speed_factor = 1.0 if effort_days <= 7 else max(0.65, 1.0 - 0.12 * math.log2(effort_days / 7.0))
    heat_factor = math.log10(max(10, total_views) + 10)
    final_score = round(
        wtp_factor * moat_factor * stability_factor * gtm_factor * speed_factor * heat_factor * 100.0,
        2,
    )
    return VerdictStatus.CANDIDATE_MVP.value, final_score


class OrthogonalEvaluator:
    """阶段 3 双轨正交深度评估内核：坚守深度推理模型与严格轨道隔离。"""

    def __init__(
        self,
        repository: RadarRepository,
        plugin_store: PluginStore,
        openai_client: OpenAI,
        decision_model: str = "qwen3.8-max-0902",
    ) -> None:
        self.repository = repository
        self.plugin_store = plugin_store
        self.openai_client = openai_client
        self.decision_model = decision_model

    def _retrieve_track_memories(self, cluster_id: str, track: str) -> List[Dict[str, Any]]:
        cluster_vector = self.repository.get_embedding(cluster_id)
        if cluster_vector is None:
            return []

        matches: List[Tuple[str, float]] = []
        for memory_type in MEMORY_TYPES:
            matches.extend(
                self.repository.search_similar(
                    query_vector=cluster_vector,
                    item_type=memory_type,
                    top_k=2,
                    min_similarity=MEMORY_SIMILARITY_CUTOFF,
                )
            )
        if not matches:
            return []

        similarity_map = {memory_id: similarity for memory_id, similarity in matches}
        memories = self.repository.list_calibration_memories(list(similarity_map.keys()), track=track)
        memories.sort(
            key=lambda item: similarity_map.get(item["mem_id"], 0.0) * float(item.get("confidence_weight", 1.0)),
            reverse=True,
        )
        return memories[:3]

    def _build_cluster_context(self, cluster: Dict[str, Any]) -> str:
        sample_lines = [
            f"- [作者:@{topic.get('author_hint') or 'unknown'} | 来源:{topic.get('source', '')} | "
            f"浏览:{topic['views']}, 回复:{topic['replies']}, 赞:{topic.get('likes', 0)} | 链接:{topic.get('url', '')}] "
            f"{topic['title']}\n  {topic['content'][:900]}"
            for topic in cluster["sample_topics"]
        ]
        unique_authors = cluster.get("unique_authors", cluster["topic_count"])
        return (
            f"目标生态: {cluster['ecosystem']}\n"
            f"需求簇规模: {cluster['topic_count']} 帖 (独立发帖作者: {unique_authors} 人) | "
            f"总浏览: {cluster['total_views']} | 总回复: {cluster['total_replies']} | "
            f"动量: {cluster.get('velocity_score', 1.0)}\n"
            f"代表样本:\n" + "\n".join(sample_lines)
        )

    def evaluate_cluster(
        self,
        cluster: Dict[str, Any],
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
    ) -> Dict[str, Any]:
        cluster_id = cluster["cluster_id"]
        context = self._build_cluster_context(cluster)

        commercial_memories = self._retrieve_track_memories(cluster_id, track=PluginTrack.COMMERCIAL.value)
        technical_memories = self._retrieve_track_memories(cluster_id, track=PluginTrack.TECHNICAL.value)

        commercial_system = (
            self.plugin_store.build_system_prompt(PluginTrack.COMMERCIAL.value, commercial_plugin, commercial_memories)
            + COMMERCIAL_OUTPUT_CONSTRAINT
        )
        technical_system = (
            self.plugin_store.build_system_prompt(PluginTrack.TECHNICAL.value, technical_plugin, technical_memories)
            + TECHNICAL_OUTPUT_CONSTRAINT
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            commercial_future = pool.submit(
                call_structured_llm,
                self.openai_client,
                self.decision_model,
                commercial_system,
                f"请从纯商业现金流与冷启动获客通道视角审计以下需求簇：\n{context}",
                CommercialVerdict,
                0.1,
            )
            technical_future = pool.submit(
                call_structured_llm,
                self.openai_client,
                self.decision_model,
                technical_system,
                f"请从技术架构壁垒与工程可维护性视角评估以下需求簇：\n{context}",
                TechnicalVerdict,
                0.1,
            )
            commercial_verdict = commercial_future.result()
            technical_verdict = technical_future.result()

        verdict_status, final_score = compute_bottleneck_verdict(
            commercial=commercial_verdict,
            technical=technical_verdict,
            total_views=int(cluster["total_views"]),
        )

        expected_verdict = cluster.get("expected_verdict")
        regression_pass: Optional[bool] = None
        if expected_verdict == "APPROVE":
            regression_pass = verdict_status == VerdictStatus.CANDIDATE_MVP.value
        elif expected_verdict == "REJECT":
            regression_pass = verdict_status != VerdictStatus.CANDIDATE_MVP.value

        evaluation = {
            "cluster_id": cluster_id,
            "ecosystem": cluster["ecosystem"],
            "commercial_plugin": commercial_plugin,
            "technical_plugin": technical_plugin,
            "final_score": final_score,
            "verdict_status": verdict_status,
            "expected_verdict": expected_verdict,
            "regression_pass": regression_pass,
            "commercial": commercial_verdict.model_dump(),
            "technical": technical_verdict.model_dump(),
            "sample_titles": [topic["title"] for topic in cluster["sample_topics"][:3]],
            "evidence_urls": [topic["url"] for topic in cluster["sample_topics"][:3]],
        }
        self.repository.save_evaluation(evaluation)
        return evaluation
