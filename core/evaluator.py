import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional
from openai import OpenAI
from core.config import call_structured_llm
from core.schema import CommercialVerdict, TechnicalVerdict
from core.storage import RadarStorage
from core.plugin_manager import PluginManager

MEMORY_TYPES = (
    "REVENUE_WIN",
    "MARKET_FAILURE",
    "REFLECTION_NEG",
    "REFLECTION_POS",
    "BENCHMARK_ALPHA",
)


class OrthogonalEvaluator:
    """L3 双轨正交评估内核：严格轨道隔离的商业现金流审计 vs 技术壁垒审计"""

    def __init__(
        self,
        storage: RadarStorage,
        plugin_mgr: PluginManager,
        client: OpenAI,
        decision_model: str = "qwen3.8-max-0902",
    ):
        self.storage = storage
        self.plugin_mgr = plugin_mgr
        self.client = client
        self.decision_model = decision_model

    def _retrieve_local_memories(self, cluster_id: str, track: str) -> List[Dict[str, Any]]:
        """按轨道检索局部相似记忆，严格维护正交盲测隔离（商业轨道不见纯技术记忆，反之亦然）"""
        cvec = self.storage.get_embedding(cluster_id)
        if cvec is None:
            return []
        hits = []
        for mtype in MEMORY_TYPES:
            hits.extend(self.storage.search_similar(cvec, item_type=mtype, top_k=2, min_sim=0.68))
        if not hits:
            return []

        sim_map = {h[0]: h[1] for h in hits}
        memories = self.storage.get_calibration_memories(list(sim_map.keys()), track=track)
        # 综合相似度 × 置信权重排序（真实市场盈亏 confidence_weight=1.5 优先）
        memories.sort(
            key=lambda m: sim_map.get(m["mem_id"], 0.0) * float(m.get("confidence_weight", 1.0)),
            reverse=True,
        )
        return memories[:3]

    def evaluate_cluster(
        self,
        cluster: Dict[str, Any],
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
    ) -> Dict[str, Any]:
        cid = cluster["cluster_id"]
        ecosystem = cluster["ecosystem"]
        samples_text = "\n".join(
            [
                f"- [作者:@{t.get('author_hint') or 'unknown'} | 来源:{t.get('source', '')} | "
                f"浏览:{t['views']}, 回复:{t['replies']}, 赞:{t.get('likes', 0)} | 链接:{t.get('url', '')}] "
                f"{t['title']}\n  {t['content'][:900]}"
                for t in cluster["sample_topics"]
            ]
        )
        unique_authors = cluster.get("unique_authors", cluster["topic_count"])
        base_context = (
            f"目标生态: {ecosystem}\n"
            f"需求簇规模: {cluster['topic_count']} 帖 (独立发帖作者: {unique_authors} 人) | "
            f"总浏览: {cluster['total_views']} | 总回复: {cluster['total_replies']} | 动量: {cluster.get('velocity_score', 1.0)}\n"
            f"代表样本:\n{samples_text}"
        )

        # 严格正交：双轨各自检索本轨道及通用记忆
        comm_memories = self._retrieve_local_memories(cid, track="commercial")
        tech_memories = self._retrieve_local_memories(cid, track="technical")

        # ---------------- 轨道 A：纯粹商业现金流、定价锚点与冷启动分发通道盲测 ----------------
        comm_sys = (
            self.plugin_mgr.build_system_prompt("commercial", commercial_plugin, comm_memories)
            + "\n\n【重要盲测约束】: 你只负责商业变现、付费主体、已有金钱流向证据、首单定价、MVP出活天数、"
            + "非官方Bug甄别与冷启动分发通道（Distribution/GTM）评估，不要掺杂底层技术实现幻想。"
            + "必须输出严格合法 JSON，字段: category_name (str), is_valid_pain (bool), "
            + "is_vendor_bug_or_outage (bool), payer_persona (str), pain_summary (str), "
            + "willingness_to_pay_score (int 1-10), estimated_price_point (str), payment_evidence (str), "
            + "mvp_effort_days (int 1-90), distribution_channel (str), "
            + "reachability_score (int 1-10), first_100_users_playbook (str)。"
        )

        # ---------------- 轨道 B：纯粹技术护城河与架构稳定性评估 ----------------
        tech_sys = (
            self.plugin_mgr.build_system_prompt("technical", technical_plugin, tech_memories)
            + "\n\n【重要盲测约束】: 你只负责评估当前技术武器视角下的破局壁垒、切入架构与版本维护稳定性，不要考虑商业吹嘘。"
            + "必须输出严格合法 JSON，字段: penetration_layer (str), moat_score (int 1-10), "
            + "interface_stability_score (int 1-10), technical_architecture_hook (str), fragility_warning (str)。"
        )

        # 双轨正交并发调用，单簇评估耗时直接减半
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_comm = pool.submit(
                call_structured_llm,
                self.client,
                self.decision_model,
                comm_sys,
                f"请从纯商业现金流与冷启动获客通道视角审计以下需求簇：\n{base_context}",
                CommercialVerdict,
                0.1,
            )
            fut_tech = pool.submit(
                call_structured_llm,
                self.client,
                self.decision_model,
                tech_sys,
                f"请从技术架构壁垒与工程可维护性视角评估以下需求簇：\n{base_context}",
                TechnicalVerdict,
                0.1,
            )
            comm_verdict = fut_comm.result()
            tech_verdict = fut_tech.result()

        # ---------------- 二维正交短板乘法裁决律（含快现金流周期因子） ----------------
        if comm_verdict.is_vendor_bug_or_outage:
            verdict_status = "DISCARD_VENDOR_BUG"
            final_score = 0.0
        elif not comm_verdict.is_valid_pain:
            verdict_status = "DISCARD_INVALID_PAIN"
            final_score = 0.0
        elif comm_verdict.willingness_to_pay_score < 6:
            verdict_status = "DISCARD_LOW_WTP"
            final_score = 0.0
        elif tech_verdict.moat_score < 6:
            verdict_status = "DISCARD_LOW_MOAT"
            final_score = 0.0
        else:
            verdict_status = "CANDIDATE_MVP"
            wtp_factor = (comm_verdict.willingness_to_pay_score / 10.0) ** 1.5
            moat_factor = tech_verdict.moat_score / 10.0
            stab_factor = tech_verdict.interface_stability_score / 10.0
            gtm_factor = 0.65 + 0.35 * (comm_verdict.reachability_score / 10.0)
            # 快现金流周期因子：7天内可交付 MVP=1.0，30天≈0.84，90天≈0.68，防止陷入数月重型开发陷阱
            effort_days = max(1, comm_verdict.mvp_effort_days)
            speed_factor = 1.0 if effort_days <= 7 else max(0.65, 1.0 - 0.12 * math.log2(effort_days / 7.0))
            heat_factor = math.log10(max(10, cluster["total_views"]) + 10)
            final_score = round(
                wtp_factor * moat_factor * stab_factor * gtm_factor * speed_factor * heat_factor * 100,
                2,
            )

        # 黄金基准回归校验（若该簇带有 expected_verdict，自动判定是否通过回归）
        expected = cluster.get("expected_verdict")
        regression_pass: Optional[bool] = None
        if expected == "APPROVE":
            regression_pass = verdict_status == "CANDIDATE_MVP"
        elif expected == "REJECT":
            regression_pass = verdict_status != "CANDIDATE_MVP"

        record = {
            "cluster_id": cid,
            "ecosystem": ecosystem,
            "commercial_plugin": commercial_plugin,
            "technical_plugin": technical_plugin,
            "final_score": final_score,
            "verdict_status": verdict_status,
            "expected_verdict": expected,
            "regression_pass": regression_pass,
            "commercial": comm_verdict.model_dump(),
            "technical": tech_verdict.model_dump(),
            "sample_titles": [t["title"] for t in cluster["sample_topics"][:3]],
            "evidence_urls": [t["url"] for t in cluster["sample_topics"][:3]],
        }
        self.storage.save_evaluation(record)
        return record
