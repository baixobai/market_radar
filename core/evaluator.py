import math
from typing import Dict, Any, List
from openai import OpenAI
from core.schema import CommercialVerdict, TechnicalVerdict
from core.storage import RadarStorage
from core.plugin_manager import PluginManager


class OrthogonalEvaluator:
    """L3 双轨正交评估内核：商业+冷启动分发通道轨道 vs 技术壁垒+反脆弱轨道"""

    def __init__(
        self,
        storage: RadarStorage,
        plugin_mgr: PluginManager,
        client: OpenAI,
        decision_model: str = "qwen3.8-max-0902"
    ):
        self.storage = storage
        self.plugin_mgr = plugin_mgr
        self.client = client
        self.decision_model = decision_model

    def _retrieve_local_memories(self, cluster_id: str) -> List[Dict[str, Any]]:
        cvec = self.storage.get_embedding(cluster_id)
        if cvec is None:
            return []
        hits = []
        for mtype in ("REFLECTION_NEG", "REFLECTION_POS", "BENCHMARK_ALPHA"):
            hits.extend(self.storage.search_similar(cvec, item_type=mtype, top_k=2, min_sim=0.68))
        hits.sort(key=lambda x: x[1], reverse=True)
        top_ids = [h[0] for h in hits[:3]]
        return self.storage.get_calibration_memories(top_ids)

    def evaluate_cluster(
        self,
        cluster: Dict[str, Any],
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering"
    ) -> Dict[str, Any]:
        cid = cluster["cluster_id"]
        ecosystem = cluster["ecosystem"]
        samples_text = "\n".join(
            [f"- [浏览:{t['views']}, 回复:{t['replies']}, 链接:{t.get('url','')}] {t['title']} ({t['content'][:220]})"
             for t in cluster["sample_topics"]]
        )
        base_context = (
            f"目标生态: {ecosystem}\n"
            f"需求簇规模: {cluster['topic_count']} 帖 | 总浏览: {cluster['total_views']} | 总回复: {cluster['total_replies']}\n"
            f"代表样本:\n{samples_text}"
        )

        local_memories = self._retrieve_local_memories(cid)

        # ---------------- 轨道 A：纯粹商业变现与冷启动分发通道盲测 ----------------
        comm_sys = (
            self.plugin_mgr.build_system_prompt("commercial", commercial_plugin, local_memories)
            + "\n\n【重要盲测约束】: 你只负责商业变现、付费主体、非官方Bug甄别与冷启动分发通道（Distribution/GTM）评估。"
            + "必须输出严格合法 JSON，字段: category_name (str), is_valid_pain (bool), "
            + "is_vendor_bug_or_outage (bool), payer_persona (str), pain_summary (str), "
            + "willingness_to_pay_score (int 1-10), distribution_channel (str), "
            + "reachability_score (int 1-10), first_100_users_playbook (str)。"
        )
        comm_resp = self.client.chat.completions.create(
            model=self.decision_model,
            messages=[
                {"role": "system", "content": comm_sys},
                {"role": "user", "content": f"请从纯商业变现与冷启动获客通道视角审计以下需求簇：\n{base_context}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        comm_verdict = CommercialVerdict.model_validate_json(comm_resp.choices[0].message.content)

        # ---------------- 轨道 B：纯粹技术护城河与架构稳定性评估 ----------------
        tech_sys = (
            self.plugin_mgr.build_system_prompt("technical", technical_plugin, local_memories)
            + "\n\n【重要盲测约束】: 你只负责评估当前技术武器视角下的破局壁垒、切入架构与版本维护稳定性。"
            + "必须输出严格合法 JSON，字段: penetration_layer (str), moat_score (int 1-10), "
            + "interface_stability_score (int 1-10), technical_architecture_hook (str), fragility_warning (str)。"
        )
        tech_resp = self.client.chat.completions.create(
            model=self.decision_model,
            messages=[
                {"role": "system", "content": tech_sys},
                {"role": "user", "content": f"请从技术架构壁垒与工程可维护性视角评估以下需求簇：\n{base_context}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        tech_verdict = TechnicalVerdict.model_validate_json(tech_resp.choices[0].message.content)

        # ---------------- 二维正交短板惩罚裁决律 ----------------
        if not comm_verdict.is_valid_pain or comm_verdict.is_vendor_bug_or_outage:
            verdict_status = "DISCARD_VENDOR_BUG"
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
            heat_factor = math.log10(max(10, cluster["total_views"]) + 10)
            final_score = round(wtp_factor * moat_factor * stab_factor * gtm_factor * heat_factor * 100, 2)

        record = {
            "cluster_id": cid,
            "ecosystem": ecosystem,
            "commercial_plugin": commercial_plugin,
            "technical_plugin": technical_plugin,
            "final_score": final_score,
            "verdict_status": verdict_status,
            "commercial": comm_verdict.model_dump(),
            "technical": tech_verdict.model_dump(),
            "sample_titles": [t["title"] for t in cluster["sample_topics"][:3]],
            "evidence_urls": [t["url"] for t in cluster["sample_topics"][:3]]
        }
        self.storage.save_evaluation(record)
        return record
