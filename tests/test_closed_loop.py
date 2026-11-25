from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.cli.parser import build_parser
from core.cluster.clusterer import SemanticClusterer
from core.common.config import PLUGINS_DIR
from core.common.schema import ClusterStatus, SignalType, TelemetryOutcome, VerdictStatus
from core.evaluate.evaluator import OrthogonalEvaluator
from core.evaluate.plugins import PluginStore
from core.evolve.reflector import ReflectionService
from core.storage.repository import RadarRepository


class FakeOpenAIClient:
    """确定性本地 Mock OpenAI 客户端，覆盖向量聚类、双轨盲测与元反思全闭环。"""

    def __init__(self) -> None:
        self.chat_calls: list[dict[str, str]] = []
        self.embed_calls = 0
        self.embeddings = SimpleNamespace(create=self._create_embeddings)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    def _encode(self, text: str) -> list[float]:
        vector = np.zeros(16, dtype=np.float32)
        lowered = text.lower()
        if any(word in lowered for word in ("oauth", "credential", "agency", "client")):
            vector[0], vector[1] = 1.0, 0.2
        elif any(word in lowered for word in ("crash", "oom", "outage", "bug")):
            vector[4], vector[5] = 1.0, 0.1
        elif any(word in lowered for word in ("free", "theme", "color", "obsidian")):
            vector[8], vector[9] = 1.0, 0.1
        else:
            vector[12] = 1.0
        return (vector / np.linalg.norm(vector)).tolist()

    def _create_embeddings(self, model, input, dimensions=1024, encoding_format="float"):
        self.embed_calls += 1
        data = [SimpleNamespace(index=idx, embedding=self._encode(txt)) for idx, txt in enumerate(input)]
        return SimpleNamespace(data=data)

    def _create_chat(self, model, messages, response_format=None, temperature=0.1):
        system_msg = messages[0]["content"]
        user_msg = messages[1]["content"]
        self.chat_calls.append({"system": system_msg, "user": user_msg})

        if "非对称降维竞争的商业拆解专家" in system_msg:
            payload = {
                "benchmark_title": "n8n Agency OAuth Bridge",
                "monetization_model": "$49/月 B2B 订阅",
                "current_ceiling_or_flaw": "仅支持手动粘贴 JSON，无法自动监测过期",
                "asymmetric_alpha_hook": "外部 Sidecar 心跳监控 + 自动续签提醒与白标月报",
                "transferable_rule": "优先切入 Agency 客户交付留存与静默过期运维痛点",
            }
        elif "元学习反思架构师" in system_msg or "复盘架构师" in system_msg:
            if "MARKET_FAILED" in user_msg:
                payload = {
                    "target_track": "commercial",
                    "root_cause_diagnosis": "误把免费极客社区的装饰性抱怨当成付费刚需",
                    "abstract_policy_rule": "免费开源主题美化类需求即使互动高也严禁高估付费意愿",
                    "noise_pattern_keyword": "theme color",
                    "golden_expectation": "REJECT",
                }
            elif "REVENUE_VERIFIED" in user_msg:
                payload = {
                    "target_track": "both",
                    "root_cause_diagnosis": "B2B 交付方愿意直接为省工时和防客户断连买单",
                    "abstract_policy_rule": "涉及多客户凭证托管与生产断连止损的 B2B 痛点具备高首单转化率",
                    "noise_pattern_keyword": "",
                    "golden_expectation": "APPROVE",
                }
            else:
                payload = {
                    "target_track": "commercial",
                    "root_cause_diagnosis": "未能识别原厂实验版本崩溃属于官方必修 Bug",
                    "abstract_policy_rule": "原厂客户端崩溃与 OOM 报错一律判为官方缺陷并零分淘汰",
                    "noise_pattern_keyword": "crash oom",
                    "golden_expectation": "REJECT",
                }
        elif "商业变现" in system_msg:
            if "crash" in user_msg.lower() or "oom" in user_msg.lower():
                payload = {
                    "category_name": "客户端崩溃 Bug",
                    "is_valid_pain": True,
                    "is_vendor_bug_or_outage": True,
                    "payer_persona": "免费开源白嫖党",
                    "pain_summary": "原厂客户端 OOM 崩溃",
                    "willingness_to_pay_score": 2,
                    "estimated_price_point": "$0",
                    "payment_evidence": "无付费意愿",
                    "mvp_effort_days": 14,
                    "distribution_channel": "原帖回复",
                    "reachability_score": 6,
                    "first_100_users_playbook": "不建议冷启动",
                }
            elif "free" in user_msg.lower() or "theme" in user_msg.lower():
                learned_reject = "MARKET_FAILURE" in system_msg
                payload = {
                    "category_name": "免费主题配色工具",
                    "is_valid_pain": True,
                    "is_vendor_bug_or_outage": False,
                    "payer_persona": "免费开源白嫖党" if learned_reject else "个人高客单价效率用户",
                    "pain_summary": "用户想要更好看的免费主题配色",
                    "willingness_to_pay_score": 3 if learned_reject else 7,
                    "estimated_price_point": "$0" if learned_reject else "$15买断",
                    "payment_evidence": "社区要求开源免费",
                    "mvp_effort_days": 5,
                    "distribution_channel": "原帖回复",
                    "reachability_score": 7,
                    "first_100_users_playbook": "论坛回帖",
                }
            else:
                payload = {
                    "category_name": "Agency 多客户 OAuth 凭据托管",
                    "is_valid_pain": True,
                    "is_vendor_bug_or_outage": False,
                    "payer_persona": "B2B企业/Agency交付方",
                    "pain_summary": "代理商管理数十个客户 OAuth 凭据，过期导致工作流静默中断",
                    "willingness_to_pay_score": 9,
                    "estimated_price_point": "$49/月订阅",
                    "payment_evidence": "多家 Agency 愿购买第三方托管服务",
                    "mvp_effort_days": 5,
                    "distribution_channel": "原帖回复",
                    "reachability_score": 9,
                    "first_100_users_playbook": "在论坛原帖下提供 14 天免费试用链接转化前 30 家 Agency",
                }
        else:
            payload = {
                "penetration_layer": "外部生产运维 Sidecar",
                "moat_score": 8,
                "interface_stability_score": 8,
                "technical_architecture_hook": "外部心跳探针 + 客户白标状态页与月报",
                "fragility_warning": "关注官方 API 限流变化",
            }

        wrapped = f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=wrapped))])


class TestClosedLoopArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="market_radar_loop_"))
        self.plugins_dir = self.tmp_dir / "plugins"
        shutil.copytree(PLUGINS_DIR, self.plugins_dir)

        self.repository = RadarRepository(db_path=self.tmp_dir / "radar.db")
        self.plugin_store = PluginStore(base_dir=self.plugins_dir, audit_log_path=self.tmp_dir / "evolution.jsonl")
        self.openai_client = FakeOpenAIClient()
        self.clusterer = SemanticClusterer(self.repository, self.openai_client)
        self.evaluator = OrthogonalEvaluator(self.repository, self.plugin_store, self.openai_client)
        self.reflector = ReflectionService(self.repository, self.plugin_store, self.clusterer, self.openai_client)

    def tearDown(self) -> None:
        self.repository.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_cli_flags_work_before_and_after_subcommand(self) -> None:
        parser = build_parser()
        before = parser.parse_args(["--comm-plugin", "indie_cashflow", "eval", "--ecosystem", "n8n"])
        after = parser.parse_args(["eval", "--ecosystem", "n8n", "--comm-plugin", "indie_cashflow", "--tech-plugin", "b2b_ops_sidecar"])
        self.assertEqual(before.comm_plugin, "indie_cashflow")
        self.assertEqual(after.comm_plugin, "indie_cashflow")
        self.assertEqual(after.tech_plugin, "b2b_ops_sidecar")

    def test_full_closed_loop_with_orphan_archiving_and_orthogonal_isolation(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        signals = [
            {
                "signal_id": "s_oauth_1", "source": "discourse", "ecosystem": "n8n",
                "signal_type": SignalType.PAIN.value, "author_hint": "agency_1",
                "title": "Agency multi-client OAuth credential expires silently",
                "content": "We manage 30 client workflows and lose billable hours",
                "url": "https://community.n8n.io/t/1", "views": 3200, "replies": 45, "likes": 30, "created_at": now_iso,
            },
            {
                "signal_id": "s_oauth_2", "source": "discourse", "ecosystem": "n8n",
                "signal_type": SignalType.PAIN.value, "author_hint": "agency_2",
                "title": "How agencies hand off client OAuth credentials safely?",
                "content": "Client credential sharing is a huge agency pain point",
                "url": "https://community.n8n.io/t/2", "views": 2100, "replies": 28, "likes": 18, "created_at": now_iso,
            },
            {
                "signal_id": "s_bug_1", "source": "discourse", "ecosystem": "n8n",
                "signal_type": SignalType.PAIN.value, "author_hint": "user_bug",
                "title": "Desktop app crash with OOM after update",
                "content": "Latest update causes immediate crash and OOM outage",
                "url": "https://community.n8n.io/t/3", "views": 5000, "replies": 60, "likes": 10, "created_at": now_iso,
            },
            {
                "signal_id": "s_theme_1", "source": "discourse", "ecosystem": "n8n",
                "signal_type": SignalType.PAIN.value, "author_hint": "user_theme",
                "title": "Need free obsidian dark theme color customizer",
                "content": "Looking for a free theme color plugin",
                "url": "https://community.n8n.io/t/4", "views": 1800, "replies": 15, "likes": 12, "created_at": now_iso,
            },
        ]
        for signal in signals:
            self.assertTrue(self.repository.upsert_signal(signal))

        clusters = self.clusterer.cluster_ecosystem("n8n")
        self.assertEqual(len(clusters), 3)
        embed_calls_first = self.openai_client.embed_calls

        by_key = {}
        for cluster in clusters:
            title = cluster["representative_title"].lower()
            if "oauth" in title:
                by_key["oauth"] = cluster
            elif "crash" in title:
                by_key["bug"] = cluster
            elif "theme" in title:
                by_key["theme"] = cluster
        self.assertEqual(set(by_key.keys()), {"oauth", "bug", "theme"})

        ev_oauth = self.evaluator.evaluate_cluster(by_key["oauth"])
        ev_bug = self.evaluator.evaluate_cluster(by_key["bug"])
        ev_theme_before = self.evaluator.evaluate_cluster(by_key["theme"])
        self.assertEqual(ev_oauth["verdict_status"], VerdictStatus.CANDIDATE_MVP.value)
        self.assertEqual(ev_bug["verdict_status"], VerdictStatus.DISCARD_VENDOR_BUG.value)
        self.assertEqual(ev_theme_before["verdict_status"], VerdictStatus.CANDIDATE_MVP.value)

        self.reflector.reflect_on_cluster(
            cluster_id=by_key["bug"]["cluster_id"],
            human_verdict="REJECT",
            human_reason="原厂崩溃 Bug，用户只等官方修",
            mark_as_noise=True,
        )

        # L5 过程测试 -> MVP_TESTING
        testing = self.repository.save_telemetry(by_key["oauth"]["cluster_id"], "n8n-oauth-bridge", clicks=20, leads=3)
        self.assertEqual(testing["outcome"], TelemetryOutcome.TESTING.value)
        self.assertEqual(self.repository.get_cluster(by_key["oauth"]["cluster_id"])["status"], ClusterStatus.MVP_TESTING.value)

        # L5 真实现金流收款 -> 1.5 倍高权反哺
        win = self.repository.save_telemetry(
            by_key["oauth"]["cluster_id"], "n8n-oauth-bridge", clicks=120, leads=14, paid_conversions=3, revenue_usd=147.0
        )
        win_feedback = self.reflector.reflect_from_telemetry(win)
        self.assertEqual(win_feedback["outcome"], TelemetryOutcome.REVENUE_VERIFIED.value)

        # L5 真实市场 $0 失败 -> 1.5 倍负反馈
        fail = self.repository.save_telemetry(
            by_key["theme"]["cluster_id"], "theme-color-pro", clicks=95, leads=1, conclude_failed=True
        )
        fail_feedback = self.reflector.reflect_from_telemetry(fail)
        self.assertEqual(fail_feedback["outcome"], TelemetryOutcome.MARKET_FAILED.value)

        # 注入一个陈旧未受保护孤儿簇，验证重聚时自动归档为 ARCHIVED
        self.repository.save_cluster({
            "cluster_id": "clu_n8n_stale_orphan",
            "ecosystem": "n8n",
            "topic_count": 1,
            "total_views": 10,
            "total_replies": 0,
            "heat_score": 10.0,
            "representative_title": "stale orphan",
            "sample_topics": [],
            "status": ClusterStatus.PENDING_EVAL.value,
        })

        # 调高第二帖浏览量，验证质心对齐保住原 cluster_id、缓存零新增 API、孤儿簇被归档
        self.repository.conn.execute("UPDATE raw_signals SET views = 9999 WHERE signal_id = 's_oauth_2'")
        self.repository.conn.commit()
        round2 = self.clusterer.cluster_ecosystem("n8n")
        self.assertEqual(self.openai_client.embed_calls, embed_calls_first)
        self.assertEqual(len(round2), 2)
        self.assertIn(by_key["oauth"]["cluster_id"], {item["cluster_id"] for item in round2})
        self.assertEqual(self.repository.get_cluster("clu_n8n_stale_orphan")["status"], ClusterStatus.ARCHIVED.value)

        # 黄金回归 + 正交隔离验证
        golden = self.repository.list_clusters_for_eval("n8n", golden_only=True)
        self.assertEqual(len(golden), 2)
        self.openai_client.chat_calls.clear()
        results_by_id = {}
        for cluster in golden:
            result = self.evaluator.evaluate_cluster(cluster)
            results_by_id[cluster["cluster_id"]] = result
            self.assertTrue(result["regression_pass"])

        self.assertEqual(results_by_id[by_key["theme"]["cluster_id"]]["verdict_status"], VerdictStatus.DISCARD_LOW_WTP.value)
        theme_tech_calls = [
            call for call in self.openai_client.chat_calls
            if "技术架构壁垒" in call["user"] and "theme" in call["user"].lower()
        ]
        self.assertEqual(len(theme_tech_calls), 1)
        self.assertNotIn("MARKET_FAILURE", theme_tech_calls[0]["system"])

        # Benchmark 同步落库 L1
        self.reflector.ingest_benchmark("n8n", "n8n Agency OAuth Bridge", "月入 $3k 代理商工具", "https://example.com")
        self.assertEqual(self.repository.count_signals_by_type("n8n", SignalType.BENCHMARK.value), 1)

        stats = self.repository.get_dashboard_stats()
        self.assertEqual(stats["telemetry"]["wins"], 1)
        self.assertEqual(stats["telemetry"]["failures"], 1)
        self.assertAlmostEqual(stats["telemetry"]["total_revenue_usd"], 147.0)


if __name__ == "__main__":
    unittest.main()
