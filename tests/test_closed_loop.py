import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.config import PLUGINS_DIR
from core.storage import RadarStorage
from core.cluster_engine import SemanticClusterEngine, compute_velocity_score
from core.plugin_manager import PluginManager
from core.evaluator import OrthogonalEvaluator
from core.reflector import ReflectionEngine
from run import build_parser


class FakeOpenAIClient:
    """确定性本地 Mock OpenAI 客户端，支持语义聚类向量与双轨结构化评估/反思验证"""

    def __init__(self):
        self.chat_calls = []
        self.embed_calls = 0
        self.embeddings = SimpleNamespace(create=self._create_embeddings)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    def _encode(self, text: str) -> list[float]:
        # 构造 16 维正交语义空间，使同类主题聚在一起、异类主题完全正交
        vec = np.zeros(16, dtype=np.float32)
        t = text.lower()
        if any(k in t for k in ("oauth", "credential", "agency", "client")):
            vec[0] = 1.0
            vec[1] = 0.2
        elif any(k in t for k in ("crash", "oom", "outage", "bug")):
            vec[4] = 1.0
            vec[5] = 0.1
        elif any(k in t for k in ("free", "theme", "color", "obsidian")):
            vec[8] = 1.0
            vec[9] = 0.1
        else:
            vec[12] = 1.0
        return (vec / np.linalg.norm(vec)).tolist()

    def _create_embeddings(self, model, input, dimensions=1024, encoding_format="float"):
        self.embed_calls += 1
        data = [SimpleNamespace(index=i, embedding=self._encode(txt)) for i, txt in enumerate(input)]
        return SimpleNamespace(data=data)

    def _create_chat(self, model, messages, response_format=None, temperature=0.1):
        sys_msg = messages[0]["content"]
        usr_msg = messages[1]["content"]
        self.chat_calls.append({"system": sys_msg, "user": usr_msg})

        # 1. Benchmark 拆解
        if "逆向降维竞争的商业拆解专家" in sys_msg:
            payload = {
                "benchmark_title": "n8n Agency OAuth Bridge",
                "monetization_model": "$49/月 B2B 订阅，面向自动化代理商",
                "current_ceiling_or_flaw": "仅支持手动粘贴 JSON，无法监听加密凭证过期",
                "asymmetric_alpha_hook": "离线解析 n8n 加密 SQLite 凭证库并自动续签 OAuth Token",
                "transferable_rule": "优先切入 B2B 代理商多客户凭证交接与静默过期运维痛点",
            }
        # 2. 反思 / 市场复盘
        elif "元学习反思架构师" in sys_msg or "复盘架构师" in sys_msg:
            if "MARKET_FAILED" in usr_msg:
                payload = {
                    "target_track": "commercial",
                    "root_cause_diagnosis": "误把免费极客社区的装饰性抱怨当成付费刚需",
                    "abstract_policy_rule": "免费开源主题美化类需求即使互动高也严禁高估付费意愿",
                    "noise_pattern_keyword": "theme color",
                    "golden_expectation": "REJECT",
                }
            elif "REVENUE_VERIFIED" in usr_msg:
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
        # 3. 轨道 A：商业评估
        elif "商业变现" in sys_msg:
            if "crash" in usr_msg.lower() or "oom" in usr_msg.lower():
                payload = {
                    "category_name": "客户端崩溃 Bug",
                    "is_valid_pain": True,
                    "is_vendor_bug_or_outage": True,
                    "payer_persona": "免费开源白嫖党",
                    "pain_summary": "原厂客户端 OOM 崩溃",
                    "willingness_to_pay_score": 2,
                    "estimated_price_point": "$0(等待官方修复)",
                    "payment_evidence": "无付费意愿",
                    "mvp_effort_days": 14,
                    "distribution_channel": "原帖/Issue精准回复截流",
                    "reachability_score": 6,
                    "first_100_users_playbook": "不建议冷启动",
                }
            elif "free" in usr_msg.lower() or "theme" in usr_msg.lower():
                # 当收到 MARKET_FAILURE 记忆时，模型学会降分淘汰
                learned_reject = "MARKET_FAILURE" in sys_msg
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
                    "distribution_channel": "原帖/Issue精准回复截流",
                    "reachability_score": 7,
                    "first_100_users_playbook": "论坛回帖",
                }
            else:
                payload = {
                    "category_name": "Agency 多客户 OAuth 凭据托管",
                    "is_valid_pain": True,
                    "is_vendor_bug_or_outage": False,
                    "payer_persona": "B2B企业/Agency交付方",
                    "pain_summary": "代理商管理数十个客户 OAuth 凭据，过期导致工作流静默中断并赔偿客户",
                    "willingness_to_pay_score": 9,
                    "estimated_price_point": "$49/月订阅",
                    "payment_evidence": "多家 Agency 雇佣专人每周手动巡检并愿购买第三方托管服务",
                    "mvp_effort_days": 5,
                    "distribution_channel": "原帖/Issue精准回复截流",
                    "reachability_score": 9,
                    "first_100_users_playbook": "在 n8n 论坛原帖下提供 14 天免费试用链接直接转化前 30 家 Agency",
                }
        # 4. 轨道 B：技术评估
        else:
            payload = {
                "penetration_layer": "本地存储解析(SQLite/LevelDB/加密库)",
                "moat_score": 8,
                "interface_stability_score": 8,
                "technical_architecture_hook": "本地读取加密凭据表并运行守护进程执行 OAuth Token 静默预刷新",
                "fragility_warning": "需随大版本检查加密密钥派生逻辑是否微调",
            }

        # 刻意包一层 ```json ... ``` 验证容错剥离逻辑
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"))]
        )


class TestClosedLoopArchitecture(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="market_radar_test_"))
        self.db_path = self.tmp_dir / "radar.db"
        self.plugins_dir = self.tmp_dir / "plugins"
        self.audit_log = self.tmp_dir / "evolution.jsonl"
        shutil.copytree(PLUGINS_DIR, self.plugins_dir)

        self.storage = RadarStorage(db_path=self.db_path)
        self.plugin_mgr = PluginManager(base_dir=self.plugins_dir, audit_log_path=self.audit_log)
        self.client = FakeOpenAIClient()
        self.cluster_engine = SemanticClusterEngine(self.storage, self.client)
        self.evaluator = OrthogonalEvaluator(self.storage, self.plugin_mgr, self.client)
        self.reflector = ReflectionEngine(self.storage, self.plugin_mgr, self.cluster_engine, self.client)

    def tearDown(self):
        self.storage.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_cli_flags_work_before_and_after_subcommand(self):
        parser = build_parser()
        a1 = parser.parse_args(["--comm-plugin", "indie_cashflow", "eval", "--ecosystem", "n8n"])
        a2 = parser.parse_args(["eval", "--ecosystem", "n8n", "--comm-plugin", "indie_cashflow", "--tech-plugin", "high_concurrency"])
        self.assertEqual(a1.comm_plugin, "indie_cashflow")
        self.assertEqual(a2.comm_plugin, "indie_cashflow")
        self.assertEqual(a2.tech_plugin, "high_concurrency")

    def test_velocity_score_prefers_recent_active_over_stale(self):
        now = datetime.now(timezone.utc)
        recent = [{"views": 800, "replies": 20, "likes": 10, "created_at": (now - timedelta(days=2)).isoformat()}]
        stale = [{"views": 800, "replies": 20, "likes": 10, "created_at": (now - timedelta(days=365)).isoformat()}]
        self.assertGreater(compute_velocity_score(recent, now), compute_velocity_score(stale, now) * 2)

    def test_full_l1_to_l5_positive_and_negative_feedback_loop(self):
        now_iso = datetime.now(timezone.utc).isoformat()
        # --- L1: 写入 3 类信号（1 个 B2B 刚需、1 个原厂 Bug、1 个伪付费主题需求） ---
        signals = [
            {
                "signal_id": "s_oauth_1", "source": "discourse", "ecosystem": "n8n",
                "title": "Agency multi-client OAuth credential expires silently",
                "content": "We manage 30 client workflows and lose billable hours when OAuth drops",
                "url": "https://community.n8n.io/t/1", "views": 3200, "replies": 45, "likes": 30, "created_at": now_iso,
            },
            {
                "signal_id": "s_oauth_2", "source": "discourse", "ecosystem": "n8n",
                "title": "How agencies hand off client OAuth credentials safely?",
                "content": "Client credential sharing is a huge agency pain point",
                "url": "https://community.n8n.io/t/2", "views": 2100, "replies": 28, "likes": 18, "created_at": now_iso,
            },
            {
                "signal_id": "s_bug_1", "source": "discourse", "ecosystem": "n8n",
                "title": "Desktop app crash with OOM after update",
                "content": "Latest update causes immediate crash and OOM outage",
                "url": "https://community.n8n.io/t/3", "views": 5000, "replies": 60, "likes": 10, "created_at": now_iso,
            },
            {
                "signal_id": "s_theme_1", "source": "discourse", "ecosystem": "n8n",
                "title": "Need free obsidian dark theme color customizer",
                "content": "Looking for a free theme color plugin",
                "url": "https://community.n8n.io/t/4", "views": 1800, "replies": 15, "likes": 12, "created_at": now_iso,
            },
        ]
        for s in signals:
            self.assertTrue(self.storage.upsert_signal(s))

        # --- L2: 聚类与向量缓存 ---
        clusters = self.cluster_engine.cluster_ecosystem("n8n")
        self.assertEqual(len(clusters), 3)
        embed_calls_first = self.client.embed_calls
        # 验证 raw_signals.cluster_id 已回填
        bound_cnt = self.storage.conn.execute("SELECT COUNT(*) FROM raw_signals WHERE cluster_id IS NOT NULL").fetchone()[0]
        self.assertEqual(bound_cnt, 4)

        by_key = {}
        for c in clusters:
            t = c["representative_title"].lower()
            if "oauth" in t:
                by_key["oauth"] = c
            elif "crash" in t:
                by_key["bug"] = c
            elif "theme" in t:
                by_key["theme"] = c
        self.assertEqual(set(by_key.keys()), {"oauth", "bug", "theme"})

        # --- L3: 双轨正交评估 ---
        ev_oauth = self.evaluator.evaluate_cluster(by_key["oauth"])
        ev_bug = self.evaluator.evaluate_cluster(by_key["bug"])
        ev_theme_before = self.evaluator.evaluate_cluster(by_key["theme"])

        self.assertEqual(ev_oauth["verdict_status"], "CANDIDATE_MVP")
        self.assertGreater(ev_oauth["final_score"], 40.0)
        self.assertEqual(ev_bug["verdict_status"], "DISCARD_VENDOR_BUG")
        self.assertEqual(ev_bug["final_score"], 0.0)
        # 初始时模型误判 theme 为 CANDIDATE_MVP
        self.assertEqual(ev_theme_before["verdict_status"], "CANDIDATE_MVP")

        # --- L4: 人工将 Bug 簇标为噪点，验证 L2 重跑静默拦截且零额外 Embedding API 调用 ---
        self.reflector.reflect_on_cluster(
            cluster_id=by_key["bug"]["cluster_id"],
            human_verdict="REJECT",
            human_reason="原厂崩溃 Bug，用户只等官方修",
            mark_as_noise=True,
        )
        # --- L5 (过程测试期): 点击 20、付款 0 且未标 --failed -> 必须是 TESTING 而非 REVENUE_VERIFIED ---
        tel_testing = self.storage.record_telemetry(
            cluster_id=by_key["oauth"]["cluster_id"],
            mvp_name="n8n-oauth-bridge",
            clicks=20, leads=3, paid_conversions=0, revenue_usd=0.0,
        )
        self.assertEqual(tel_testing["outcome"], "TESTING")
        self.assertEqual(self.storage.get_cluster(by_key["oauth"]["cluster_id"])["status"], "MVP_TESTING")

        # --- L5 (真实收款赢单 -> L4 自动正向反哺) ---
        tel_win = self.storage.record_telemetry(
            cluster_id=by_key["oauth"]["cluster_id"],
            mvp_name="n8n-oauth-bridge",
            clicks=120, leads=14, paid_conversions=3, revenue_usd=147.0,
            notes="3 家 Agency 直接付费",
        )
        self.assertEqual(tel_win["outcome"], "REVENUE_VERIFIED")
        win_fb = self.reflector.reflect_from_telemetry(tel_win)
        self.assertEqual(win_fb["outcome"], "REVENUE_VERIFIED")
        self.assertEqual(win_fb["market_weight"], 1.5)

        # --- L5 (真实市场 $0 失败 -> L4 自动负向反哺) ---
        tel_fail = self.storage.record_telemetry(
            cluster_id=by_key["theme"]["cluster_id"],
            mvp_name="theme-color-pro",
            clicks=95, leads=1, paid_conversions=0, revenue_usd=0.0,
            notes="大家只想要免费开源插件",
            conclude_failed=True,
        )
        self.assertEqual(tel_fail["outcome"], "MARKET_FAILED")
        fail_fb = self.reflector.reflect_from_telemetry(tel_fail)
        self.assertEqual(fail_fb["outcome"], "MARKET_FAILED")

        # --- 验证 L2 重跑：1) 缓存零新增 Embedding API；2) Bug 被噪点拦截；3) REVENUE_VERIFIED / MARKET_FAILED 状态与 ID 均受保护 ---
        # 刻意调高 s_oauth_2 浏览量超过 s_oauth_1，验证质心匹配保住原 cluster_id！
        self.storage.conn.execute("UPDATE raw_signals SET views = 9999 WHERE signal_id = 's_oauth_2'")
        self.storage.conn.commit()
        clusters_round2 = self.cluster_engine.cluster_ecosystem("n8n")
        self.assertEqual(self.client.embed_calls, embed_calls_first)
        self.assertEqual(len(clusters_round2), 2)  # Bug 簇已被 L2 噪点屏障直接过滤
        round2_ids = {c["cluster_id"] for c in clusters_round2}
        self.assertIn(by_key["oauth"]["cluster_id"], round2_ids)
        self.assertEqual(self.storage.get_cluster(by_key["oauth"]["cluster_id"])["status"], "REVENUE_VERIFIED")
        self.assertEqual(self.storage.get_cluster(by_key["theme"]["cluster_id"])["status"], "MARKET_FAILED")

        # --- 验证闭环生效 + 正交轨道隔离 + 黄金基准自动回归 ---
        golden_clusters = self.storage.list_clusters_for_eval("n8n", golden_only=True)
        self.assertEqual(len(golden_clusters), 2)
        self.client.chat_calls.clear()
        ev_map = {}
        for gc in golden_clusters:
            ev = self.evaluator.evaluate_cluster(gc)
            ev_map[gc["cluster_id"]] = ev
            self.assertTrue(ev["regression_pass"], f"Golden regression failed for {gc['cluster_id']}: {ev}")

        # 确认 theme 在吸收真实市场失败记忆后，从原先误判 CANDIDATE_MVP 转为 DISCARD_LOW_WTP
        self.assertEqual(ev_map[by_key["theme"]["cluster_id"]]["verdict_status"], "DISCARD_LOW_WTP")
        # 确认评估后受保护状态未被覆写为 EVALUATED
        self.assertEqual(self.storage.get_cluster(by_key["oauth"]["cluster_id"])["status"], "REVENUE_VERIFIED")
        self.assertEqual(self.storage.get_cluster(by_key["theme"]["cluster_id"])["status"], "MARKET_FAILED")

        # 确认正交隔离：theme 的 MARKET_FAILURE 是 commercial 轨道记忆，不应泄漏进 technical 轨道 System Prompt
        theme_tech_calls = [
            call for call in self.client.chat_calls
            if "技术架构壁垒" in call["user"] and "theme" in call["user"].lower()
        ]
        self.assertEqual(len(theme_tech_calls), 1)
        self.assertNotIn("MARKET_FAILURE", theme_tech_calls[0]["system"])

        # 确认相似规则强化去重（重复注入语义相似规则时 hit_count 递增而非堆叠）
        comm_before = self.plugin_mgr.load_plugin("commercial", "b2b_micro_saas")
        rules_count_before = len(comm_before["learned_reflections"])
        self.plugin_mgr.append_reflection_rule(
            "commercial",
            "b2b_micro_saas",
            "免费开源主题美化类需求即使互动再高也严禁高估付费意愿",
            "clu_dup_test",
        )
        comm_after = self.plugin_mgr.load_plugin("commercial", "b2b_micro_saas")
        self.assertEqual(len(comm_after["learned_reflections"]), rules_count_before)
        self.assertGreaterEqual(comm_after["learned_reflections"][0]["hit_count"], 2)

        # 确认 L4 Benchmark 同步落库 L1 raw_signals
        self.reflector.ingest_benchmark(
            ecosystem="n8n",
            title="n8n Agency OAuth Bridge",
            description="月入 $3k 的代理商工具",
            url="https://example.com/bench",
        )
        bench_cnt = self.storage.conn.execute(
            "SELECT COUNT(*) FROM raw_signals WHERE signal_type = 'BENCHMARK'"
        ).fetchone()[0]
        self.assertEqual(bench_cnt, 1)

        # 确认全局看板统计准确反映真实营收与胜败
        stats = self.storage.get_dashboard_stats()
        self.assertEqual(stats["telemetry"]["wins"], 1)
        self.assertEqual(stats["telemetry"]["failures"], 1)
        self.assertAlmostEqual(stats["telemetry"]["total_revenue_usd"], 147.0)


if __name__ == "__main__":
    unittest.main()
