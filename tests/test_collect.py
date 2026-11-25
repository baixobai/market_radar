from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.cluster.metrics import (
    compute_commercial_score,
    compute_priority_score,
    compute_velocity,
    count_unique_authors,
)
from core.collect.adapters import fetch_discourse, fetch_github_issues
from core.collect.enricher import ThreadReply, format_enriched_content
from core.collect.screener import SignalScreener, resolve_screening_decision
from core.common.config import load_sources_config
from core.common.decision_client import HeuristicDecisionBackend
from core.common.http import clean_html_to_text
from core.common.schema import SignalType, SourceStatus
from core.storage.repository import RadarRepository


class FakeHttpClient:
    """按 URL 精确路由返回预设 JSON，零外网依赖验证抓取与补抓逻辑。"""

    def __init__(self, routes: dict[str, object]) -> None:
        self.routes = routes
        self.requested_urls: list[str] = []

    def get_json(self, url: str, headers=None, params=None):
        self.requested_urls.append(url)
        return self.routes.get(url)


class TestCollectAndMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="market_radar_collect_"))
        self.repository = RadarRepository(db_path=self.tmp_dir / "radar.db")

    def tearDown(self) -> None:
        self.repository.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sources_quarantine_lifecycle(self) -> None:
        active = load_sources_config(statuses=(SourceStatus.ACTIVE.value,))
        quarantined = load_sources_config(statuses=(SourceStatus.QUARANTINED.value,))
        self.assertEqual({src["ecosystem"] for src in active}, {"n8n"})
        self.assertEqual({src["adapter"] for src in active}, {"discourse", "github_issues"})
        self.assertEqual({src["ecosystem"] for src in quarantined}, {"Cursor", "Obsidian"})
        for entry in quarantined:
            self.assertTrue(entry["quarantine_reason"])
            self.assertTrue(entry["revisit_when"])

    def test_html_clean_and_reply_ranking(self) -> None:
        cleaned = clean_html_to_text("<p>We pay <b>$50/mo</b> &amp; broken!</p><script>x()</script>")
        self.assertEqual(cleaned, "We pay $50/mo & broken!")

        formatted = format_enriched_content(
            body="<p>Main workflow credential expiration issue</p>",
            replies=[
                ThreadReply(author="low", likes=1, text="me too please fix this soon"),
                ThreadReply(author="top", likes=18, text="We run an agency with 40 clients and gladly pay $49/mo"),
                ThreadReply(author="tiny", likes=99, text="ok"),
            ],
            max_replies=2,
        )
        self.assertIn("[主帖正文]", formatted)
        self.assertIn("[赞:18|@top]", formatted)
        self.assertNotIn("@tiny", formatted)
        self.assertLess(formatted.index("@top"), formatted.index("@low"))

    def test_discourse_and_github_adapters_emit_raw_and_enrich(self) -> None:
        base_url = "https://community.n8n.io"
        discourse_client = FakeHttpClient({
            f"{base_url}/top.json?period=monthly&page=0": {
                "users": [{"id": 1, "username": "agency_owner"}],
                "topic_list": {
                    "topics": [{
                        "id": 101,
                        "slug": "oauth-pain",
                        "title": "OAuth expires silently",
                        "views": 5000,
                        "posts_count": 30,
                        "like_count": 20,
                        "posters": [{"user_id": 1}],
                        "created_at": "2026-11-20T00:00:00Z",
                    }]
                },
            },
            f"{base_url}/t/101.json": {
                "post_stream": {
                    "posts": [
                        {"username": "agency_owner", "cooked": "<p>25 clients lose Google OAuth every week.</p>"},
                        {"username": "dev_a", "cooked": "<p>Same here, willing to pay for monitor!</p>", "actions_summary": [{"id": 2, "count": 12}]},
                    ]
                }
            },
        })
        discourse_events = fetch_discourse(
            ecosystem="n8n",
            base_url=base_url,
            pages=1,
            enrich_top_n=1,
            http_client=discourse_client,
        )
        self.assertEqual(len(discourse_events), 1)
        self.assertEqual(discourse_events[0].signal_type, SignalType.RAW.value)
        self.assertEqual(discourse_events[0].author_hint, "agency_owner")
        self.assertIn("[赞:12|@dev_a]", discourse_events[0].content)

        github_client = FakeHttpClient({
            "https://api.github.com/search/issues": {
                "items": [
                    {
                        "number": 9001,
                        "title": "Need dead-letter replay",
                        "body": "Production webhooks get lost during restart.",
                        "html_url": "https://github.com/n8n-io/n8n/issues/9001",
                        "comments": 42,
                        "reactions": {"total_count": 88},
                        "user": {"login": "ops_lead"},
                        "created_at": "2026-10-01T00:00:00Z",
                    },
                    {"number": 9002, "title": "PR ignored", "pull_request": {"url": "..."}},
                ]
            },
            "https://api.github.com/repos/n8n-io/n8n/issues/9001/comments": [
                {"user": {"login": "github-actions[bot]"}, "body": "Stale bot message", "reactions": {"total_count": 50}},
                {"user": {"login": "cto_real"}, "body": "Lost 300 paid orders, would pay for replay gateway.", "reactions": {"total_count": 31}},
            ],
        })
        github_events = fetch_github_issues(
            ecosystem="n8n",
            repo="n8n-io/n8n",
            per_page=10,
            enrich_top_n=5,
            http_client=github_client,
        )
        self.assertEqual(len(github_events), 1)
        self.assertEqual(github_events[0].signal_type, SignalType.RAW.value)
        self.assertIn("[赞:31|@cto_real]", github_events[0].content)
        self.assertNotIn("github-actions[bot]", github_events[0].content)

    def test_conservative_confidence_guardrail_prevents_silent_false_negatives(self) -> None:
        # 低置信度 (0.19) 误判为 VENDOR_SIGNAL -> 必须保守留在 PAIN 防漏杀
        low_conf = resolve_screening_decision({
            "signal_type": {"choice": SignalType.VENDOR_SIGNAL.value, "confidence": 0.19},
            "is_first_person_bleeding": {"noul": 0.6},
            "is_vendor_bug": {"noul": 0.25},
            "is_hypothetical_debate": {"noul": 0.1},
            "has_payment_signal": {"noul": 0.4},
            "commercial_tier": {"score": 2.0},
        })
        self.assertEqual(low_conf["signal_type"], SignalType.PAIN.value)

        # 高概率假设性脑洞辩论 (>=0.85 且无真实流血) -> 隔离为 NOISE
        hypothetical = resolve_screening_decision({
            "signal_type": {"choice": SignalType.PAIN.value, "confidence": 0.60},
            "is_first_person_bleeding": {"noul": 0.20},
            "is_vendor_bug": {"noul": 0.05},
            "is_hypothetical_debate": {"noul": 0.90},
            "has_payment_signal": {"noul": 0.05},
            "commercial_tier": {"score": 0.6},
        })
        self.assertEqual(hypothetical["signal_type"], SignalType.NOISE.value)

    def test_screener_routes_raw_signals_and_is_incremental(self) -> None:
        raw_signals = [
            {"signal_id": "s1", "source": "discourse", "ecosystem": "n8n", "title": "Agency clients lose silent workflows", "content": "retainer client monitoring"},
            {"signal_id": "s2", "source": "discourse", "ecosystem": "n8n", "title": "Would you pay $29/mo? Early access", "content": "I built early access page"},
            {"signal_id": "s3", "source": "discourse", "ecosystem": "n8n", "title": "[HIRING] n8n engineer $2000/mo", "content": "looking to hire contractor"},
            {"signal_id": "s4", "source": "github_issues", "ecosystem": "n8n", "title": "Connection rejected after update", "content": "regression crash"},
            {"signal_id": "s5", "source": "discourse", "ecosystem": "n8n", "title": "Would you let AI fix production?", "content": "Imagine going on vacation"},
        ]
        for signal in raw_signals:
            self.repository.upsert_signal(signal)

        screener = SignalScreener(self.repository, HeuristicDecisionBackend())
        first_run = screener.screen_ecosystem("n8n", max_workers=2)
        self.assertEqual(first_run["processed"], 5)
        self.assertEqual(first_run["counts"].get(SignalType.PAIN.value), 1)
        self.assertEqual(first_run["counts"].get(SignalType.BUDGET_DEMAND.value), 1)
        self.assertEqual(first_run["counts"].get(SignalType.VENDOR_SIGNAL.value), 1)

        second_run = screener.screen_ecosystem("n8n", force_rescreen=False)
        self.assertEqual(second_run["processed"], 0)

    def test_pure_math_metrics_prefer_recent_multi_author_high_triage_signals(self) -> None:
        now = datetime.now(timezone.utc)
        recent = [{"author_hint": "a1", "views": 300, "replies": 25, "likes": 15, "triage_score": 82.0, "created_at": (now - timedelta(days=2)).isoformat()}]
        stale = [{"author_hint": "a1", "views": 300, "replies": 25, "likes": 15, "triage_score": 25.0, "created_at": (now - timedelta(days=365)).isoformat()}]
        self.assertGreater(compute_velocity(recent, now), compute_velocity(stale, now) * 2)

        single_author = [
            {"author_hint": "spammer", "views": 200, "replies": 20, "likes": 5, "created_at": now.isoformat()},
            {"author_hint": "spammer", "views": 180, "replies": 18, "likes": 4, "created_at": now.isoformat()},
        ]
        multi_author = [
            {"author_hint": "victim_1", "views": 200, "replies": 20, "likes": 5, "created_at": now.isoformat()},
            {"author_hint": "victim_2", "views": 180, "replies": 18, "likes": 4, "created_at": now.isoformat()},
        ]
        self.assertEqual(count_unique_authors(single_author), 1)
        self.assertEqual(count_unique_authors(multi_author), 2)
        self.assertGreater(compute_velocity(multi_author, now), compute_velocity(single_author, now))

        high_comm = compute_commercial_score(recent, unique_authors=2)
        low_comm = compute_commercial_score(stale, unique_authors=2)
        self.assertGreater(high_comm, low_comm * 2)
        self.assertGreater(compute_priority_score(high_comm, 500.0, 80.0), compute_priority_score(low_comm, 1200.0, 80.0))


if __name__ == "__main__":
    unittest.main()
