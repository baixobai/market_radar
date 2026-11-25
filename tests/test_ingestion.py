import unittest
from datetime import datetime, timezone

from core.adapters import fetch_discourse, fetch_github_issues
from core.cluster_engine import compute_velocity_score, count_unique_authors
from core.config import load_sources_config
from core.fetch_utils import ThreadReply, clean_html_to_text, format_enriched_content


class FakeHttpClient:
    """按 URL 精确路由返回预设 JSON，验证零网络依赖的抓取与补抓管线"""

    def __init__(self, routes):
        self.routes = routes
        self.requested_urls = []

    def get_json(self, url, headers=None, params=None):
        self.requested_urls.append(url)
        return self.routes.get(url)


class TestIngestionAndSourceLifecycle(unittest.TestCase):
    def test_sources_quarantine_lifecycle(self):
        active = load_sources_config(statuses=("active",))
        quarantined = load_sources_config(statuses=("quarantined",))
        self.assertEqual({s["ecosystem"] for s in active}, {"n8n"})
        self.assertEqual({s["adapter"] for s in active}, {"discourse", "github_issues"})
        self.assertEqual({s["ecosystem"] for s in quarantined}, {"Cursor", "Obsidian"})
        for q in quarantined:
            self.assertTrue(q["quarantine_reason"])
            self.assertTrue(q["revisit_when"])

    def test_html_clean_and_reply_ranking(self):
        cleaned = clean_html_to_text("<p>We pay <b>$50/mo</b> &amp; still broken!</p><script>alert(1)</script>")
        self.assertEqual(cleaned, "We pay $50/mo & still broken!")

        formatted = format_enriched_content(
            body="<p>Main workflow credential expiration issue in production</p>",
            replies=[
                ThreadReply(author="low", likes=1, text="me too please fix this soon"),
                ThreadReply(author="top", likes=18, text="We run an agency with 40 clients and would gladly pay $49/mo for auto-refresh"),
                ThreadReply(author="tiny", likes=99, text="ok"),  # 过短无信息量应被过滤
            ],
            max_replies=2,
        )
        self.assertIn("[主帖正文]", formatted)
        self.assertIn("[高赞回复]", formatted)
        self.assertIn("[赞:18|@top]", formatted)
        self.assertNotIn("@tiny", formatted)
        self.assertLess(formatted.index("@top"), formatted.index("@low"))

    def test_discourse_selective_top_n_enrichment_and_skip(self):
        base = "https://community.n8n.io"
        routes = {
            f"{base}/top.json?period=monthly&page=0": {
                "users": [
                    {"id": 1, "username": "agency_owner"},
                    {"id": 2, "username": "beginner_user"},
                ],
                "topic_list": {
                    "topics": [
                        {"id": 101, "slug": "oauth-pain", "title": "OAuth expires", "views": 5000, "posts_count": 30, "like_count": 20, "posters": [{"user_id": 1}], "created_at": "2026-11-20T00:00:00Z"},
                        {"id": 102, "slug": "minor-q", "title": "Simple question", "views": 50, "posts_count": 1, "like_count": 0, "posters": [{"user_id": 2}], "created_at": "2026-11-20T00:00:00Z"},
                    ]
                }
            },
            f"{base}/t/101.json": {
                "post_stream": {
                    "posts": [
                        {"username": "agency_owner", "cooked": "<p>Our 25 clients lose Google OAuth tokens silently every week.</p>"},
                        {"username": "dev_a", "cooked": "<p>Same here, willing to pay for a reliable sidecar monitor!</p>", "actions_summary": [{"id": 2, "count": 12}]},
                        {"username": "dev_b", "cooked": "<p>Bump, also waiting for a production workaround.</p>", "actions_summary": [{"id": 2, "count": 2}]},
                    ]
                }
            },
        }
        client = FakeHttpClient(routes)
        events = fetch_discourse(
            ecosystem="n8n",
            base_url=base,
            pages=1,
            enrich_top_n=1,
            max_replies=2,
            http_client=client,
        )
        self.assertEqual(len(events), 2)
        # 仅高互动 101 被补抓，102 未触发详情请求
        self.assertIn(f"{base}/t/101.json", client.requested_urls)
        self.assertNotIn(f"{base}/t/102.json", client.requested_urls)

        ev101 = next(e for e in events if e.title == "OAuth expires")
        ev102 = next(e for e in events if e.title == "Simple question")
        self.assertEqual(ev101.author_hint, "agency_owner")
        self.assertEqual(ev102.author_hint, "beginner_user")
        self.assertIn("25 clients lose Google OAuth", ev101.content)
        self.assertIn("[赞:12|@dev_a]", ev101.content)

        # 传入 skip_enrich_ids 后不再重复抓取 101 详情
        client2 = FakeHttpClient(routes)
        fetch_discourse(
            ecosystem="n8n",
            base_url=base,
            pages=1,
            enrich_top_n=1,
            skip_enrich_ids={ev101.signal_id},
            http_client=client2,
        )
        self.assertNotIn(f"{base}/t/101.json", client2.requested_urls)

    def test_github_issues_enrichment_filters_prs_and_bots(self):
        repo = "n8n-io/n8n"
        routes = {
            "https://api.github.com/search/issues": {
                "total_count": 2,
                "items": [
                    {
                        "number": 9001,
                        "title": "Need webhook queue dead-letter replay",
                        "body": "Production webhooks get lost during Redis restart.",
                        "html_url": f"https://github.com/{repo}/issues/9001",
                        "comments": 42,
                        "reactions": {"total_count": 88},
                        "user": {"login": "ops_lead"},
                        "created_at": "2026-10-01T00:00:00Z",
                    },
                    {
                        "number": 9002,
                        "title": "PR should be ignored",
                        "pull_request": {"url": "..."},
                        "comments": 100,
                    },
                ],
            },
            f"https://api.github.com/repos/{repo}/issues/9001/comments": [
                {"user": {"login": "github-actions[bot]"}, "body": "Stale issue auto message", "reactions": {"total_count": 50}},
                {"user": {"login": "cto_real"}, "body": "We lost 300 paid orders due to silent webhook drops, would pay for an external replay gateway.", "reactions": {"total_count": 31}},
            ],
        }
        client = FakeHttpClient(routes)
        events = fetch_github_issues(
            ecosystem="n8n",
            repo=repo,
            per_page=10,
            enrich_top_n=5,
            max_replies=2,
            http_client=client,
        )
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertIn("Production webhooks get lost", ev.content)
        self.assertIn("[赞:31|@cto_real]", ev.content)
        self.assertNotIn("github-actions[bot]", ev.content)

    def test_unique_authors_prevents_single_author_inflation(self):
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        single_author_spam = [
            {"author_hint": "MarcusLoopSpec", "views": 200, "replies": 20, "likes": 10, "created_at": now_iso},
            {"author_hint": "MarcusLoopSpec", "views": 180, "replies": 18, "likes": 8, "created_at": now_iso},
            {"author_hint": "MarcusLoopSpec", "views": 150, "replies": 15, "likes": 5, "created_at": now_iso},
        ]
        multi_victim = [
            {"author_hint": "victim_1", "views": 200, "replies": 20, "likes": 10, "created_at": now_iso},
            {"author_hint": "victim_2", "views": 180, "replies": 18, "likes": 8, "created_at": now_iso},
            {"author_hint": "victim_3", "views": 150, "replies": 15, "likes": 5, "created_at": now_iso},
        ]
        self.assertEqual(count_unique_authors(single_author_spam), 1)
        self.assertEqual(count_unique_authors(multi_victim), 3)
        self.assertGreater(compute_velocity_score(multi_victim, now), compute_velocity_score(single_author_spam, now) * 2)


if __name__ == "__main__":
    unittest.main()
