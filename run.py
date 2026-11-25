import os
import json
import argparse
from dotenv import load_dotenv
from openai import OpenAI

from core.storage import RadarStorage, utc_now
from core.adapters import ADAPTER_REGISTRY
from core.cluster_engine import SemanticClusterEngine
from core.plugin_manager import PluginManager
from core.evaluator import OrthogonalEvaluator
from core.reflector import ReflectionEngine

load_dotenv("/work/test_progs/market_radar/.env")

DEFAULT_SOURCES = [
    {"adapter": "discourse", "ecosystem": "Cursor", "base_url": "https://forum.cursor.com", "pages": 3},
    {"adapter": "discourse", "ecosystem": "Obsidian", "base_url": "https://forum.obsidian.md", "pages": 3},
    {"adapter": "discourse", "ecosystem": "n8n", "base_url": "https://community.n8n.io", "pages": 3},
]


def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    )


def main():
    parser = argparse.ArgumentParser(description="Market Radar v2 — 控制论自进化市场机会发现框架")
    parser.add_argument("--comm-plugin", default="b2b_micro_saas", help="激活的商业分析插件名")
    parser.add_argument("--tech-plugin", default="reverse_engineering", help="激活的技术壁垒插件名")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. L1 采集入库
    p_ing = sub.add_parser("ingest", help="L1 采集信号并去重写入 SQLite")
    p_ing.add_argument("--ecosystem", help="仅采集指定生态 (如 n8n / Cursor)")

    # 2. L2 语义归因聚类
    p_clu = sub.add_parser("cluster", help="L2 执行向量缓存聚类与噪点屏蔽")
    p_clu.add_argument("--ecosystem", required=True)
    p_clu.add_argument("--threshold", type=float, default=1.05)

    # 3. L3 双轨正交评估
    p_ev = sub.add_parser("eval", help="L3 双轨可插拔正交评估")
    p_ev.add_argument("--ecosystem", required=True)
    p_ev.add_argument("--top", type=int, default=8)
    p_ev.add_argument("--golden-only", action="store_true", help="仅重跑 GOLDEN_CASE 黄金回归基准集")

    # 4. L4 反思纠偏反哺
    p_ref = sub.add_parser("reflect", help="L4 注入人工纠偏，触发元反思更新插件与记忆库")
    p_ref.add_argument("--cluster-id", required=True)
    p_ref.add_argument("--verdict", choices=["REJECT", "APPROVE"], required=True)
    p_ref.add_argument("--reason", required=True)
    p_ref.add_argument("--noise", action="store_true", help="同时将该簇中心加入 L2 负样本黑名单")

    # 5. L4 赚钱标杆投喂
    p_ben = sub.add_parser("benchmark", help="L4 投喂已验证赚钱标杆案例，拆解降维切入点")
    p_ben.add_argument("--ecosystem", required=True)
    p_ben.add_argument("--title", required=True)
    p_ben.add_argument("--desc", required=True)
    p_ben.add_argument("--url", default="")

    # 6. L5 市场遥测与资金闭环记录
    p_tel = sub.add_parser("telemetry", help="L5 记录 MVP 真实投放点击、线索与收款转化")
    p_tel.add_argument("--cluster-id", required=True)
    p_tel.add_argument("--mvp-name", required=True)
    p_tel.add_argument("--url", default="")
    p_tel.add_argument("--clicks", type=int, default=0)
    p_tel.add_argument("--leads", type=int, default=0)
    p_tel.add_argument("--paid", type=int, default=0)
    p_tel.add_argument("--revenue", type=float, default=0.0)
    p_tel.add_argument("--notes", default="")

    # 7. 查看插件与进化状态
    sub.add_parser("plugins", help="查看可用插件及有效权重衰减状态")

    args = parser.parse_args()
    storage = RadarStorage()
    plugin_mgr = PluginManager()

    if args.cmd == "plugins":
        avail = plugin_mgr.list_plugins()
        print(json.dumps(avail, ensure_ascii=False, indent=2))
        for track, names in avail.items():
            for n in names:
                p = plugin_mgr.load_plugin(track, n)
                print(f"\n[{track}/{n}] v{p.get('version', 1)} - {p.get('display_name')}")
                for r in p.get("learned_reflections", []):
                    w = plugin_mgr.compute_effective_weight(r)
                    print(f"  - 公理(有效权重={w}): {r['rule']}")
        return

    if args.cmd == "telemetry":
        storage.conn.execute("""
            INSERT INTO mvp_telemetry (cluster_id, mvp_name, target_url, clicks, leads, paid_conversions, revenue_usd, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (args.cluster_id, args.mvp_name, args.url, args.clicks, args.leads, args.paid, args.revenue, args.notes, utc_now()))
        storage.conn.execute("UPDATE clusters SET status = 'REVENUE_VERIFIED' WHERE cluster_id = ?", (args.cluster_id,))
        storage.conn.commit()
        print(f"[L5 Telemetry] 已记录 {args.mvp_name} ({args.cluster_id}) 市场遥测数据，收入=${args.revenue}")
        return

    client = get_client()
    emb_model = os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding")
    dec_model = os.getenv("DECISION_MODEL", "qwen3.8-max-0902")

    cluster_engine = SemanticClusterEngine(storage, client, emb_model)
    evaluator = OrthogonalEvaluator(storage, plugin_mgr, client, dec_model)
    reflector = ReflectionEngine(storage, plugin_mgr, cluster_engine, client, dec_model)

    if args.cmd == "ingest":
        for src in DEFAULT_SOURCES:
            if args.ecosystem and src["ecosystem"].lower() != args.ecosystem.lower():
                continue
            fn = ADAPTER_REGISTRY[src["adapter"]]
            kw = {k: v for k, v in src.items() if k != "adapter"}
            events = fn(**kw)
            new_cnt = sum(1 for e in events if storage.upsert_signal(e.model_dump()))
            print(f"[L1 Ingest] {src['ecosystem']}: 拉取 {len(events)} 条，新增入库 {new_cnt} 条")

    elif args.cmd == "cluster":
        clusters = cluster_engine.cluster_ecosystem(args.ecosystem, distance_threshold=args.threshold)
        print(f"[L2 Cluster] {args.ecosystem}: 生成 {len(clusters)} 个有效待评估簇")
        for c in clusters[:8]:
            print(f"  - {c['cluster_id']} | 帖:{c['topic_count']} | 阅:{c['total_views']} | 斜率:{c['velocity_score']} | {c['representative_title'][:70]}")

    elif args.cmd == "eval":
        if args.golden_only:
            rows = storage.conn.execute(
                "SELECT * FROM clusters WHERE ecosystem = ? AND status = 'GOLDEN_CASE'",
                (args.ecosystem,)
            ).fetchall()
        else:
            rows = storage.conn.execute(
                "SELECT * FROM clusters WHERE ecosystem = ? AND status != 'IGNORED_NOISE' ORDER BY heat_score DESC LIMIT ?",
                (args.ecosystem, args.top)
            ).fetchall()

        results = []
        for r in rows:
            c = dict(r)
            c["sample_topics"] = json.loads(c["sample_json"])
            ev = evaluator.evaluate_cluster(c, commercial_plugin=args.comm_plugin, technical_plugin=args.tech_plugin)
            results.append(ev)

        results.sort(key=lambda x: x["final_score"], reverse=True)
        print(f"\n[L3 Eval] 生态={args.ecosystem} | 商业插件={args.comm_plugin} | 技术插件={args.tech_plugin}")
        for ev in results:
            c = ev["commercial"]
            t = ev["technical"]
            print(f"  * [{ev['verdict_status']}] 综合分={ev['final_score']} | ID={ev['cluster_id']} | {c['category_name']}")
            print(f"    商业: 付费={c['willingness_to_pay_score']}/10 | 触达={c['reachability_score']}/10 ({c['distribution_channel']}) | 主体={c['payer_persona']} | 官方Bug={c['is_vendor_bug_or_outage']}")
            print(f"    技术: 壁垒={t['moat_score']}/10 | 稳定性={t['interface_stability_score']}/10 | 层级={t['penetration_layer']}")
            if ev["verdict_status"] == "CANDIDATE_MVP":
                print(f"    冷启动: {c['first_100_users_playbook']}")
                print(f"    架构切入: {t['technical_architecture_hook'][:160]}...")

    elif args.cmd == "reflect":
        out = reflector.reflect_on_cluster(
            cluster_id=args.cluster_id,
            human_verdict=args.verdict,
            human_reason=args.reason,
            commercial_plugin=args.comm_plugin,
            technical_plugin=args.tech_plugin,
            mark_as_noise=args.noise
        )
        print("[L4 Reflect] 反思进化完成，提炼公理已写入对应插件与语义记忆库：")
        print(json.dumps(out, ensure_ascii=False, indent=2))

    elif args.cmd == "benchmark":
        out = reflector.ingest_benchmark(
            ecosystem=args.ecosystem,
            title=args.title,
            description=args.desc,
            url=args.url,
            commercial_plugin=args.comm_plugin,
            technical_plugin=args.tech_plugin
        )
        print("[L4 Benchmark] 赚钱标杆已拆解并注入双轨插件锚点：")
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
