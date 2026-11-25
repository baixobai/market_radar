import inspect
import json
import argparse

from core.config import (
    get_openai_client,
    get_embedding_model,
    get_decision_model,
    load_sources_config,
)
from core.storage import RadarStorage
from core.adapters import ADAPTER_REGISTRY
from core.cluster_engine import SemanticClusterEngine
from core.plugin_manager import PluginManager
from core.evaluator import OrthogonalEvaluator
from core.reflector import ReflectionEngine


def build_parser() -> argparse.ArgumentParser:
    # 共享子命令插件选项（SUPPRESS 避免覆盖顶层已传入的参数），确保子命令前后均可传参
    plugin_flags = argparse.ArgumentParser(add_help=False)
    plugin_flags.add_argument("--comm-plugin", default=argparse.SUPPRESS, help="激活的商业分析插件名 (默认 b2b_micro_saas)")
    plugin_flags.add_argument("--tech-plugin", default=argparse.SUPPRESS, help="激活的技术壁垒插件名 (默认 reverse_engineering)")

    parser = argparse.ArgumentParser(
        description="Market Radar v2 — 控制论自进化现金流机会发现框架",
    )
    parser.add_argument("--comm-plugin", default="b2b_micro_saas", help="激活的商业分析插件名 (默认 b2b_micro_saas)")
    parser.add_argument("--tech-plugin", default="reverse_engineering", help="激活的技术壁垒插件名 (默认 reverse_engineering)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. L1 采集入库
    p_ing = sub.add_parser("ingest", help="L1 按 sources.yaml 采集信号并去重写入 SQLite（默认跳过错误/暂缓源）")
    p_ing.add_argument("--ecosystem", help="仅采集指定生态 (如 n8n / Cursor)")
    p_ing.add_argument(
        "--source-status",
        choices=["active", "quarantined", "all"],
        default="active",
        help="选择要采集的信号源状态组：active(默认) | quarantined(仅重筛错误/暂缓源) | all(包含全部)",
    )
    p_ing.add_argument(
        "--include-quarantined",
        action="store_true",
        help="等价于同时包含 active + quarantined（策略变化后用于重筛暂缓源）",
    )
    p_ing.add_argument(
        "--force-enrich",
        action="store_true",
        help="忽略本地已有正文，强制重新深度补抓正文与高赞回复",
    )

    # 2. L2 语义归因聚类
    p_clu = sub.add_parser("cluster", help="L2 执行向量缓存聚类、动量计算与噪点屏蔽")
    p_clu.add_argument("--ecosystem", required=True)
    p_clu.add_argument("--threshold", type=float, default=1.05)

    # 3. L3 双轨正交评估
    p_ev = sub.add_parser("eval", parents=[plugin_flags], help="L3 双轨可插拔正交评估")
    p_ev.add_argument("--ecosystem", required=True)
    p_ev.add_argument("--top", type=int, default=8)
    p_ev.add_argument("--golden-only", action="store_true", help="仅重跑黄金回归基准集并校验通过率")

    # 4. L4 反思纠偏反哺
    p_ref = sub.add_parser("reflect", parents=[plugin_flags], help="L4 注入人工纠偏，触发元反思更新插件与记忆库")
    p_ref.add_argument("--cluster-id", required=True)
    p_ref.add_argument("--verdict", choices=["REJECT", "APPROVE"], required=True)
    p_ref.add_argument("--reason", required=True)
    p_ref.add_argument("--noise", action="store_true", help="同时将该簇中心加入 L2 负样本黑名单")

    # 5. L4 赚钱标杆投喂
    p_ben = sub.add_parser("benchmark", parents=[plugin_flags], help="L4 投喂已验证赚钱标杆案例，拆解降维切入点")
    p_ben.add_argument("--ecosystem", required=True)
    p_ben.add_argument("--title", required=True)
    p_ben.add_argument("--desc", required=True)
    p_ben.add_argument("--url", default="")

    # 6. L5 市场遥测与现金流闭环反哺
    p_tel = sub.add_parser("telemetry", parents=[plugin_flags], help="L5 记录 MVP 真实投放点击、线索、收款或失败结论")
    p_tel.add_argument("--cluster-id", required=True)
    p_tel.add_argument("--mvp-name", required=True)
    p_tel.add_argument("--url", default="")
    p_tel.add_argument("--clicks", type=int, default=0)
    p_tel.add_argument("--leads", type=int, default=0)
    p_tel.add_argument("--paid", type=int, default=0)
    p_tel.add_argument("--revenue", type=float, default=0.0)
    p_tel.add_argument("--notes", default="")
    p_tel.add_argument("--failed", action="store_true", help="明确判定该 MVP 市场验证失败（例如有流量无付费），标记 MARKET_FAILED")
    p_tel.add_argument("--auto-reflect", action="store_true", help="当产出收款或确认失败时，立即触发 L5->L4 自动反哺进化插件")

    # 7. 查看插件与进化状态
    sub.add_parser("plugins", help="查看可用插件及有效权重衰减状态")

    # 8. 查看全局运行状态与现金流看板
    sub.add_parser("status", help="查看信号、聚类、候选 MVP 与真实现金流遥测看板")

    # 9. 查看所有信号源及其隔离/暂缓状态
    sub.add_parser("sources", help="查看 sources.yaml 中 active / quarantined(错误暂缓源) / disabled 配置")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    plugin_mgr = PluginManager()

    with RadarStorage() as storage:
        if args.cmd == "plugins":
            avail = plugin_mgr.list_plugins()
            print(json.dumps(avail, ensure_ascii=False, indent=2))
            for track, names in avail.items():
                for n in names:
                    p = plugin_mgr.load_plugin(track, n)
                    print(f"\n[{track}/{n}] v{p.get('version', 1)} - {p.get('display_name')}")
                    for r in p.get("learned_reflections", []):
                        w = plugin_mgr.compute_effective_weight(r)
                        print(f"  - 公理(有效权重={w}, 命中={r.get('hit_count', 1)}): {r['rule']}")
                    for b in p.get("success_benchmarks", []):
                        w = plugin_mgr.compute_effective_weight(b)
                        print(f"  - 标杆(有效权重={w}): [{b['benchmark']}] -> {b['transferable_rule']}")
            return

        if args.cmd == "status":
            stats = storage.get_dashboard_stats()
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            return

        if args.cmd == "sources":
            all_sources = load_sources_config(statuses=None)
            for grp in ("active", "quarantined", "disabled"):
                items = [s for s in all_sources if s["status"].lower() == grp]
                label = {"active": "主力活跃源 (active)", "quarantined": "错误/暂缓观察源 (quarantined)", "disabled": "已停用 (disabled)"}[grp]
                print(f"\n=== {label}: {len(items)} ===")
                for s in items:
                    target = s.get("base_url") or s.get("repo") or ""
                    print(f"  - [{s['id']}] 生态={s['ecosystem']} | 适配器={s['adapter']} | 目标={target} | 深度补抓Top={s.get('enrich_top_n', 0)}")
                    if s.get("quarantine_reason"):
                        print(f"    暂缓原因: {s['quarantine_reason']}")
                    if s.get("revisit_when"):
                        print(f"    重启条件: {s['revisit_when']}")
            return

        if args.cmd == "ingest":
            if args.include_quarantined or args.source_status == "all":
                target_statuses = ("active", "quarantined")
            elif args.source_status == "quarantined":
                target_statuses = ("quarantined",)
            else:
                target_statuses = ("active",)

            all_sources = load_sources_config(statuses=None)
            skipped_quarantined = [
                s for s in all_sources
                if s["status"].lower() == "quarantined" and "quarantined" not in target_statuses
                and (not args.ecosystem or s["ecosystem"].lower() == args.ecosystem.lower())
            ]
            if skipped_quarantined:
                skipped_names = ", ".join(f"{s['id']}({s['ecosystem']})" for s in skipped_quarantined)
                print(f"[L1 Ingest] 已按策略跳过错误/暂缓源: {skipped_names}（如需重筛请加 --include-quarantined 或 --source-status quarantined）")

            sources = load_sources_config(statuses=target_statuses)
            meta_keys = {"id", "adapter", "status", "enabled", "quarantine_reason", "revisit_when"}
            matched = 0
            for src in sources:
                if args.ecosystem and src["ecosystem"].lower() != args.ecosystem.lower():
                    continue
                matched += 1
                adapter_name = src["adapter"]
                if adapter_name not in ADAPTER_REGISTRY:
                    print(f"[L1 Ingest] 跳过未知适配器: {adapter_name}")
                    continue
                fn = ADAPTER_REGISTRY[adapter_name]
                kw = {k: v for k, v in src.items() if k not in meta_keys}
                if not args.force_enrich and "skip_enrich_ids" in inspect.signature(fn).parameters:
                    kw["skip_enrich_ids"] = storage.get_enriched_signal_ids(src["ecosystem"])
                events = fn(**kw)
                new_cnt = sum(1 for e in events if storage.upsert_signal(e.model_dump()))
                print(f"[L1 Ingest] [{src['id']}] {src['ecosystem']} ({adapter_name}): 拉取 {len(events)} 条，新增入库 {new_cnt} 条")
            if matched == 0:
                print(f"[L1 Ingest] 未找到匹配条件的信号源 (ecosystem={args.ecosystem}, statuses={target_statuses})")
            return

        if args.cmd == "telemetry":
            tel = storage.record_telemetry(
                cluster_id=args.cluster_id,
                mvp_name=args.mvp_name,
                target_url=args.url,
                clicks=args.clicks,
                leads=args.leads,
                paid_conversions=args.paid,
                revenue_usd=args.revenue,
                notes=args.notes,
                conclude_failed=args.failed,
            )
            print(
                f"[L5 Telemetry] 已记录 {args.mvp_name} ({args.cluster_id}) | "
                f"状态={tel['outcome']} | 点击={args.clicks} | 线索={args.leads} | 付费={args.paid} | 实收=${args.revenue}"
            )
            if args.auto_reflect and tel["outcome"] in ("REVENUE_VERIFIED", "MARKET_FAILED"):
                client = get_openai_client()
                cluster_engine = SemanticClusterEngine(storage, client, get_embedding_model())
                reflector = ReflectionEngine(storage, plugin_mgr, cluster_engine, client, get_decision_model())
                out = reflector.reflect_from_telemetry(
                    tel,
                    commercial_plugin=args.comm_plugin,
                    technical_plugin=args.tech_plugin,
                )
                print("[L5 -> L4 Auto-Reflect] 真实市场结果已反哺写入插件与高权记忆库：")
                print(json.dumps(out, ensure_ascii=False, indent=2))
            return

        # 以下命令需要云端 Embedding / LLM 客户端
        client = get_openai_client()
        emb_model = get_embedding_model()
        dec_model = get_decision_model()

        cluster_engine = SemanticClusterEngine(storage, client, emb_model)
        evaluator = OrthogonalEvaluator(storage, plugin_mgr, client, dec_model)
        reflector = ReflectionEngine(storage, plugin_mgr, cluster_engine, client, dec_model)

        if args.cmd == "cluster":
            clusters = cluster_engine.cluster_ecosystem(args.ecosystem, distance_threshold=args.threshold)
            print(f"[L2 Cluster] {args.ecosystem}: 生成 {len(clusters)} 个有效待评估簇")
            for c in clusters[:10]:
                print(
                    f"  - {c['cluster_id']} [{c['status']}] | 帖:{c['topic_count']}(作者:{c.get('unique_authors', c['topic_count'])}) | "
                    f"阅:{c['total_views']} | 动量:{c['velocity_score']} | {c['representative_title'][:65]}"
                )

        elif args.cmd == "eval":
            clusters = storage.list_clusters_for_eval(
                ecosystem=args.ecosystem,
                top_n=args.top,
                golden_only=args.golden_only,
            )
            if not clusters:
                print(f"[L3 Eval] 生态={args.ecosystem} 暂无可评估簇（请先执行 ingest + cluster，或确认存在黄金基准样本）。")
                return

            results = []
            failures = 0
            total = len(clusters)
            for idx, c in enumerate(clusters, 1):
                try:
                    ev = evaluator.evaluate_cluster(
                        c,
                        commercial_plugin=args.comm_plugin,
                        technical_plugin=args.tech_plugin,
                    )
                    results.append(ev)
                    print(
                        f"  [进度 {idx}/{total}] {ev['cluster_id']} -> {ev['verdict_status']} "
                        f"(综合分={ev['final_score']} | 付费={ev['commercial']['willingness_to_pay_score']} | 壁垒={ev['technical']['moat_score']})"
                    )
                except Exception as e:
                    failures += 1
                    print(f"  [进度 {idx}/{total}] 评估跳过 {c['cluster_id']}: {e}")

            results.sort(key=lambda x: x["final_score"], reverse=True)
            print(
                f"\n[L3 Eval] 生态={args.ecosystem} | 商业插件={args.comm_plugin} | "
                f"技术插件={args.tech_plugin} | 成功={len(results)} 跳过={failures}"
            )
            reg_total = 0
            reg_passed = 0
            for ev in results:
                c = ev["commercial"]
                t = ev["technical"]
                reg_tag = ""
                if ev.get("regression_pass") is not None:
                    reg_total += 1
                    if ev["regression_pass"]:
                        reg_passed += 1
                    reg_tag = f" | 回归={'PASS' if ev['regression_pass'] else 'FAIL'}(期望:{ev['expected_verdict']})"
                print(
                    f"  * [{ev['verdict_status']}] 综合分={ev['final_score']} | ID={ev['cluster_id']} | "
                    f"{c['category_name']}{reg_tag}"
                )
                print(
                    f"    商业: 付费={c['willingness_to_pay_score']}/10 | 定价={c.get('estimated_price_point', 'N/A')} | "
                    f"MVP={c.get('mvp_effort_days', '?')}天 | 触达={c['reachability_score']}/10 ({c['distribution_channel']}) | "
                    f"主体={c['payer_persona']} | 官方Bug={c['is_vendor_bug_or_outage']}"
                )
                print(
                    f"    技术: 壁垒={t['moat_score']}/10 | 稳定性={t['interface_stability_score']}/10 | 层级={t['penetration_layer']}"
                )
                if ev["verdict_status"] == "CANDIDATE_MVP":
                    if c.get("payment_evidence"):
                        print(f"    付钱证据: {c['payment_evidence']}")
                    print(f"    冷启动: {c['first_100_users_playbook']}")
                    print(f"    架构切入: {t['technical_architecture_hook'][:160]}...")
            if reg_total > 0:
                print(f"\n[Golden Regression] 通过 {reg_passed}/{reg_total} ({reg_passed / reg_total * 100:.1f}%)")

        elif args.cmd == "reflect":
            out = reflector.reflect_on_cluster(
                cluster_id=args.cluster_id,
                human_verdict=args.verdict,
                human_reason=args.reason,
                commercial_plugin=args.comm_plugin,
                technical_plugin=args.tech_plugin,
                mark_as_noise=args.noise,
            )
            print("[L4 Reflect] 反思进化完成，提炼公理已写入对应插件与轨道隔离语义记忆库：")
            print(json.dumps(out, ensure_ascii=False, indent=2))

        elif args.cmd == "benchmark":
            out = reflector.ingest_benchmark(
                ecosystem=args.ecosystem,
                title=args.title,
                description=args.desc,
                url=args.url,
                commercial_plugin=args.comm_plugin,
                technical_plugin=args.tech_plugin,
            )
            print("[L4 Benchmark] 赚钱标杆已落库并拆解注入双轨插件锚点：")
            print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
