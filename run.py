from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Set

from core.cluster.clusterer import SemanticClusterer
from core.collect.adapters import ADAPTER_REGISTRY, ENRICHER_REGISTRY, enrich_top_signals
from core.collect.screener import SignalScreener
from core.common.clients import DecisionBackend, HeuristicDecisionBackend, HttpClient, SystemOneClient
from core.common.config import (
    get_dashscope_api_key,
    get_decision_model,
    get_embedding_model,
    get_openai_client,
    get_systemone_url,
    get_triage_model,
    load_probes_config,
    load_sources_config,
)
from core.common.schema import SignalEvent, SignalType, SourceStatus, VerdictStatus
from core.evaluate.evaluator import OrthogonalEvaluator
from core.evaluate.plugins import PluginStore
from core.evolve.reflector import ReflectionService
from core.storage.repository import RadarRepository

SOURCE_META_KEYS = frozenset({
    "id",
    "adapter",
    "status",
    "enabled",
    "quarantine_reason",
    "revisit_when",
    "enrich_top_n",
    "max_replies",
})


# ==================== CLI 参数构建 ====================

def build_parser() -> argparse.ArgumentParser:
    """构建统一 CLI 参数解析器，支持 --comm-plugin / --tech-plugin 置于子命令前或后。"""
    plugin_flags = argparse.ArgumentParser(add_help=False)
    plugin_flags.add_argument("--comm-plugin", default=argparse.SUPPRESS, help="激活的商业分析插件名")
    plugin_flags.add_argument("--tech-plugin", default=argparse.SUPPRESS, help="激活的技术壁垒插件名")

    parser = argparse.ArgumentParser(description="Market Radar — 控制论自进化现金流机会发现框架")
    parser.add_argument("--comm-plugin", default="b2b_micro_saas", help="激活的商业分析插件名")
    parser.add_argument("--tech-plugin", default="reverse_engineering", help="激活的技术壁垒插件名")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="阶段 1：浅层抓列表 -> Decision Model 高置信分诊 -> 仅对高潜 PAIN 精准补抓正文与高赞回复",
    )
    ingest_parser.add_argument("--ecosystem", help="仅采集指定生态 (如 n8n)")
    ingest_parser.add_argument("--source-status", choices=["active", "quarantined", "all"], default="active")
    ingest_parser.add_argument("--include-quarantined", action="store_true", help="同时包含错误/暂缓源")
    ingest_parser.add_argument("--force-enrich", action="store_true", help="忽略本地已有正文，强制重新补抓")
    ingest_parser.add_argument("--skip-screen", action="store_true", help="仅抓取列表入库，跳过 Decision Model 分诊")
    ingest_parser.add_argument("--workers", type=int, default=3, help="决策分诊并发线程数 (默认 3，防 429 限流)")

    probe_parser = subparsers.add_parser(
        "probe",
        help="阶段 1（主动侦察）：按三层策略主动检索大平台（如小红书），自动分诊并补抓高潜正文与评论",
    )
    probe_parser.add_argument("--list", action="store_true", help="查看 config/probes.yaml 中的全部主动侦察方案")
    probe_parser.add_argument("--plan", default="xhs_cn_v1", help="主动侦察方案名 (默认 xhs_cn_v1)")
    probe_parser.add_argument("--layer", default="all", help="仅跑指定层 (如 layer1_paid_demand) 或 all")
    probe_parser.add_argument("--query", action="append", dest="custom_queries", help="临时指定检索词（可重复传入）")
    probe_parser.add_argument("--ecosystem", default="", help="覆盖默认生态名")
    probe_parser.add_argument("--limit", type=int, default=0, help="每个检索词返回条数上限（0=使用方案默认）")
    probe_parser.add_argument("--interval", type=float, default=-1.0, help="检索词间隔秒数（<0=使用方案默认）")
    probe_parser.add_argument("--enrich-top", type=int, default=-1, help="分诊后精准补抓条数（<0=使用方案默认）")
    probe_parser.add_argument("--force-enrich", action="store_true", help="忽略本地已有正文，强制重新补抓")
    probe_parser.add_argument("--skip-screen", action="store_true", help="仅抓取列表入库，跳过 Decision Model 分诊")
    probe_parser.add_argument("--heuristic-only", action="store_true", help="使用离线启发式兜底分诊")
    probe_parser.add_argument("--workers", type=int, default=3, help="决策分诊并发线程数")

    screen_parser = subparsers.add_parser("screen", help="对已有信号执行/重跑 Decision Model 高置信分诊")
    screen_parser.add_argument("--ecosystem", required=True)
    screen_parser.add_argument("--force", action="store_true", help="强制对生态下全部非标杆信号重新分诊")
    screen_parser.add_argument("--workers", type=int, default=3)
    screen_parser.add_argument("--heuristic-only", action="store_true", help="使用离线启发式兜底分诊")

    cluster_parser = subparsers.add_parser("cluster", help="阶段 2：纯净 PAIN 语义聚类、数学排序与旧簇归档")
    cluster_parser.add_argument("--ecosystem", required=True)
    cluster_parser.add_argument("--threshold", type=float, default=1.05)

    eval_parser = subparsers.add_parser("eval", parents=[plugin_flags], help="阶段 3：双轨正交深度评估与黄金回归")
    eval_parser.add_argument("--ecosystem", required=True)
    eval_parser.add_argument("--top", type=int, default=8)
    eval_parser.add_argument("--sort-by", choices=["priority", "commercial", "heat"], default="priority")
    eval_parser.add_argument("--cluster-id", action="append", dest="cluster_ids", help="指定评估特定 cluster_id")
    eval_parser.add_argument("--golden-only", action="store_true", help="仅重跑黄金回归基准集并校验通过率")

    reflect_parser = subparsers.add_parser("reflect", parents=[plugin_flags], help="阶段 4：人工纠偏触发元反思进化")
    reflect_parser.add_argument("--cluster-id", required=True)
    reflect_parser.add_argument("--verdict", choices=["REJECT", "APPROVE"], required=True)
    reflect_parser.add_argument("--reason", required=True)
    reflect_parser.add_argument("--noise", action="store_true", help="同时加入 L2 负样本噪点黑名单")

    benchmark_parser = subparsers.add_parser("benchmark", parents=[plugin_flags], help="阶段 4：投喂赚钱标杆拆解切入点")
    benchmark_parser.add_argument("--ecosystem", required=True)
    benchmark_parser.add_argument("--title", required=True)
    benchmark_parser.add_argument("--desc", required=True)
    benchmark_parser.add_argument("--url", default="")

    telemetry_parser = subparsers.add_parser("telemetry", parents=[plugin_flags], help="阶段 4：记录真实市场遥测与收款反哺")
    telemetry_parser.add_argument("--cluster-id", required=True)
    telemetry_parser.add_argument("--mvp-name", required=True)
    telemetry_parser.add_argument("--url", default="")
    telemetry_parser.add_argument("--clicks", type=int, default=0)
    telemetry_parser.add_argument("--leads", type=int, default=0)
    telemetry_parser.add_argument("--paid", type=int, default=0)
    telemetry_parser.add_argument("--revenue", type=float, default=0.0)
    telemetry_parser.add_argument("--notes", default="")
    telemetry_parser.add_argument("--failed", action="store_true", help="明确判定该 MVP 市场验证失败")
    telemetry_parser.add_argument("--auto-reflect", action="store_true", help="立即触发 L5->L4 高权重反哺进化")

    subparsers.add_parser("plugins", help="查看所有插件及半衰期有效权重")
    subparsers.add_parser("sources", help="查看 config/sources.yaml 活跃源与错误/暂缓源状态")
    subparsers.add_parser("status", help="查看全局信号、聚类、候选 MVP 与真实现金流看板")
    return parser


# ==================== 辅助构造与只读看板输出 ====================

def _build_decision_backend(heuristic_only: bool = False) -> DecisionBackend:
    if heuristic_only:
        return HeuristicDecisionBackend()
    return SystemOneClient(
        api_key=get_dashscope_api_key(),
        endpoint_url=get_systemone_url(),
        model=get_triage_model(),
    )


def _build_reflection_service(repository: RadarRepository, plugin_store: PluginStore) -> ReflectionService:
    openai_client = get_openai_client()
    clusterer = SemanticClusterer(repository, openai_client, get_embedding_model())
    return ReflectionService(repository, plugin_store, clusterer, openai_client, get_decision_model())


def handle_plugins(plugin_store: PluginStore) -> None:
    available = plugin_store.list_plugins()
    print(json.dumps(available, ensure_ascii=False, indent=2))
    for track, names in available.items():
        for plugin_name in names:
            plugin = plugin_store.load_plugin(track, plugin_name)
            print(f"\n[{track}/{plugin_name}] v{plugin.get('version', 1)} - {plugin.get('display_name')}")
            for rule in plugin.get("learned_reflections", []):
                weight = plugin_store.compute_effective_weight(rule)
                print(f"  - 公理(有效权重={weight}, 命中={rule.get('hit_count', 1)}): {rule['rule']}")
            for benchmark in plugin.get("success_benchmarks", []):
                weight = plugin_store.compute_effective_weight(benchmark)
                print(f"  - 标杆(有效权重={weight}): [{benchmark['benchmark']}] -> {benchmark['transferable_rule']}")


def handle_sources() -> None:
    all_sources = load_sources_config(statuses=None)
    labels = {
        SourceStatus.ACTIVE.value: "主力活跃源 (active)",
        SourceStatus.QUARANTINED.value: "错误/暂缓观察源 (quarantined)",
        SourceStatus.DISABLED.value: "已停用 (disabled)",
    }
    for status_key, label in labels.items():
        matched = [src for src in all_sources if src["status"].lower() == status_key]
        print(f"\n=== {label}: {len(matched)} ===")
        for source in matched:
            target = source.get("base_url") or source.get("repo") or ""
            print(
                f"  - [{source['id']}] 生态={source['ecosystem']} | 适配器={source['adapter']} | "
                f"目标={target} | 精准补抓Top={source.get('enrich_top_n', 0)}"
            )
            if source.get("quarantine_reason"):
                print(f"    暂缓原因: {source['quarantine_reason']}")
            if source.get("revisit_when"):
                print(f"    重启条件: {source['revisit_when']}")


def handle_status(repository: RadarRepository) -> None:
    print(json.dumps(repository.get_dashboard_stats(), ensure_ascii=False, indent=2))


def print_evaluation_report(
    ecosystem: str,
    commercial_plugin: str,
    technical_plugin: str,
    evaluations: List[Dict[str, Any]],
    failed: int,
) -> None:
    evaluations.sort(key=lambda item: float(item["final_score"]), reverse=True)
    print(
        f"\n[Evaluate] 生态={ecosystem} | 商业插件={commercial_plugin} | "
        f"技术插件={technical_plugin} | 成功={len(evaluations)} 跳过={failed}"
    )
    reg_total, reg_passed = 0, 0
    for evaluation in evaluations:
        comm = evaluation["commercial"]
        tech = evaluation["technical"]
        reg_tag = ""
        if evaluation.get("regression_pass") is not None:
            reg_total += 1
            reg_passed += int(bool(evaluation["regression_pass"]))
            reg_tag = f" | 回归={'PASS' if evaluation['regression_pass'] else 'FAIL'}(期望:{evaluation['expected_verdict']})"
        print(
            f"  * [{evaluation['verdict_status']}] 综合分={evaluation['final_score']} | "
            f"ID={evaluation['cluster_id']} | {comm['category_name']}{reg_tag}"
        )
        print(
            f"    商业: 付费={comm['willingness_to_pay_score']}/10 | 定价={comm.get('estimated_price_point', 'N/A')} | "
            f"MVP={comm.get('mvp_effort_days', '?')}天 | 触达={comm['reachability_score']}/10 | 官方Bug={comm['is_vendor_bug_or_outage']}"
        )
        print(
            f"    技术: 壁垒={tech['moat_score']}/10 | 稳定性={tech['interface_stability_score']}/10 | 层级={tech['penetration_layer']}"
        )
        if evaluation["verdict_status"] == VerdictStatus.CANDIDATE_MVP.value:
            if comm.get("payment_evidence"):
                print(f"    付钱证据: {comm['payment_evidence']}")
            print(f"    冷启动: {comm['first_100_users_playbook']}")
            print(f"    架构切入: {tech['technical_architecture_hook'][:160]}...")
    if reg_total > 0:
        print(f"\n[Golden Regression] 通过 {reg_passed}/{reg_total} ({reg_passed / reg_total * 100:.1f}%)")


# ==================== 四阶段核心命令处理器 ====================

def _enrich_screened_signals(
    repository: RadarRepository,
    ecosystem: str,
    source_budgets: Dict[str, int],
    max_replies: int,
    force_enrich: bool,
    signal_types: tuple[str, ...] = (SignalType.PAIN.value,),
) -> int:
    selected_rows: List[Dict[str, Any]] = []
    for signal_type in signal_types:
        selected_rows.extend(repository.list_signals_by_type(ecosystem, signal_type))
    selected_rows.sort(
        key=lambda row: (float(row.get("triage_score") or 0.0), int(row.get("replies") or 0), int(row.get("views") or 0)),
        reverse=True,
    )
    skip_ids: Set[str] = set() if force_enrich else repository.get_enriched_signal_ids(ecosystem)
    http_client = HttpClient(min_interval_sec=0.35)
    total_enriched = 0

    for source_name, budget in source_budgets.items():
        detail_fetcher = ENRICHER_REGISTRY.get(source_name)
        if not detail_fetcher or budget <= 0:
            continue
        source_events = [
            SignalEvent(
                signal_id=row["signal_id"],
                source=row["source"],
                ecosystem=row["ecosystem"],
                author_hint=row["author_hint"],
                title=row["title"],
                content=row["content"],
                url=row["url"],
                views=row["views"],
                replies=row["replies"],
                likes=row["likes"],
                created_at=row["created_at"],
                signal_type=row["signal_type"],
            )
            for row in selected_rows
            if row["source"] == source_name
        ]
        enriched = enrich_top_signals(
            events=source_events,
            detail_fetcher=detail_fetcher,
            http_client=http_client,
            top_n=budget,
            max_replies=max_replies,
            skip_ids=skip_ids,
            preserve_order=True,
        )
        for event in source_events:
            if event.signal_id not in skip_ids and len(event.content) >= 120:
                repository.update_signal_content(event.signal_id, event.content, event.author_hint)
        total_enriched += enriched
        print(f"  [Targeted Enrich] {ecosystem}/{source_name}: 精准补抓高潜正文+高赞评论 {enriched} 条")
    return total_enriched


def _enrich_screened_pain_signals(
    repository: RadarRepository,
    ecosystem: str,
    source_budgets: Dict[str, int],
    max_replies: int,
    force_enrich: bool,
) -> int:
    return _enrich_screened_signals(
        repository=repository,
        ecosystem=ecosystem,
        source_budgets=source_budgets,
        max_replies=max_replies,
        force_enrich=force_enrich,
        signal_types=(SignalType.PAIN.value,),
    )


def handle_ingest(args: argparse.Namespace, repository: RadarRepository) -> None:
    if args.include_quarantined or args.source_status == "all":
        target_statuses = (SourceStatus.ACTIVE.value, SourceStatus.QUARANTINED.value)
    elif args.source_status == SourceStatus.QUARANTINED.value:
        target_statuses = (SourceStatus.QUARANTINED.value,)
    else:
        target_statuses = (SourceStatus.ACTIVE.value,)

    all_sources = load_sources_config(statuses=None)
    skipped = [
        src for src in all_sources
        if src["status"].lower() == SourceStatus.QUARANTINED.value
        and SourceStatus.QUARANTINED.value not in target_statuses
        and (not args.ecosystem or src["ecosystem"].lower() == args.ecosystem.lower())
    ]
    if skipped:
        skipped_text = ", ".join(f"{src['id']}({src['ecosystem']})" for src in skipped)
        print(f"[Collect] 已按策略跳过错误/暂缓源: {skipped_text}")

    sources = load_sources_config(statuses=target_statuses)
    ecosystems_touched: Dict[str, Dict[str, int]] = {}
    max_replies = 3

    for source in sources:
        if args.ecosystem and source["ecosystem"].lower() != args.ecosystem.lower():
            continue
        adapter_fn = ADAPTER_REGISTRY.get(source["adapter"])
        if not adapter_fn:
            print(f"[Collect] 跳过未知适配器: {source['adapter']}")
            continue

        adapter_kwargs = {key: value for key, value in source.items() if key not in SOURCE_META_KEYS}
        events = adapter_fn(enrich_top_n=0, **adapter_kwargs)
        new_count = sum(1 for event in events if repository.upsert_signal(event.model_dump()))
        print(f"[Collect] [{source['id']}] {source['ecosystem']}: 拉取 {len(events)} 条，新增 {new_count} 条 (RAW)")

        eco_budgets = ecosystems_touched.setdefault(source["ecosystem"], {})
        eco_budgets[source["adapter"]] = max(eco_budgets.get(source["adapter"], 0), int(source.get("enrich_top_n", 20)))
        max_replies = max(max_replies, int(source.get("max_replies", 3)))

    if not ecosystems_touched:
        print(f"[Collect] 未找到匹配条件的信号源 (ecosystem={args.ecosystem})")
        return

    if not args.skip_screen:
        screener = SignalScreener(repository, _build_decision_backend())
        for ecosystem, budgets in ecosystems_touched.items():
            summary = screener.screen_ecosystem(ecosystem, force_rescreen=False, max_workers=args.workers)
            print(
                f"[Screen] {ecosystem}: 分诊 {summary['processed']} 条 | "
                f"分布={summary['counts']} | 均延迟={summary['avg_latency_ms']}ms"
            )
            _enrich_screened_pain_signals(repository, ecosystem, budgets, max_replies, args.force_enrich)


def _print_probe_plans(plans: Dict[str, Dict[str, Any]]) -> None:
    if not plans:
        print("[Probe] config/probes.yaml 中暂无主动侦察方案。")
        return
    for plan_name, plan in plans.items():
        print(
            f"\n=== [{plan_name}] {plan.get('display_name', '')} ===\n"
            f"  生态={plan.get('ecosystem')} | 适配器={plan.get('adapter')} | "
            f"推荐插件={plan.get('default_comm_plugin')} + {plan.get('default_tech_plugin')}"
        )
        for layer_key, layer_cfg in (plan.get("layers") or {}).items():
            queries = layer_cfg.get("queries") or []
            print(f"  - {layer_key} ({layer_cfg.get('label', layer_key)}, {len(queries)} 词): {layer_cfg.get('description', '')}")


def _print_probe_highlights(repository: RadarRepository, ecosystem: str) -> None:
    for signal_type, heading in (
        (SignalType.COMPETITOR_BENCHMARK.value, "L1/L2 竞品与收费标杆信号 (Top 5)"),
        (SignalType.BUDGET_DEMAND.value, "L1 明确预算/求定制信号 (Top 5)"),
        (SignalType.PAIN.value, "高潜痛点待聚类信号 (Top 5)"),
    ):
        items = repository.list_signals_by_type(ecosystem, signal_type, limit=5)
        if not items:
            continue
        print(f"\n  === {heading} ===")
        for item in items:
            print(
                f"    - [分诊分:{item['triage_score']}|赞:{item['likes']}|评:{item['replies']}] "
                f"@{item['author_hint'] or 'unknown'} | {item['title'][:64]}"
            )


def _resolve_probe_layers(plan: Dict[str, Any], args: argparse.Namespace) -> List[tuple[str, List[str]]]:
    if args.custom_queries:
        return [("custom", list(args.custom_queries))]
    layers = plan.get("layers") or {}
    if args.layer == "all":
        selected_layers = layers
    else:
        if args.layer not in layers:
            raise ValueError(f"方案 {args.plan} 不含层 {args.layer}，可选: {', '.join(layers.keys())}")
        selected_layers = {args.layer: layers[args.layer]}
    return [
        (str(layer_cfg.get("label") or layer_key), list(layer_cfg.get("queries") or []))
        for layer_key, layer_cfg in selected_layers.items()
    ]


def handle_probe(args: argparse.Namespace, repository: RadarRepository) -> None:
    plans = load_probes_config()
    if args.list:
        _print_probe_plans(plans)
        return
    plan = plans.get(args.plan)
    if not plan:
        raise ValueError(f"未找到主动侦察方案: {args.plan}（可先运行 run.py probe --list 查看）")

    ecosystem = args.ecosystem.strip() or str(plan.get("ecosystem", "xhs_cn"))
    adapter_name = str(plan.get("adapter", "xiaohongshu"))
    adapter_fn = ADAPTER_REGISTRY.get(adapter_name)
    if not adapter_fn:
        raise ValueError(f"未知主动侦察适配器: {adapter_name}")

    limit_per_query = args.limit if args.limit > 0 else int(plan.get("limit_per_query", 8))
    interval_sec = args.interval if args.interval >= 0 else float(plan.get("interval_sec", 12.0))
    enrich_budget = args.enrich_top if args.enrich_top >= 0 else int(plan.get("enrich_top_n", 20))
    max_replies = int(plan.get("max_replies", 8))

    total_fetched = 0
    for layer_label, queries in _resolve_probe_layers(plan, args):
        events = adapter_fn(
            ecosystem=ecosystem,
            queries=queries,
            layer_label=layer_label,
            limit_per_query=limit_per_query,
            interval_sec=interval_sec,
            enrich_top_n=0,
        )
        new_count = sum(1 for event in events if repository.upsert_signal(event.model_dump()))
        total_fetched += len(events)
        print(f"[Probe] [{args.plan}/{layer_label}] {ecosystem}: 拉取 {len(events)} 条，新增 {new_count} 条 (RAW)")

    if total_fetched == 0:
        print("[Probe] 本轮未拉取到新信号（请检查本地 Agent-Reach 登录态: agent-reach login xiaohongshu）。")
        return

    if not args.skip_screen:
        screener = SignalScreener(repository, _build_decision_backend(heuristic_only=args.heuristic_only))
        summary = screener.screen_ecosystem(ecosystem, force_rescreen=False, max_workers=args.workers)
        print(f"[Screen] {ecosystem}: 分诊 {summary['processed']} 条 | 分布={summary['counts']} | 均延迟={summary['avg_latency_ms']}ms")
        _enrich_screened_signals(
            repository=repository,
            ecosystem=ecosystem,
            source_budgets={adapter_name: enrich_budget},
            max_replies=max_replies,
            force_enrich=args.force_enrich,
            signal_types=(SignalType.PAIN.value, SignalType.COMPETITOR_BENCHMARK.value, SignalType.BUDGET_DEMAND.value),
        )
        _print_probe_highlights(repository, ecosystem)

    comm_plugin = plan.get("default_comm_plugin", "cn_cashflow")
    tech_plugin = plan.get("default_tech_plugin", "cn_local_moat")
    print(
        f"\n[Next] 下一步聚类与双轨盲测：\n"
        f"  python run.py cluster --ecosystem {ecosystem}\n"
        f"  python run.py eval --ecosystem {ecosystem} --top 8 --comm-plugin {comm_plugin} --tech-plugin {tech_plugin}"
    )


def handle_screen(args: argparse.Namespace, repository: RadarRepository) -> None:
    screener = SignalScreener(repository, _build_decision_backend(heuristic_only=args.heuristic_only))
    summary = screener.screen_ecosystem(args.ecosystem, force_rescreen=args.force, max_workers=args.workers)
    print(
        f"[Screen] 生态={args.ecosystem} | 处理={summary['processed']} 失败={summary['failed']} | "
        f"输入Token={summary['total_input_tokens']} | 均延迟={summary['avg_latency_ms']}ms"
    )
    print("  分类处置分布:", json.dumps(summary["counts"], ensure_ascii=False))
    for signal_type, heading in (
        (SignalType.COMPETITOR_BENCHMARK.value, "高置信竞品/收费试水线索 (Top 5)"),
        (SignalType.BUDGET_DEMAND.value, "高置信带预算/招聘信号 (Top 5)"),
        (SignalType.VENDOR_SIGNAL.value, "高置信官方 Bug/调研预警 (Top 5)"),
    ):
        items = repository.list_signals_by_type(args.ecosystem, signal_type, limit=5)
        if items:
            print(f"\n  === {heading} ===")
            for item in items:
                print(
                    f"    - [分诊分:{item['triage_score']}|置信:{item['triage_confidence']}] "
                    f"@{item['author_hint'] or 'unknown'} | {item['title'][:68]}"
                )


def handle_cluster(args: argparse.Namespace, repository: RadarRepository) -> None:
    clusterer = SemanticClusterer(repository, get_openai_client(), get_embedding_model())
    clusters = clusterer.cluster_ecosystem(args.ecosystem, distance_threshold=args.threshold)
    print(f"[Cluster] {args.ecosystem}: 生成 {len(clusters)} 个纯净 PAIN 簇（按商业优先级排序）")
    for cluster in clusters[:12]:
        print(
            f"  - {cluster['cluster_id']} [{cluster['status']}] | "
            f"优先:{cluster['priority_score']:.1f}(商:{cluster['commercial_score']:.1f}) | "
            f"帖:{cluster['topic_count']}(作者:{cluster['unique_authors']}) | "
            f"阅:{cluster['total_views']} | {cluster['representative_title'][:58]}"
        )


def handle_eval(args: argparse.Namespace, repository: RadarRepository, plugin_store: PluginStore) -> None:
    clusters = repository.list_clusters_for_eval(
        ecosystem=args.ecosystem,
        top_n=args.top,
        golden_only=args.golden_only,
        sort_by=args.sort_by,
        cluster_ids=args.cluster_ids,
    )
    if not clusters:
        print(f"[Evaluate] 生态={args.ecosystem} 暂无可评估簇。")
        return

    evaluator = OrthogonalEvaluator(repository, plugin_store, get_openai_client(), get_decision_model())
    evaluations: List[Dict[str, Any]] = []
    failed = 0
    for index, cluster in enumerate(clusters, 1):
        try:
            evaluation = evaluator.evaluate_cluster(cluster, args.comm_plugin, args.tech_plugin)
            evaluations.append(evaluation)
            print(
                f"  [进度 {index}/{len(clusters)}] {evaluation['cluster_id']} -> {evaluation['verdict_status']} "
                f"(综合分={evaluation['final_score']} | 付费={evaluation['commercial']['willingness_to_pay_score']} "
                f"| 壁垒={evaluation['technical']['moat_score']})"
            )
        except Exception as error:
            failed += 1
            print(f"  [进度 {index}/{len(clusters)}] 跳过 {cluster['cluster_id']}: {error}")

    print_evaluation_report(args.ecosystem, args.comm_plugin, args.tech_plugin, evaluations, failed)


def handle_reflect(args: argparse.Namespace, repository: RadarRepository, plugin_store: PluginStore) -> None:
    service = _build_reflection_service(repository, plugin_store)
    output = service.reflect_on_cluster(
        args.cluster_id, args.verdict, args.reason, args.comm_plugin, args.tech_plugin, args.noise
    )
    print("[Evolve:Reflect] 反思进化完成：")
    print(json.dumps(output, ensure_ascii=False, indent=2))


def handle_benchmark(args: argparse.Namespace, repository: RadarRepository, plugin_store: PluginStore) -> None:
    service = _build_reflection_service(repository, plugin_store)
    output = service.ingest_benchmark(
        args.ecosystem, args.title, args.desc, args.url, args.comm_plugin, args.tech_plugin
    )
    print("[Evolve:Benchmark] 赚钱标杆已落库并注入双轨锚点：")
    print(json.dumps(output, ensure_ascii=False, indent=2))


def handle_telemetry(args: argparse.Namespace, repository: RadarRepository, plugin_store: PluginStore) -> None:
    telemetry = repository.save_telemetry(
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
        f"[Evolve:Telemetry] 已记录 {args.mvp_name} ({args.cluster_id}) | "
        f"状态={telemetry['outcome']} | 点击={args.clicks} | 线索={args.leads} | 付费={args.paid} | 实收=${args.revenue}"
    )
    if args.auto_reflect and telemetry["outcome"] in ("REVENUE_VERIFIED", "MARKET_FAILED"):
        service = _build_reflection_service(repository, plugin_store)
        output = service.reflect_from_telemetry(telemetry, args.comm_plugin, args.tech_plugin)
        print("[Evolve:Auto-Reflect] 真实市场结果已反哺写入插件与高权记忆库：")
        print(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    args = build_parser().parse_args()
    plugin_store = PluginStore()

    with RadarRepository() as repository:
        if args.cmd == "plugins":
            handle_plugins(plugin_store)
        elif args.cmd == "sources":
            handle_sources()
        elif args.cmd == "status":
            handle_status(repository)
        elif args.cmd == "ingest":
            handle_ingest(args, repository)
        elif args.cmd == "probe":
            handle_probe(args, repository)
        elif args.cmd == "screen":
            handle_screen(args, repository)
        elif args.cmd == "cluster":
            handle_cluster(args, repository)
        elif args.cmd == "eval":
            handle_eval(args, repository, plugin_store)
        elif args.cmd == "reflect":
            handle_reflect(args, repository, plugin_store)
        elif args.cmd == "benchmark":
            handle_benchmark(args, repository, plugin_store)
        elif args.cmd == "telemetry":
            handle_telemetry(args, repository, plugin_store)


if __name__ == "__main__":
    main()
