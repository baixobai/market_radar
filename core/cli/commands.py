from __future__ import annotations

import argparse
import json
from typing import Dict, List, Set

from core.cli.inspect import print_evaluation_report
from core.cluster.clusterer import SemanticClusterer
from core.collect.adapters import ADAPTER_REGISTRY, ENRICHER_REGISTRY
from core.collect.enricher import enrich_top_signals
from core.collect.screener import SignalScreener
from core.common.config import (
    get_dashscope_api_key,
    get_decision_model,
    get_embedding_model,
    get_openai_client,
    get_systemone_url,
    get_triage_model,
    load_sources_config,
)
from core.common.decision_client import DecisionBackend, HeuristicDecisionBackend, SystemOneClient
from core.common.http import HttpClient
from core.common.schema import SignalEvent, SignalType, SourceStatus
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


def _enrich_screened_pain_signals(
    repository: RadarRepository,
    ecosystem: str,
    source_budgets: Dict[str, int],
    max_replies: int,
    force_enrich: bool,
) -> int:
    """仅对经过决策分诊、按 triage_score 排序的高潜 PAIN 信号精准补抓正文与高赞回复。"""
    pain_rows = repository.list_signals_by_type(ecosystem, SignalType.PAIN.value)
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
            for row in pain_rows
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
        print(f"  [Targeted Enrich] {ecosystem}/{source_name}: 精准补抓高潜 PAIN 正文+高赞回复 {enriched} 条")
    return total_enriched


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
    evaluations: List[Dict[str, object]] = []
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
