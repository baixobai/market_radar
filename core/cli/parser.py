from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """构建统一 CLI 参数解析器，支持 --comm-plugin / --tech-plugin 置于子命令前或后。"""
    plugin_flags = argparse.ArgumentParser(add_help=False)
    plugin_flags.add_argument(
        "--comm-plugin",
        default=argparse.SUPPRESS,
        help="激活的商业分析插件名 (默认 b2b_micro_saas)",
    )
    plugin_flags.add_argument(
        "--tech-plugin",
        default=argparse.SUPPRESS,
        help="激活的技术壁垒插件名 (默认 reverse_engineering)",
    )

    parser = argparse.ArgumentParser(description="Market Radar — 控制论自进化现金流机会发现框架")
    parser.add_argument("--comm-plugin", default="b2b_micro_saas", help="激活的商业分析插件名")
    parser.add_argument("--tech-plugin", default="reverse_engineering", help="激活的技术壁垒插件名")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="阶段 1：浅层抓列表 -> Decision Model 高置信分诊 -> 仅对高潜 PAIN 精准补抓正文与高赞回复",
    )
    ingest_parser.add_argument("--ecosystem", help="仅采集指定生态 (如 n8n)")
    ingest_parser.add_argument(
        "--source-status",
        choices=["active", "quarantined", "all"],
        default="active",
        help="选择信号源状态组：active(默认) | quarantined(重筛错误暂缓源) | all",
    )
    ingest_parser.add_argument("--include-quarantined", action="store_true", help="同时包含错误/暂缓源")
    ingest_parser.add_argument("--force-enrich", action="store_true", help="忽略本地已有正文，强制重新补抓")
    ingest_parser.add_argument("--skip-screen", action="store_true", help="仅抓取列表入库，跳过 Decision Model 分诊")
    ingest_parser.add_argument("--workers", type=int, default=3, help="决策分诊并发线程数 (默认 3，防 429 限流)")

    screen_parser = subparsers.add_parser(
        "screen",
        help="对已有信号执行/重跑 Decision Model 高置信分诊 (confidence >= 0.75)",
    )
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
