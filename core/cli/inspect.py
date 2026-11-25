from __future__ import annotations

import json
from typing import Any, Dict, List

from core.common.config import load_sources_config
from core.common.schema import SourceStatus, VerdictStatus
from core.evaluate.plugins import PluginStore
from core.storage.repository import RadarRepository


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
