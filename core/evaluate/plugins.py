from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from core.common.config import DEFAULT_AUDIT_LOG_PATH, PLUGINS_DIR
from core.common.schema import PluginTrack

DEFAULT_HALF_LIFE_DAYS = 45.0
DEFAULT_PRUNE_THRESHOLD = 0.25
RULE_SIMILARITY_THRESHOLD = 0.65
MAX_REFLECTION_RULES = 15
MAX_BENCHMARK_ANCHORS = 10


def _parse_iso_timestamp(timestamp: Optional[str]) -> datetime:
    if not timestamp:
        return datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def _extract_bigrams(text: str) -> Set[str]:
    normalized = re.sub(r"[\s\W_]+", "", (text or "").lower())
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    return {normalized[index:index + 2] for index in range(len(normalized) - 1)}


def is_similar_rule(rule_a: str, rule_b: str, threshold: float = RULE_SIMILARITY_THRESHOLD) -> bool:
    if rule_a.strip() == rule_b.strip():
        return True
    bigrams_a = _extract_bigrams(rule_a)
    bigrams_b = _extract_bigrams(rule_b)
    if not bigrams_a or not bigrams_b:
        return False
    return (len(bigrams_a & bigrams_b) / len(bigrams_a | bigrams_b)) >= threshold


class PluginStore:
    """可插拔商业流派与技术壁垒插件存储（半衰期衰减、相似规则强化与审计日志）。"""

    def __init__(
        self,
        base_dir: str | Path = PLUGINS_DIR,
        audit_log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
        half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
        prune_threshold: float = DEFAULT_PRUNE_THRESHOLD,
    ) -> None:
        self.base_dir = str(base_dir)
        self.audit_log_path = str(audit_log_path)
        self.half_life_days = half_life_days
        self.prune_threshold = prune_threshold
        os.makedirs(os.path.join(self.base_dir, PluginTrack.COMMERCIAL.value), exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, PluginTrack.TECHNICAL.value), exist_ok=True)
        os.makedirs(os.path.dirname(self.audit_log_path), exist_ok=True)

    def _build_plugin_path(self, track: str, name: str) -> str:
        return os.path.join(self.base_dir, track, f"{name}.yaml")

    def list_plugins(self) -> Dict[str, List[str]]:
        available: Dict[str, List[str]] = {
            PluginTrack.COMMERCIAL.value: [],
            PluginTrack.TECHNICAL.value: [],
        }
        for track in available:
            folder = os.path.join(self.base_dir, track)
            if os.path.isdir(folder):
                available[track] = sorted(
                    filename[:-5] for filename in os.listdir(folder) if filename.endswith(".yaml")
                )
        return available

    def compute_effective_weight(
        self,
        item: Dict[str, Any],
        now: Optional[datetime] = None,
    ) -> float:
        """半衰期衰减 × 命中强化公式：W_eff = W_base * 0.5^(dt / T_half) * (1 + 0.15 * ln(1 + hits))。"""
        current_time = now or datetime.now(timezone.utc)
        base_weight = float(item.get("base_weight", item.get("confidence", 1.0)))
        hit_count = int(item.get("hit_count", 0))
        last_active = _parse_iso_timestamp(item.get("last_active_at") or item.get("added_at"))
        age_days = max(0.0, (current_time - last_active).total_seconds() / 86400.0)

        decay = math.pow(0.5, age_days / self.half_life_days)
        reinforce = 1.0 + 0.15 * math.log1p(hit_count)
        return round(base_weight * decay * reinforce, 4)

    def load_plugin(self, track: str, name: str) -> Dict[str, Any]:
        plugin_path = self._build_plugin_path(track, name)
        if not os.path.exists(plugin_path):
            raise FileNotFoundError(f"未找到插件文件: {plugin_path}")
        with open(plugin_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def save_plugin(
        self,
        track: str,
        name: str,
        plugin_data: Dict[str, Any],
        reason: str = "",
        delta: Optional[Dict[str, Any]] = None,
    ) -> None:
        plugin_path = self._build_plugin_path(track, name)
        plugin_data["version"] = int(plugin_data.get("version", 1)) + 1
        plugin_data["updated_at"] = datetime.now(timezone.utc).isoformat()

        with open(plugin_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(plugin_data, handle, allow_unicode=True, sort_keys=False)

        audit_entry: Dict[str, Any] = {
            "ts": plugin_data["updated_at"],
            "track": track,
            "plugin": name,
            "new_version": plugin_data["version"],
            "reason": reason,
            "rules_count": len(plugin_data.get("learned_reflections", [])),
            "benchmarks_count": len(plugin_data.get("success_benchmarks", [])),
        }
        if delta:
            audit_entry["delta"] = delta
        with open(self.audit_log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")

    def append_reflection_rule(
        self,
        track: str,
        name: str,
        rule_text: str,
        source_cluster: str,
        base_weight: float = 1.0,
        origin: str = "human_reflect",
    ) -> None:
        """注入反思公理：对近似规则执行命中强化去重，并淘汰低于阈值的陈旧规则。"""
        plugin_data = self.load_plugin(track, name)
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        rules: List[Dict[str, Any]] = plugin_data.setdefault("learned_reflections", [])

        for existing_rule in rules:
            if is_similar_rule(str(existing_rule.get("rule", "")), rule_text):
                existing_rule["hit_count"] = int(existing_rule.get("hit_count", 0)) + 1
                existing_rule["base_weight"] = max(float(existing_rule.get("base_weight", 1.0)), base_weight)
                existing_rule["last_active_at"] = now_iso
                if origin == "market_telemetry":
                    existing_rule["origin"] = origin
                self.save_plugin(
                    track,
                    name,
                    plugin_data,
                    reason=f"Reinforce similar rule from {source_cluster} ({origin})",
                    delta={"reinforced_rule": existing_rule["rule"], "hit_count": existing_rule["hit_count"]},
                )
                return

        rules.append({
            "rule": rule_text,
            "source_cluster": source_cluster,
            "origin": origin,
            "base_weight": base_weight,
            "hit_count": 1,
            "added_at": now_iso,
            "last_active_at": now_iso,
        })
        active_rules = [
            rule for rule in rules if self.compute_effective_weight(rule, now) >= self.prune_threshold
        ]
        active_rules.sort(key=lambda item: self.compute_effective_weight(item, now), reverse=True)
        plugin_data["learned_reflections"] = active_rules[:MAX_REFLECTION_RULES]
        self.save_plugin(
            track,
            name,
            plugin_data,
            reason=f"Reflection injected from {source_cluster} ({origin})",
            delta={"added_rule": rule_text, "base_weight": base_weight},
        )

    def append_benchmark_anchor(
        self,
        track: str,
        name: str,
        title: str,
        rule_text: str,
        base_weight: float = 1.1,
        origin: str = "external_benchmark",
    ) -> None:
        """注入成功赚钱标杆锚点（外部案例或自有真实收款 MVP），受半衰期与去重强化管理。"""
        plugin_data = self.load_plugin(track, name)
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        benchmarks: List[Dict[str, Any]] = plugin_data.setdefault("success_benchmarks", [])

        for existing in benchmarks:
            if existing.get("benchmark") == title or is_similar_rule(str(existing.get("transferable_rule", "")), rule_text):
                existing["hit_count"] = int(existing.get("hit_count", 0)) + 1
                existing["base_weight"] = max(float(existing.get("base_weight", 1.1)), base_weight)
                existing["last_active_at"] = now_iso
                self.save_plugin(
                    track,
                    name,
                    plugin_data,
                    reason=f"Reinforce benchmark anchor: {title}",
                    delta={"reinforced_benchmark": existing["benchmark"], "hit_count": existing["hit_count"]},
                )
                return

        benchmarks.append({
            "benchmark": title,
            "transferable_rule": rule_text,
            "origin": origin,
            "base_weight": base_weight,
            "hit_count": 1,
            "added_at": now_iso,
            "last_active_at": now_iso,
        })
        active_benchmarks = [
            item for item in benchmarks if self.compute_effective_weight(item, now) >= self.prune_threshold
        ]
        active_benchmarks.sort(key=lambda item: self.compute_effective_weight(item, now), reverse=True)
        plugin_data["success_benchmarks"] = active_benchmarks[:MAX_BENCHMARK_ANCHORS]
        self.save_plugin(
            track,
            name,
            plugin_data,
            reason=f"Benchmark anchor: {title} ({origin})",
            delta={"added_benchmark": title, "base_weight": base_weight},
        )

    def _rank_active_entries(
        self,
        entries: List[Dict[str, Any]],
        now: datetime,
    ) -> List[Tuple[Dict[str, Any], float]]:
        weighted = [(entry, self.compute_effective_weight(entry, now)) for entry in entries]
        filtered = [(entry, weight) for entry, weight in weighted if weight >= self.prune_threshold]
        filtered.sort(key=lambda pair: pair[1], reverse=True)
        return filtered

    def build_system_prompt(
        self,
        track: str,
        name: str,
        similar_memories: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """动态编译插件人格、反思公理、赚钱标杆与轨道隔离的局部记忆。"""
        plugin = self.load_plugin(track, name)
        now = datetime.now(timezone.utc)
        lines = [
            f"【激活策略插件】: {plugin.get('display_name', name)} (v{plugin.get('version', 1)})",
            f"【核心角色定位】: {plugin.get('persona_core', '')}",
            "\n【不可逾越的裁决红线 (Veto & Scoring Rules)】:",
        ]
        for index, rule_text in enumerate(plugin.get("core_rules", []), 1):
            lines.append(f"{index}. {rule_text}")

        reflections = self._rank_active_entries(plugin.get("learned_reflections", []), now)
        if reflections:
            lines.append("\n【历史反思进化公理 (按时效与命中权重排序，必须严格遵守)】:")
            for index, (reflection, weight) in enumerate(reflections, 1):
                tag = "真实市场验资" if reflection.get("origin") == "market_telemetry" else "人工纠偏"
                lines.append(
                    f"R{index}. [有效权重:{weight:.2f}|{tag}] {reflection['rule']} "
                    f"(来源:{reflection.get('source_cluster', 'audit')})"
                )

        benchmarks = self._rank_active_entries(plugin.get("success_benchmarks", []), now)
        if benchmarks:
            lines.append("\n【已验证商业标杆锚点 (市场真金白银验证过的成功模式)】:")
            for index, (benchmark, weight) in enumerate(benchmarks, 1):
                tag = "自有收款验证" if benchmark.get("origin") == "self_revenue" else "外部标杆"
                lines.append(
                    f"B{index}. [有效权重:{weight:.2f}|{tag}] [{benchmark['benchmark']}] -> {benchmark['transferable_rule']}"
                )

        if similar_memories:
            lines.append("\n【局部语义免疫提醒 (与当前评估对象高度相似的历史案例教训)】:")
            for memory in similar_memories:
                lines.append(
                    f"- [{memory['mem_type']}|权重:{float(memory.get('confidence_weight', 1.0)):.1f}] "
                    f"历史案例: {memory['summary']} | 终判经验: {memory['lesson']}"
                )
        return "\n".join(lines)
