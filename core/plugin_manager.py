import os
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
import yaml

from core.config import PLUGINS_DIR, DEFAULT_AUDIT_LOG_PATH


def _parse_iso(ts: Optional[str]) -> datetime:
    if not ts:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def _rule_ngrams(text: str) -> set[str]:
    cleaned = re.sub(r"[\s\W_]+", "", (text or "").lower())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def _is_similar_rule(a: str, b: str, threshold: float = 0.65) -> bool:
    if a.strip() == b.strip():
        return True
    na, nb = _rule_ngrams(a), _rule_ngrams(b)
    if not na or not nb:
        return False
    inter = len(na & nb)
    union = len(na | nb)
    return (inter / union) >= threshold


class PluginManager:
    """可插拔商业流派与技术壁垒插件管理器（内置半衰期衰减、相似规则命中强化与版本审计日志）"""

    def __init__(
        self,
        base_dir: str | Path = PLUGINS_DIR,
        audit_log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
        half_life_days: float = 45.0,
        prune_threshold: float = 0.25,
    ):
        self.base_dir = str(base_dir)
        self.audit_log_path = str(audit_log_path)
        self.half_life_days = half_life_days
        self.prune_threshold = prune_threshold
        os.makedirs(os.path.join(self.base_dir, "commercial"), exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "technical"), exist_ok=True)
        os.makedirs(os.path.dirname(self.audit_log_path), exist_ok=True)

    def _plugin_path(self, track: str, name: str) -> str:
        return os.path.join(self.base_dir, track, f"{name}.yaml")

    def list_plugins(self) -> Dict[str, List[str]]:
        res = {"commercial": [], "technical": []}
        for track in res:
            folder = os.path.join(self.base_dir, track)
            if os.path.isdir(folder):
                res[track] = sorted([f[:-5] for f in os.listdir(folder) if f.endswith(".yaml")])
        return res

    def compute_effective_weight(self, item: Dict[str, Any], now: Optional[datetime] = None) -> float:
        """半衰期衰减 × 命中强化公式：W_eff = W_base * 0.5^(dt / T_half) * (1 + 0.15 * ln(1 + hits))"""
        now = now or datetime.now(timezone.utc)
        base_w = float(item.get("base_weight", item.get("confidence", 1.0)))
        hits = int(item.get("hit_count", 0))
        last_dt = _parse_iso(item.get("last_active_at") or item.get("added_at"))
        age_days = max(0.0, (now - last_dt).total_seconds() / 86400.0)

        decay = math.pow(0.5, age_days / self.half_life_days)
        reinforce = 1.0 + 0.15 * math.log1p(hits)
        return round(base_w * decay * reinforce, 4)

    def load_plugin(self, track: str, name: str) -> Dict[str, Any]:
        path = self._plugin_path(track, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"未找到插件文件: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def save_plugin(
        self,
        track: str,
        name: str,
        data: Dict[str, Any],
        reason: str = "",
        delta: Optional[Dict[str, Any]] = None,
    ):
        path = self._plugin_path(track, name)
        old_version = data.get("version", 1)
        data["version"] = old_version + 1
        data["updated_at"] = datetime.now(timezone.utc).isoformat()

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

        log_entry = {
            "ts": data["updated_at"],
            "track": track,
            "plugin": name,
            "new_version": data["version"],
            "reason": reason,
            "rules_count": len(data.get("learned_reflections", [])),
            "benchmarks_count": len(data.get("success_benchmarks", [])),
        }
        if delta:
            log_entry["delta"] = delta
        with open(self.audit_log_path, "a", encoding="utf-8") as logf:
            logf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    def append_reflection_rule(
        self,
        track: str,
        name: str,
        rule: str,
        source_cluster: str,
        base_weight: float = 1.0,
        origin: str = "human_reflect",
    ):
        """注入反思公理：对语义近似规则执行命中强化而非重复堆砌，并按半衰期权重淘汰陈旧经验"""
        data = self.load_plugin(track, name)
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        rules: List[Dict[str, Any]] = data.setdefault("learned_reflections", [])

        for r in rules:
            if _is_similar_rule(r.get("rule", ""), rule):
                r["hit_count"] = int(r.get("hit_count", 0)) + 1
                r["base_weight"] = max(float(r.get("base_weight", 1.0)), base_weight)
                r["last_active_at"] = now_iso
                if origin == "market_telemetry":
                    r["origin"] = origin
                self.save_plugin(
                    track,
                    name,
                    data,
                    reason=f"Reinforce similar rule from {source_cluster} ({origin})",
                    delta={"reinforced_rule": r["rule"], "hit_count": r["hit_count"]},
                )
                return

        rules.append({
            "rule": rule,
            "source_cluster": source_cluster,
            "origin": origin,
            "base_weight": base_weight,
            "hit_count": 1,
            "added_at": now_iso,
            "last_active_at": now_iso,
        })

        active_rules = [r for r in rules if self.compute_effective_weight(r, now_dt) >= self.prune_threshold]
        active_rules.sort(key=lambda x: self.compute_effective_weight(x, now_dt), reverse=True)
        data["learned_reflections"] = active_rules[:15]
        self.save_plugin(
            track,
            name,
            data,
            reason=f"Reflection injected from {source_cluster} ({origin})",
            delta={"added_rule": rule, "base_weight": base_weight},
        )

    def append_benchmark_anchor(
        self,
        track: str,
        name: str,
        title: str,
        rule: str,
        base_weight: float = 1.1,
        origin: str = "external_benchmark",
    ):
        """注入成功赚钱标杆（外部标杆或自身真实收款 MVP），受半衰期衰减与相似去重强化管理"""
        data = self.load_plugin(track, name)
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        benches: List[Dict[str, Any]] = data.setdefault("success_benchmarks", [])

        for b in benches:
            if b.get("benchmark") == title or _is_similar_rule(b.get("transferable_rule", ""), rule):
                b["hit_count"] = int(b.get("hit_count", 0)) + 1
                b["base_weight"] = max(float(b.get("base_weight", 1.1)), base_weight)
                b["last_active_at"] = now_iso
                self.save_plugin(
                    track,
                    name,
                    data,
                    reason=f"Reinforce benchmark anchor: {title}",
                    delta={"reinforced_benchmark": b["benchmark"], "hit_count": b["hit_count"]},
                )
                return

        benches.append({
            "benchmark": title,
            "transferable_rule": rule,
            "origin": origin,
            "base_weight": base_weight,
            "hit_count": 1,
            "added_at": now_iso,
            "last_active_at": now_iso,
        })
        active_benches = [b for b in benches if self.compute_effective_weight(b, now_dt) >= self.prune_threshold]
        active_benches.sort(key=lambda x: self.compute_effective_weight(x, now_dt), reverse=True)
        data["success_benchmarks"] = active_benches[:10]
        self.save_plugin(
            track,
            name,
            data,
            reason=f"Benchmark anchor: {title} ({origin})",
            delta={"added_benchmark": title, "base_weight": base_weight},
        )

    def build_system_prompt(self, track: str, name: str, similar_memories: Optional[List[Dict[str, Any]]] = None) -> str:
        """动态编译插件人格 + 有效权重过滤后的反思宪法 + 轨道隔离的相似记忆锚点"""
        p = self.load_plugin(track, name)
        now_dt = datetime.now(timezone.utc)
        lines = [
            f"【激活策略插件】: {p.get('display_name', name)} (v{p.get('version', 1)})",
            f"【核心角色定位】: {p.get('persona_core', '')}",
            "\n【不可逾越的裁决红线 (Veto & Scoring Rules)】:",
        ]
        for idx, r in enumerate(p.get("core_rules", []), 1):
            lines.append(f"{idx}. {r}")

        reflections = [
            (r, self.compute_effective_weight(r, now_dt))
            for r in p.get("learned_reflections", [])
        ]
        reflections = [(r, w) for r, w in reflections if w >= self.prune_threshold]
        reflections.sort(key=lambda x: x[1], reverse=True)

        if reflections:
            lines.append("\n【历史反思进化公理 (按时效与命中权重排序，必须严格遵守)】:")
            for idx, (ref, w) in enumerate(reflections, 1):
                tag = "真实市场验资" if ref.get("origin") == "market_telemetry" else "人工纠偏"
                lines.append(f"R{idx}. [有效权重:{w:.2f}|{tag}] {ref['rule']} (来源:{ref.get('source_cluster', 'audit')})")

        benchmarks = [
            (b, self.compute_effective_weight(b, now_dt))
            for b in p.get("success_benchmarks", [])
        ]
        benchmarks = [(b, w) for b, w in benchmarks if w >= self.prune_threshold]
        benchmarks.sort(key=lambda x: x[1], reverse=True)

        if benchmarks:
            lines.append("\n【已验证商业标杆锚点 (市场真金白银验证过的成功模式)】:")
            for idx, (b, w) in enumerate(benchmarks, 1):
                tag = "自有收款验证" if b.get("origin") == "self_revenue" else "外部标杆"
                lines.append(f"B{idx}. [有效权重:{w:.2f}|{tag}] [{b['benchmark']}] -> {b['transferable_rule']}")

        if similar_memories:
            lines.append("\n【局部语义免疫提醒 (与当前评估对象高度相似的历史案例教训)】:")
            for m in similar_memories:
                lines.append(
                    f"- [{m['mem_type']}|权重:{float(m.get('confidence_weight', 1.0)):.1f}] "
                    f"历史案例: {m['summary']} | 终判经验: {m['lesson']}"
                )

        return "\n".join(lines)
