from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from core.common.decision_client import DecisionBackend
from core.common.schema import SignalType
from core.storage.repository import RadarRepository

# 高置信度门控阈值：低于该置信度的非 PAIN 分类一律保守留在 PAIN 池，杜绝低置信误杀真金矿
MIN_ROUTING_CONFIDENCE = 0.75
VENDOR_BUG_OVERRIDE_PROB = 0.85
HYPOTHETICAL_DEBATE_OVERRIDE_PROB = 0.85

SCREENING_QUESTIONS: Dict[str, Any] = {
    "signal_type": {
        "type": "choice",
        "instructions": "站在独立开发者挖掘商业微生意机会的视角，判断这条社区帖子属于哪一类信号？",
        "criteria": {
            SignalType.PAIN.value: "发帖人正在遭遇真实的工作流卡点、生产运维难题、客户交付摩擦或长期能力缺失",
            SignalType.COMPETITOR_BENCHMARK.value: "展示自己已开发的工具/插件/模板、发布付费早鸟页试探定价、或拆解现有商业竞品",
            SignalType.BUDGET_DEMAND.value: "招聘全职/兼职工程师、寻找外包承包商、合作分润，或直接悬赏付费请人搭建",
            SignalType.VENDOR_SIGNAL.value: "原厂软件自身升级导致的崩溃/回归报错/服务故障，或原厂官方团队发起的产品调研与公告",
            SignalType.NOISE.value: "纯假设性脑洞辩论（Imagine/Would you 场景）、新手基础安装/课程培训求助或无关灌水",
        },
    },
    "is_first_person_bleeding": {
        "type": "noul",
        "instructions": "发帖人（或高赞回复者）是否正在真实业务/客户生产环境中亲自承受实际损失或高频痛点（而非假设情景或引流帖）？",
    },
    "is_vendor_bug": {
        "type": "noul",
        "instructions": "这是否属于原厂产品自身的崩溃、报错、升级回归或官方必须免费修复的缺陷？",
    },
    "is_hypothetical_debate": {
        "type": "noul",
        "instructions": "这是否主要是假设性思维实验/架构观点辩论帖（如 Imagine.../Would you let...）而缺乏真实已发生的业务事故？",
    },
    "has_payment_signal": {
        "type": "noul",
        "instructions": "帖子或回复中是否出现明确的商业金钱流向信号（如定价试探、客户月费 Retainer、外包预算或企业营收损失）？",
    },
    "commercial_tier": {
        "type": "score",
        "instructions": "评估这条信号背后隐藏的独立微生意商业变现价值档位。",
        "criteria": [
            "几乎无商业价值（原厂 Bug、新手基础问答、纯水帖或假设性辩论）",
            "个人极客/爱好者便利需求（付费意愿弱，倾向免费开源方案）",
            "自由职业者或小团队工作流效率痛点（存在中等付费可能）",
            "B2B Agency/企业生产营收保护、客户交付或留存刚需（强付费意愿、高客单价）",
        ],
    },
}


def resolve_screening_decision(answers: Dict[str, Any]) -> Dict[str, Any]:
    """
    执行保守高置信门控分流：
    - 仅当 confidence >= MIN_ROUTING_CONFIDENCE 时才将信号移出 PAIN 池；
    - 极高概率原厂 Bug 或假设性脑洞辩论（>= 0.85）直接隔离；
    - 输出 0~100 的纯语义商业分诊分 triage_score。
    """
    type_answer = answers.get("signal_type", {})
    raw_choice = str(type_answer.get("choice", SignalType.PAIN.value))
    confidence = float(type_answer.get("confidence", 0.5))
    probabilities = type_answer.get("probabilities", {})

    bleeding_prob = float((answers.get("is_first_person_bleeding") or {}).get("noul", 0.5))
    bug_prob = float((answers.get("is_vendor_bug") or {}).get("noul", 0.0))
    debate_prob = float((answers.get("is_hypothetical_debate") or {}).get("noul", 0.0))
    payment_prob = float((answers.get("has_payment_signal") or {}).get("noul", 0.0))
    tier_score = float((answers.get("commercial_tier") or {}).get("score", 1.0))

    # 保守门控：非 PAIN 通道必须满足高置信门槛，否则保守留作 PAIN 防止静默漏杀
    if raw_choice != SignalType.PAIN.value and confidence < MIN_ROUTING_CONFIDENCE:
        final_type = SignalType.PAIN.value
    else:
        final_type = raw_choice

    # 极高确定性的原厂 Bug 或纯假设辩论强制隔离
    if final_type == SignalType.PAIN.value and bug_prob >= VENDOR_BUG_OVERRIDE_PROB:
        final_type = SignalType.VENDOR_SIGNAL.value
    elif final_type == SignalType.PAIN.value and debate_prob >= HYPOTHETICAL_DEBATE_OVERRIDE_PROB and bleeding_prob < 0.45:
        final_type = SignalType.NOISE.value

    base_tier = (tier_score / 3.0) * 50.0
    triage_score = round(
        max(
            0.0,
            min(
                100.0,
                base_tier + bleeding_prob * 25.0 + payment_prob * 25.0 - bug_prob * 35.0 - debate_prob * 20.0,
            ),
        ),
        2,
    )

    return {
        "signal_type": final_type,
        "raw_choice": raw_choice,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
        "is_first_person_bleeding": round(bleeding_prob, 4),
        "is_vendor_bug": round(bug_prob, 4),
        "is_hypothetical_debate": round(debate_prob, 4),
        "has_payment_signal": round(payment_prob, 4),
        "commercial_tier": round(tier_score, 4),
        "triage_score": triage_score,
    }


class SignalScreener:
    """阶段 1 内聚决策分诊器：并发调用 DecisionBackend 完成毫秒级粗筛与高置信分流。"""

    def __init__(
        self,
        repository: RadarRepository,
        backend: DecisionBackend,
        questions: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.repository = repository
        self.backend = backend
        self.questions = questions or SCREENING_QUESTIONS

    def _build_state(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ecosystem": signal.get("ecosystem", ""),
            "source": signal.get("source", ""),
            "author": signal.get("author_hint", ""),
            "views": signal.get("views", 0),
            "replies": signal.get("replies", 0),
            "likes": signal.get("likes", 0),
            "title": signal.get("title", ""),
            "content": (signal.get("content") or "")[:1400],
        }

    def screen_signal(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        response = self.backend.decide(self._build_state(signal), self.questions)
        decision = resolve_screening_decision(response.get("answers", {}))
        decision["latency_ms"] = float(response.get("latency_ms", 0.0))
        decision["input_tokens"] = int((response.get("usage") or {}).get("input_tokens", 0))
        return decision

    def screen_ecosystem(
        self,
        ecosystem: str,
        force_rescreen: bool = False,
        max_workers: int = 6,
    ) -> Dict[str, Any]:
        signals = self.repository.list_signals_for_screening(
            ecosystem=ecosystem,
            force_rescreen=force_rescreen,
        )
        if not signals:
            return {
                "ecosystem": ecosystem,
                "processed": 0,
                "failed": 0,
                "counts": {},
                "total_input_tokens": 0,
                "avg_latency_ms": 0.0,
            }

        counts: Dict[str, int] = {}
        failed = 0
        total_tokens = 0
        latencies: List[float] = []
        pending_writes: List[Tuple[str, Dict[str, Any]]] = []

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            future_map = {pool.submit(self.screen_signal, signal): signal for signal in signals}
            for future in as_completed(future_map):
                signal = future_map[future]
                try:
                    decision = future.result()
                    pending_writes.append((signal["signal_id"], decision))
                    signal_type = decision["signal_type"]
                    counts[signal_type] = counts.get(signal_type, 0) + 1
                    total_tokens += int(decision.get("input_tokens", 0))
                    latencies.append(float(decision.get("latency_ms", 0.0)))
                except Exception as error:
                    failed += 1
                    print(f"  [Screener] 跳过异常 {signal['signal_id']}: {error}")

        for signal_id, decision in pending_writes:
            self.repository.save_signal_screening(
                signal_id=signal_id,
                signal_type=decision["signal_type"],
                confidence=decision["confidence"],
                triage_score=decision["triage_score"],
                triage_data=decision,
            )

        return {
            "ecosystem": ecosystem,
            "processed": len(pending_writes),
            "failed": failed,
            "counts": counts,
            "total_input_tokens": total_tokens,
            "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        }
