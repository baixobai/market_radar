import json
import hashlib
from typing import Dict, Any, Optional
import numpy as np
from openai import OpenAI
from core.schema import ReflectionOutput, BenchmarkAnalysis
from core.storage import RadarStorage
from core.plugin_manager import PluginManager
from core.cluster_engine import SemanticClusterEngine


class ReflectionEngine:
    """L4 自进化反思与标杆吸收器：负责把人工纠偏与赚钱标杆注入插件策略、向量记忆库与噪点屏障"""

    def __init__(
        self,
        storage: RadarStorage,
        plugin_mgr: PluginManager,
        cluster_engine: SemanticClusterEngine,
        client: OpenAI,
        decision_model: str = "qwen3.8-max-0902"
    ):
        self.storage = storage
        self.plugin_mgr = plugin_mgr
        self.cluster_engine = cluster_engine
        self.client = client
        self.decision_model = decision_model

    def reflect_on_cluster(
        self,
        cluster_id: str,
        human_verdict: str,
        human_reason: str,
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering",
        mark_as_noise: bool = False
    ) -> Dict[str, Any]:
        """对比系统原判与人工终判的偏差，生成全局公理 + 局部语义记忆 + 可选噪点屏蔽"""
        crow = self.storage.conn.execute("SELECT * FROM clusters WHERE cluster_id = ?", (cluster_id,)).fetchone()
        if not crow:
            raise ValueError(f"未找到 cluster_id={cluster_id}")
        cluster = dict(crow)

        erow = self.storage.conn.execute(
            "SELECT * FROM evaluations WHERE cluster_id = ? ORDER BY eval_id DESC LIMIT 1",
            (cluster_id,)
        ).fetchone()
        prev_eval = dict(erow) if erow else {}

        sys_prompt = (
            "你是 AI 决策系统的元学习反思架构师（Meta-Reflection Architect）。"
            "你的任务是对比【系统此前评估】与【人类专家终判】的认知偏差，提炼出一条跨软件通用的选品公理，用于升级系统策略。"
            "必须严格输出合法 JSON，字段: target_track ('commercial'|'technical'|'both'), "
            "root_cause_diagnosis (str), abstract_policy_rule (str), noise_pattern_keyword (str), "
            "golden_expectation ('REJECT'|'APPROVE')。"
        )
        user_prompt = (
            f"目标生态: {cluster['ecosystem']}\n"
            f"需求簇代表标题: {cluster['representative_title']}\n"
            f"样本内容: {cluster['sample_json'][:1200]}\n"
            f"系统此前打分与判断: {json.dumps(prev_eval, ensure_ascii=False)[:1200]}\n"
            f"人类专家终判: {human_verdict}\n"
            f"人类专家纠偏理由: {human_reason}"
        )

        resp = self.client.chat.completions.create(
            model=self.decision_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        ref_out = ReflectionOutput.model_validate_json(resp.choices[0].message.content)

        # 1. 注入全局插件 YAML 规则
        if ref_out.target_track in ("commercial", "both"):
            self.plugin_mgr.append_reflection_rule("commercial", commercial_plugin, ref_out.abstract_policy_rule, cluster_id)
        if ref_out.target_track in ("technical", "both"):
            self.plugin_mgr.append_reflection_rule("technical", technical_plugin, ref_out.abstract_policy_rule, cluster_id)

        # 2. 注入局部语义免疫向量库
        cvec = self.storage.get_embedding(cluster_id)
        mem_id = f"ref_{hashlib.sha256(f'{cluster_id}:{human_reason}'.encode()).hexdigest()[:12]}"
        mem_type = "REFLECTION_NEG" if human_verdict.upper() == "REJECT" else "REFLECTION_POS"
        self.storage.add_calibration_memory(
            mem_id=mem_id,
            mem_type=mem_type,
            ecosystem=cluster["ecosystem"],
            summary=f"[{cluster['ecosystem']}] {cluster['representative_title']}",
            lesson=f"专家终判={human_verdict}。根因: {ref_out.root_cause_diagnosis} | 公理: {ref_out.abstract_policy_rule}",
            vec=cvec
        )

        # 3. 若标记为纯噪点，同时写入 L2 前置负样本黑名单簇
        if mark_as_noise and cvec is not None:
            self.storage.save_embedding(f"noise_{cluster_id}", "NOISE", cvec)
            self.storage.conn.execute("UPDATE clusters SET status = 'IGNORED_NOISE' WHERE cluster_id = ?", (cluster_id,))
            self.storage.conn.commit()
        else:
            # 标记为黄金测试集样本，供后续回归验收
            self.storage.conn.execute("UPDATE clusters SET status = 'GOLDEN_CASE' WHERE cluster_id = ?", (cluster_id,))
            self.storage.conn.commit()

        return ref_out.model_dump()

    def ingest_benchmark(
        self,
        ecosystem: str,
        title: str,
        description: str,
        url: str = "",
        commercial_plugin: str = "b2b_micro_saas",
        technical_plugin: str = "reverse_engineering"
    ) -> Dict[str, Any]:
        """吸收正向赚钱标杆案例，拆解降维切入点并双轨注入插件锚点"""
        sys_prompt = (
            "你是专精于逆向降维竞争的商业拆解专家。用户提供了一个已被市场验证赚到钱的产品/工具标杆案例。"
            "请拆解其商业模式、现有方案依赖公开API或表层技术导致的体验天花板，以及我们用底层系统/逆向技术进行降维切入的机会。"
            "必须严格输出合法 JSON，字段: benchmark_title (str), monetization_model (str), "
            "current_ceiling_or_flaw (str), asymmetric_alpha_hook (str), transferable_rule (str)。"
        )
        user_prompt = f"生态: {ecosystem}\n标杆标题: {title}\n详情与观察: {description}\n参考链接: {url}"

        resp = self.client.chat.completions.create(
            model=self.decision_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.15
        )
        bench = BenchmarkAnalysis.model_validate_json(resp.choices[0].message.content)

        # 计算标杆语义向量并存入校准记忆库
        bid = f"bench_{hashlib.sha256(f'{ecosystem}:{title}'.encode()).hexdigest()[:12]}"
        vec = self.cluster_engine.embed_texts_cached([bid], [f"{title} | {description}"], item_type="BENCHMARK_ALPHA")[0]

        self.storage.add_calibration_memory(
            mem_id=bid,
            mem_type="BENCHMARK_ALPHA",
            ecosystem=ecosystem,
            summary=f"[成功标杆:{ecosystem}] {bench.benchmark_title} ({bench.monetization_model})",
            lesson=f"现有残疾点: {bench.current_ceiling_or_flaw} | 降维切入点: {bench.asymmetric_alpha_hook}",
            vec=vec
        )

        # 同时把可迁移选品公理注入当前激活的商业插件与技术插件
        self.plugin_mgr.append_benchmark_anchor("commercial", commercial_plugin, bench.benchmark_title, bench.transferable_rule)
        self.plugin_mgr.append_benchmark_anchor("technical", technical_plugin, bench.benchmark_title, bench.asymmetric_alpha_hook)

        return bench.model_dump()
