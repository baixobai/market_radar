# 小红书国内三层主动侦察实操手册（本地版 v1）

> 目标：利用**底层系统与合规逆向优势**，以小红书为国内第一站，走 **“付费求助/买单标杆 → 已卖竞品吐槽 → 商业人群底层卡点”** 三层主动侦察，72 小时内完成冷启动收款闭环。

---

## 1. 本地迁移与环境准备（macOS / Windows）

### 1.1 拉取项目并初始化 Python 环境
```bash
git clone <你的GitHub仓库地址> market_radar
cd market_radar

python3 -m venv .venv
# macOS / Linux:
.venv/bin/pip install -r requirements.txt
# Windows PowerShell:
# .venv\Scripts\pip install -r requirements.txt

cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
```

### 1.2 安装 Agent-Reach 并开启小红书通道
确保本地已安装 **Node.js 22+** 和 **`uv`**（没有 `uv` 可参考 `https://docs.astral.sh/uv/`）：

```bash
# 1. 从 GitHub Release 安装 Agent-Reach（注意：不要从 PyPI 装同名包）
uv tool install https://github.com/Panniantong/Agent-Reach/releases/latest/download/agent-reach.zip
agent-reach setup

# 2. 开启小红书通道（自动准备 OpenCLI + 专用 CloakBrowser）
agent-reach add xiaohongshu

# 3. 弹出专用浏览器窗口，用小号扫码登录一次（之后默认无头静默运行）
agent-reach login xiaohongshu

# 4. 验活测试（能返回 ok: true 和笔记列表即打通）
agent-reach xiaohongshu search "批量导出 工具" --limit 2
```

---

## 2. 第一版三层主动侦察工作流（脉冲采样）

所有侦察词表与节流参数集中在 [config/probes.yaml](../config/probes.yaml) 的 `xhs_cn_v1` 方案中，按“钱味浓度”分三层：

| 层级 | 配置键 | 核心目标 |
| :--- | :--- | :--- |
| **第一层** | `layer1_paid_demand` | 找已经掏钱求助、找人写脚本、或评论区密集问价/求链接的工具标杆 |
| **第二层** | `layer2_competitor_pain` | 找已经卖起来的商用软件/插件的吐槽与平替需求，用底层优势降维截胡 |
| **第三层** | `layer3_workflow_bottleneck` | 找电商/剪辑/设计/财税/外贸/本地办公人群在闭源客户端上的批量/导出/性能卡点 |

### 推荐执行节奏（逐层脉冲，避免一次刷太多触发风控）

```bash
# 查看三层侦察方案
.venv/bin/python -u run.py probe --list

# Step 1：先跑第一层（付费求助与买单标杆），拉取 -> 分诊 -> 精准补抓高潜正文+高赞评论
.venv/bin/python -u run.py probe --plan xhs_cn_v1 --layer layer1_paid_demand

# Step 2：跑第二层（已卖竞品吐槽与平替截胡）
.venv/bin/python -u run.py probe --plan xhs_cn_v1 --layer layer2_competitor_pain

# Step 3：跑第三层（商业人群底层卡点），或针对发现的宿主临时追查
.venv/bin/python -u run.py probe --plan xhs_cn_v1 --layer layer3_workflow_bottleneck
# 临时追查某个具体宿主软件（第二跳深挖）：
.venv/bin/python -u run.py probe --plan xhs_cn_v1 --query "剪映 草稿 批量导出 替代" --query "剪映 导出 崩溃" --limit 10

# Step 4：纯净语义聚类 + 国内双轨正交盲测（商业: cn_cashflow / 技术: cn_local_moat）
.venv/bin/python -u run.py cluster --ecosystem xhs_cn
.venv/bin/python -u run.py eval --ecosystem xhs_cn --top 8 \
  --comm-plugin cn_cashflow \
  --tech-plugin cn_local_moat
```

---

## 3. 按需图片补抓（只对 Top 高潜标的使用）

`agent-reach xiaohongshu read` 只拉纯文本，遇到**评论区钱味极强但正文很短、关键软件界面/报错/价格表全在图里**的笔记时，用底层 `opencli` 按需拉图到本地复核或喂给多模态模型：

```bash
opencli xiaohongshu download "<带xsec_token的笔记链接>" --output ./data/media/<cluster_id>
```

---

## 4. 闭环沉淀与 72 小时收款验证

- **发现引流号/假痛点/违规红线**：立刻 `reflect` 教系统避坑
  ```bash
  .venv/bin/python -u run.py reflect --cluster-id <cluster_id> --verdict REJECT \
    --reason "营销号引流帖，评论区没有独立真人问价" \
    --comm-plugin cn_cashflow --tech-plugin cn_local_moat --noise
  ```
- **发现已经卖爆但卡在体验天花板的竞品**：立刻走 `benchmark` 拆解降维切入点
  ```bash
  .venv/bin/python -u run.py benchmark --ecosystem xhs_cn \
    --title "<竞品工具名>" \
    --desc "<定价、痛点与评论区差评天花板>" \
    --comm-plugin cn_cashflow --tech-plugin cn_local_moat
  ```
- **跑出 1–2 个双高标的立刻停抓**：发 30 秒实操对比录屏回小红书测私信/首单，把结果写入 `telemetry --auto-reflect` 激活 1.5 倍市场真值反哺。
