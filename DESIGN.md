# Pain Memory — 自进化阻塞记忆系统 v3

## 一句话

每轮工具调用后自动嵌入当前状态 → 余弦匹配已验证痛点 → 命中则注入行为规则到下一轮思考 → 未命中的显式异常由独立 LLM 判景 → 新规则写入后参与后续匹配。

## 核心原则

1. **痛觉是行为，不是信息。** 注入的是可执行的行为规则，不是"提醒文本"
2. **检测在每轮循环。** PostToolUse 每轮触发，不是只在用户输入时
3. **独立 API，零主 session token。** embed/cosine/LLM 全走外部接口
4. **记忆必须是验证过的。** 种子记忆是人工验证，新规则由独立 LLM 判景后写入
5. **预过滤优先。** exit code + stderr 快速筛，减少无效匹配
6. **三层同时运转。** Layer 2/3 从第一条记忆起就在监听

---

## 三层自进化架构

```
                         ┌──────────────────────────┐
                         │     Agent React 循环       │
                         │  思考 → 调工具 → 返回      │
                         └──────────┬───────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
              UserPromptSubmit              PostToolUse
                    │                               │
                    ▼                               ▼
        ┌───────────────────┐           ┌───────────────────┐
        │  pain_retriever   │           │  pain_detector     │
        │  (任务入口检索)     │           │  (每轮检测 + 注入)  │
        └───────┬───────────┘           └───────┬───────────┘
                │                               │
                │ embed(user_prompt)            │ 1. parse tool result
                │       ↓                       │ 2. pre-filter (exit≠0/stderr)
                │ cosine 匹配                    │ 3. embed(tool+result)
                │ (记忆 + 原则)                   │ 4. cosine 匹配已验证规则
                │       ↓                       │       ↓
                │ sim > 0.70?                   │ sim > 0.70?
                │ ├ Yes → 注入上下文              │ ├ Yes → 注入行为规则
                │ └ No  → 静默                   │ └ No  →
                │                               │   显式异常?
                │                               │   ├ Yes → LLM judge
                │                               │   │  ├ 真问题 → 写新规则
                │                               │   │  └ 非问题 → 丢弃
                │                               │   └ No  → 静默
                │                               │
                │                               ▼
                │                        ┌──────────────┐
                │                        │ pattern_grower│ (Layer 2)
                │                        │  后触发       │
                │                        └──────┬───────┘
                │                               │
                │                    同语义区密度 > 3?
                │                     ├ Yes → 生成 guard 规则
                │                     └ No  → 空转
                │                               │
                │                               ▼
                │                        ┌──────────────┐
                │                        │principle_miner│ (Layer 3)
                │                        │  后触发       │
                │                        └──────┬───────┘
                │                               │
                │                    新规则 → 共性根因?
                │                     ├ Yes → 提炼/更新原则
                │                     └ No  → 空转
                │                               │
                └───────────────┬───────────────┘
                                │
                       原则嵌入喂回索引
                       (principle_index.npz)
```

**关键循环不变：** 原则喂回检索。Layer 3 产出的原则参与检索，权重 ×2。

---

## 数据结构

### chains.json — 行为规则（记忆链）

```json
{
  "next_id": 11,
  "chains": {
    "chain_seed_001": {
      "id": "chain_seed_001",
      "created": "2026-06-18T00:00:00",
      "last_seen": "2026-06-18T00:00:00",
      "type": "memory",
      "pattern_type": "empty_result",
      "severity": "P1",
      "tags": ["Stage2", "empty", "crash"],
      "events": [{
        "timestamp": "2026-06-18T00:00:00",
        "summary": "WHAT — 问题是什么",
        "workaround": "HOW — 已验证的解法",
        "result": "verified|speculative|confirmed",
        "context_snapshot": "WHY — 根因"
      }],
      "event_count": 1,
      "source_file": "pipeline/stage2_assets.py"
    }
  }
}
```

字段职责：
- `summary` + `workaround` + `context_snapshot` → embed 用作文本，参与 cosine 匹配
- `result` = "verified" 表示人工验证过，"speculative" 表示 LLM 判景写入但未验证
- `source_file` = "pain_detector_llm" 表示由独立 LLM 判景创建

### index.npz — 记忆向量索引

```
embeddings:  float32[N x 768]
chain_ids:   str[N]
```

用每个链的 `tags + summary + context_snapshot + workaround` embed。

### principles.json + principle_index.npz — 原则库

不变。Layer 3 管理。

---

## 文件结构

```
~/.claude/tools/pain-memory/
├── DESIGN.md              # 本文件
├── SKILL.md               # Skill 定义
├── layer1/
│   ├── embedder.py        # BAAI/bge-base-zh-v1.5 (768d) + fallbacks
│   ├── pain_detector.py   # PostToolUse hook → 检测+注入 (v3 NEW)
│   ├── pain_retriever.py  # UserPromptSubmit hook → 检索注入
│   ├── pain_writer.py     # [DEPRECATED] v1 写入器，不再被 hook 调用
│   ├── pain_log.py        # Activity log 查看器
│   └── logger.py          # 共享活动日志
├── layer2/
│   └── pattern_grower.py  # 聚类 → 生长 guard 规则
├── layer3/
│   └── principle_miner.py # 根因归类 → 提炼原则
├── memory/
│   ├── chains.json        # 行为规则（仅验证过的记忆）
│   ├── index.npz           # 记忆向量
│   ├── activity.log        # 系统活动日志
│   ├── principles.json     # 原则库
│   └── principle_index.npz # 原则向量
└── seeds/
    └── seed_chains.json    # 初始种子记忆（人工验证）
```

---

## 各组件规格

### layer1/pain_detector.py (v3 NEW)

```
PostToolUse hook — 每轮工具调用后触发

流程:
  1. Parse stdin JSON → (tool_name, tool_input, tool_response, extra)
  2. Skip noise tools (TaskCreate, Glob, Grep, etc.)
  3. Pre-filter: 检查 exit code, stderr, 硬错误模式
  4. Build state text: "Tool: {name}\nInput: {input[:200]}\nResult: {response[:500]}"
  5. Embed state → 768d
  6. Cosine 匹配 index.npz
  7. sim > 0.70 → 输出紧凑行为规则 (≤3 lines)
  8. sim ≤ 0.70 + 显式异常 → 可选 LLM judge (DeepSeek chat)
     - 真问题 → 写入新链 (result="speculative") → 当场注入
     - 误报 → 丢弃
  9. 健康日志: 每步记录是否成功

输出格式:
  ============================================================
    Pain Memory: 检测到已知痛点
  ============================================================
  ⚠️ Pain [P1] [Stage2] [empty]
    问题: Stage2 素材搜索返回空结果后管线静默继续
    解法: Stage2 在所有搜索路径后检查结果非空
  ============================================================

预过滤信号:
  - Bash: exit code != 0
  - Bash: stderr 非空 (排除 "Shell cwd was reset")
  - 任何工具: 硬错误模式 (Traceback, Exception, npm ERR!, etc.)
  - 排除: ffprobe -v error (合法参数), Read 工具返回的文件内容
```

### layer1/pain_retriever.py

```
UserPromptSubmit hook — 用户输入前触发

流程:
  1. Parse stdin → user prompt text
  2. Embed prompt → 768d
  3. 加载 index.npz + principle_index.npz
  4. 合并 + 加权 cosine 匹配
  5. sim > 0.70 → top-3 格式化注入
  6. 无命中 → 静默
```

### layer2/pattern_grower.py + layer3/principle_miner.py

不变。从 chains.json + principles.json 聚类和提炼。

---

## 核心参数

| 参数 | 默认值 | 位置 | 说明 |
|------|--------|------|------|
| RETRIEVAL_THRESHOLD | 0.70 | detector.py, retriever.py | 记忆注入门槛 |
| PRINCIPLE_WEIGHT | 2.0 | retriever.py | 原则检索权重 |
| MAX_RESULTS | 2 | detector.py | 每轮最多注入规则数 |
| MAX_RESULTS | 3 | retriever.py | 任务入口最多注入数 |
| LLM_JUDGE_MODEL | deepseek-chat | detector.py | 独立判景模型 |
| LLM_JUDGE_URL | api.deepseek.com | detector.py | 判景 API |

---

## 与 Pattern Guard 的分工

| | Pain Memory (v3) | Pattern Guard |
|---|---|---|
| 触发时机 | **每轮** PostToolUse | UserPromptSubmit |
| 检测对象 | 当前工具调用结果 | 用户任务意图 + 文件上下文 |
| 匹配方式 | embed 状态 → cosine | 规则触发条件匹配 |
| 注入内容 | 问题→解法（行为规则） | 原则→确认项（守卫规则） |
| 记忆来源 | 种子 + LLM 判景 | Layer 2 自动生长 |
