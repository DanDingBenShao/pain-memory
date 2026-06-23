---
name: pain-memory
description: 自进化阻塞记忆系统 v3 — 每轮工具调用后检测痛点，余弦匹配注入行为规则。三层自进化：记忆→模式→原则
allowed-tools: [Read, Write, Edit, Bash, Glob, Grep]
---

# Pain Memory — 自进化阻塞记忆 v3

## 协议基础

```
Layer 1: 工具调用 → embed 状态 → cosine 匹配已验证痛点 → 注入行为规则
         └ 显式异常 + 无匹配 → LLM judge → 写新规则
Layer 2: 记忆聚类密度 > 3 → 自动生长 Pattern Guard 规则
Layer 3: 规则共性根因提取 → 提炼/更新原则 → 原则喂回 Layer 1
```

## 核心原则

1. **痛觉是行为，不是信息。** 注入可执行规则（问题→解法），不是提醒文本
2. **检测在每轮循环。** PostToolUse 每轮触发
3. **独立 API，零主 token。** embed/cosine/LLM 全部走外部
4. **记忆必须验证。** 种子=人工验证，新规则=LLM 判景后写入
5. **预过滤优先。** exit code + stderr 快速筛，减少噪音

## 输入格式

```
/pain-memory                    # 查看状态
/pain-memory stats              # 记忆库统计
/pain-memory log                # 查看活动日志
/pain-memory grow               # 手动触发 Layer 2 模式生长
/pain-memory mine               # 手动触发 Layer 3 原则提炼
```

## 自动 Hook 行为

| Hook | 行为 |
|------|------|
| **PostToolUse** | pain_detector.py: parse→filter→embed→match→inject 行为规则 (+ LLM judge) |
| **UserPromptSubmit** | pain_retriever.py: embed prompt→cosine 检索 (记忆+原则)→加权筛选→注入上下文 |

## 检测流程

```
工具返回 → pre-filter (exit≠0? stderr?)
         → embed(tool+result)
         → cosine 匹配 index.npz
         → hit (sim>0.70) → 注入行为规则到 stdout
         → miss + error → LLM judge (deepseek-chat)
            → 真问题 → 写 chains.json + 当场注入
            → 误报 → 丢弃
         → health log
```

## 参数

| 参数 | 默认值 | 位置 |
|------|--------|------|
| RETRIEVAL_THRESHOLD | 0.70 | detector.py, retriever.py |
| PRINCIPLE_WEIGHT | 2.0 | retriever.py |
| MAX_RESULTS | 2 (detector) / 3 (retriever) | 各自文件 |
| LLM_JUDGE_MODEL | deepseek-chat | detector.py |
| CLUSTER_THRESHOLD | 0.82 | pattern_grower.py |
| DENSITY_THRESHOLD | 3 | pattern_grower.py |

## 文件结构

```
C:/Users/16535/.claude/tools/pain-memory/
├── DESIGN.md
├── SKILL.md (本文件)
├── layer1/
│   ├── embedder.py           # BAAI/bge-base-zh-v1.5 + fallbacks
│   ├── pain_detector.py      # PostToolUse hook (v3 NEW)
│   ├── pain_retriever.py     # UserPromptSubmit hook
│   ├── pain_writer.py        # [DEPRECATED] v1 写入器
│   ├── pain_log.py           # Activity log 查看器
│   └── logger.py             # 共享日志
├── layer2/pattern_grower.py
├── layer3/principle_miner.py
├── memory/
│   ├── chains.json           # 已验证行为规则
│   ├── index.npz
│   ├── activity.log
│   ├── principles.json
│   └── principle_index.npz
└── seeds/seed_chains.json    # 10 条人工验证种子
```

## 记忆格式

每条链 = 一个验证过的行为规则：
```json
{
  "summary": "WHAT — 问题是什么（embed 用）",
  "workaround": "HOW — 已验证解法（注入用）",
  "context_snapshot": "WHY — 根因（embed 用）",
  "result": "verified|speculative",
  "severity": "P0|P1|P2"
}
```

`result=verified` = 人工验证过。`result=speculative` = LLM 判景写入，需后续验证。
