# Pain Memory — AI Agent 的自进化痛点记忆

> 英文文档见 [README.md](README.md)

**AI Agent 是失忆的。** 每个新 session 从零开始。昨天花二十条失败命令换来的教训，今天早上就没了。

**Pain Memory 让任何 AI Agent 记住自己的失败** — 每轮工具调用后自动检测失败，与历史痛点做余弦匹配，命中则注入**行为规则**（问题 → 解法），阻断重复踩坑。

一个引擎，四种接入方式：**MCP server**（Claude Code、Cursor、Codex CLI、Windsurf、Zed……）、**Claude Code hooks**、**通用 CLI 包装器**、**Python SDK**。

## 项目起源

本项目最初是为 Claude Code 定制的 hook 系统（`~/.claude/tools/pain-memory`），现已重构为框架无关的通用引擎：

- **引擎与宿主解耦**：核心是 `Observation → 预过滤 → 嵌入 → 匹配 → 判景 → 写回`，任何能产生"工具调用 + 结果"的系统都能接入
- **LLM 判景不再写死 DeepSeek**：任何 OpenAI 兼容端点（DeepSeek / OpenAI / GLM / vLLM / Ollama）都可用 `painmemory.toml` 或环境变量配置
- **嵌入后端五级降级**：本地持久化服务 → OpenAI 兼容 API → Ollama → sentence-transformers → **字符 n-gram 哈希**（零依赖、跨语言、有词汇语义）→ 确定性 hash 兜底，保证任何环境开箱即跑
- **项目级记忆隔离**：记忆按项目根目录哈希分 scope 存储，不再互相污染（原版靠跨目录阈值打补丁）
- **规则内聚**：Layer 2 产出的规则存进自己的 store，不再依赖兄弟项目 pattern-guard

## 快速开始

```bash
pip install pain-memory
pm init --with-seeds             # 可选：8 条人工验证的种子记忆

# 方式一：任何支持 MCP 的 agent
claude mcp add pain-memory -- pain-memory-mcp

# 方式二：Claude Code hooks（无需 agent 配合，全自动）
pm install-hooks --claude-dir ~/.claude

# 方式三：通用命令包装（人、CI、任何 agent 都能用）
pm exec -- npm run build
```

## 三层自进化

| 层 | 触发 | 职责 |
|---|---|---|
| **1 · 检测注入** | 每轮工具调用 | 预过滤 → 嵌入 → 余弦匹配 → 注入规则；未命中的显式异常 → 独立 LLM 判景 → 写回 |
| **2 · 模式生长** | `pm grow` | 聚类（成对余弦 > 0.82、密度 ≥ 3）→ 生成带置信度的模式规则 |
| **3 · 原则提炼** | `pm mine` | 规则合并为原则（> 0.85）或新建；原则以 2× 权重喂回 Layer 1 检索 |

## 信任模型

- **verified** — 人工验证（种子 / `pm add`）
- **speculative** — LLM 判景写入；**复发满 3 次之前不进入任务入口检索**（频率代替验证）
- 写侧去重：近似失败（> 0.88）追加为复发事件，不产生重复链

注入永远携带 相似度 × 信任级别 × 复发次数 标注 —— 判断权在 agent，绝不盲从。

## 配置

`painmemory.toml`（优先级：默认值 < toml < 环境变量 < 命令行参数）：

```ini
locale = "zh"            # "en" 为英文注入（默认），"zh" 恢复原版中文风格
threshold = 0.70         # 记忆注入门槛

[judge]
base_url = "https://api.deepseek.com/v1"
model = "deepseek-chat"

[embedder]
model = "BAAI/bge-base-zh-v1.5"
```

环境变量：`PAIN_MEMORY_JUDGE_*`、`PAIN_MEMORY_EMBED_BACKEND`、`PAIN_MEMORY_HOME`、`PAIN_MEMORY_SCOPE`（或直接用 `DEEPSEEK_API_KEY` 捷径）。

## 数据兼容

记忆文件格式与原版 `~/.claude/tools/pain-memory/memory` 完全兼容——把 `PAIN_MEMORY_HOME` 指过去即可直接读取存量记忆。原目录不受本项目影响。

## 开发

```bash
pip install -e .[dev]
pytest              # 45 个测试，全程离线
python examples/demo.py   # 零依赖端到端演示
```

完整设计文档：[DESIGN.md](DESIGN.md)
