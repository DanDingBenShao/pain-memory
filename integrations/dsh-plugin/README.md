# DSH 插件 — painmemory-dsh

Pain Memory 作为 DeepSeek Harness（DSH）0.1.1-rc.2 的一等插件：监听
`session/event` 的 `tool/call` / `tool/result`，把失败（与失败后的首次成功）
喂给 painmemory 引擎，命中时通过 `agent.inject(UserMessage)` 原生注回会话。

## 部署

```bash
# 插件目录（DSH_HOME 下的 plugins/）
mkdir -p ~/.dsh-exp/plugins/painmemory-dsh
cp integrations/dsh-plugin/index.cjs ~/.dsh-exp/plugins/painmemory-dsh/

# 引擎本身需可被 python -m painmemory.adapters.exec_runner 找到
# （PYTHONPATH 指向本仓库，或在 profile 的 cordis.patch.yml 里设 env）
```

在 DSH profile（如 `~/.dsh-exp/profiles/experiment/cordis.patch.yml`）中插入：

```yaml
insert:
  - import: { from: "./plugins/painmemory-dsh/index.cjs" }
```

## 行为要点（血泪教训，勿回退）

1. **引擎子进程超时 240s**：judge（本地 4B、JSON 约束）单次可超 30s；
   Node `execFile` 默认/短超时会 SIGTERM 掉 judge，写路径静默死亡。
2. **失败识别不能依赖 host**：DSH 对非零退出也设 `isError: false`（只有
   结构化异常才带 `d.error`）。插件的 `FAILURE_RE` 文本预滤只是节省进程
   冷启动的第一道闸，权威判定在引擎 `has_error_signal`。
3. **busy 不丢事件**：引擎调用串行（首个调用含 torch+BGE 冷载 30-60s），
   期间的失败合并进 `pendingFailure`（只留最新），完成后补跑。
4. **成功捕获的触发条件**：会话内见过失败后，首个成功结果以
   `{"success": true}` 转发 → 引擎 `report_success`（speculative 升级
   confirmed / 无匹配写新 confirmed）。会话最后一个事件来不及跑完会被
   harness 退出带走——热守护（daemon）是已知待办。
5. **judge 端点**：引擎侧已兼容带 `/v1` 后缀的 base_url（自动剥离后再拼
   原生 `/api/chat`），且 judge 输入合并 stderr（traceback 所在）。
