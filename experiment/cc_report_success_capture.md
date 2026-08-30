全部完成。汇报如下。

## 结论先行

成功捕获（success capture）路径已补齐并通过全量测试。`python -m pytest -q` → **60 passed**（原有 53 + 新增 7，无破坏、无失败）；并做了真实子进程端到端验证（stdin `{"success":true}` → 写出 `confirmed=True`、P1、`result=verified` 的记忆链，raw 接口返回 `{"inject": null}`）。

## 改动文件列表（4 个）

| 文件 | 改动 |
|---|---|
| `painmemory/engine.py` | 新增 `report_success()` 入口 + 配套辅助方法；抽取共享匹配逻辑；泛化写侧去重 |
| `painmemory/store.py` | 补上 `confirm_chain()` 更新方法 |
| `painmemory/adapters/exec_runner.py` | stdin JSON 协议向后兼容扩展 |
| `tests/test_success_capture.py`（新增） | 7 个 pytest 用例 |

## 每处改动一句话说明

**`painmemory/engine.py`**
1. `report_success(obs, cwd)`：成功捕获入口——先做 self-trigger 防护（组合文本含 `pain-memory`/`painmemory` 直接跳过），再用与 `check` 相同的"嵌入+匹配+跨 scope 阈值"逻辑找同一 scope 下的匹配记忆，命中**未 confirmed** 的 speculative 记忆→ 升级为 confirmed 且 recurrence +1；未命中→以 `confirmed=True`、severity P1 写新记忆，且**必须走已有写侧去重**（余弦 ≥0.88 追加 recurrence 不新写）。
2. `_match_candidates()`：从 `check()` 顶部分离出的共享辅助，保证成功与失败两条路径用完全相同的 embedding/索引/跨 scope 阈值判定（`check` 重构后行为逐行等价，原测试全绿佐证）。
3. `_is_confirmed()`：兼容旧数据——顶层 `confirmed` 字段或最后事件的 `result in (verified, confirmed)` 均视为已确认。
4. `_write_success_chain()`：写一条新鲜 confirmed 记忆（`source_file="success_capture"`、`tags=[tool, "success"]`、最后事件 `result="verified"`）。
5. `_success_fields()`：从成功 Observation 推导 WHAT/HOW/证据文本（summary=「tool: command」、workaround=command、context=output/stderr）。
6. `_append_event_if_duplicate()` 泛化：签名从 `(judgment, tool)` 改为 `(summary, workaround, context, tool, result="speculative", confirmed=False)`，成功路径复用同一套去重逻辑（传 `result="verified", confirmed=True`）；并顺带补上了去重后的 embedding upsert。

**`painmemory/store.py`**
7. `confirm_chain(chain_id)`：单进程 read-modify-write，置 `confirmed=True`、`event_count+1`、追加一条复制上一事件的 `verified` 事件（保证统计/渲染读取 last-event result 时能看到可信记忆）。

**`painmemory/adapters/exec_runner.py`**
8. `check_stdin_json()`：payload 含 `"success": true`（别名 `"success_report": true`，已在 docstring 写明）时走 `report_success` 而非 `check`；raw 模式输出 `{"inject": null}`，成功捕获不打印任何注入文本（可注入内容为空，保持 stdout 契约）。

**`tests/test_success_capture.py`**（新）
9. 用例覆盖：speculative 升级 confirmed、无匹配新写 confirmed（P1/verified）、写侧去重不重复写（同 obs 两次→1 条链 count=2）、self-trigger 防护、confirmed 记忆可被任务入口检索、stdin JSON `success`/`success_report` 两种路由。全部沿用现有 `NgramEmbedder` 回退后端，不依赖外部服务。

## 其余确认

- 未改动 `experiment/`、`benchmark/`；未动 `C:\Users\16535\.claude\tools\pain-memory`；未 git commit。
- pytest 最终结果：`60 passed in 11.40s`（`python -m pytest -q` 全绿）。
