# 任务：为 painmemory 实现"成功捕获"（success capture）

项目根目录：C:\Users\16535\pain-memory（Python 包 painmemory/，pytest 测试在 tests/）。

## 背景
这是一个自进化错误记忆系统：工具调用失败后，judge 判断是否把 (错误签名, workaround) 写为 speculative 记忆（quarantine，重复出现达阈值后升级为 confirmed）。当前**成功路径缺失**：当 agent 成功修复错误后（exit_code==0 且此前同上下文刚失败过），系统没有把有效的 workaround 回流为 confirmed 记忆。你要补上这条路。

## 要求
1. 在 painmemory/engine.py 增加 `report_success()` 入口：接收与 `check()` 相同的上下文参数（tool, command, output, exit_code, stderr, cwd）。行为：
   - 先用与 check 相同的嵌入+匹配逻辑在同一 scope 下找匹配的 speculative 记忆（matched 且未 confirmed 的优先）；
   - 命中 → 该记忆 confirmed 置 True（升级），recurrence +1；
   - 未命中 → 以 confirmed=True 写入新记忆（severity P1），必须走已有的写侧去重（余弦 > 0.88 不重复写）；
   - 注意 self-trigger 防护：路径里含 pain-memory / painmemory 的调用要跳过（与 check 一致）。
2. store.py 如缺 confirmed/recurrence 的更新方法则补上（单进程即可，无需并发安全）。
3. adapters/exec_runner.py 的 stdin JSON 协议向后兼容扩展：payload 里出现 `"success": true`（或 `"success_report": true`，二选一并写清）时走 report_success 而非 check；其余行为不变。
4. tests/ 下新增 pytest 用例，至少覆盖：speculative 升级 confirmed、无匹配新写 confirmed、去重不重复写。测试用现有测试的嵌入后端方式（char-ngram 回退，不要依赖外部服务）。
5. 全量测试通过：`python -m pytest -q`（现有 56 个测试不能破坏）。Windows + Git Bash 环境，PYTHONIOENCODING=utf-8。
6. 硬性禁区：不要动 C:\Users\16535\.claude\tools\pain-memory（原始项目）；不要 git commit；不要改 experiment/ 和 benchmark/ 下的任何文件。
7. 完成后输出：改动文件列表、每处改动一句话说明、pytest 最终结果（通过数）。

全程中文思考与汇报。汇报结论先行。
