"""Injection text templates, English (default) and Chinese.

Adapters never hardcode user-facing strings; they render through here so
`locale = "zh"` in painmemory.toml gives the original Chinese UX.
"""

from __future__ import annotations

STRINGS = {
    "en": {
        "detector_header": "Pain Memory: known pain point detected",
        "new_rule_header": "Pain Memory: new pain point detected (auto-recorded)",
        "retriever_header": "Pain Memory: context similar to past blockages",
        "memory_line": "⚠ Past pain [{severity} · match {sim:.2f} · {trust}{recur}] — reference only, judge applicability first {tags}",
        "situation": "  Situation: {text}",
        "problem": "  Problem: {text}",
        "fix": "  Fix: {text}",
        "principle_line": "  Principle #{n} (sim={sim:.2f}) [{severity}]: {title}",
        "trust_verified": "verified",
        "trust_speculative": "unverified guess",
        "recurred": " · recurred {n}x",
        "footer_new": "  Memory written. It will match automatically next time.\n  (Unverified — verify with a deeper agent pass when idle.)",
        "rule_line": "  Match #{n} [sim={sim:.2f} · {trust} · since {date}, {count}x] — reference only, judge applicability first {tags}",
    },
    "zh": {
        "detector_header": "Pain Memory: 检测到已知痛点",
        "new_rule_header": "Pain Memory: 检测到新痛点（已自动记录）",
        "retriever_header": "Pain Memory: 检测到与历史阻塞相似的上下文",
        "memory_line": "⚠️ 历史近似痛点 [{severity}·匹配{sim:.2f}·{trust}{recur}] — 供参考，先判断是否适用 {tags}",
        "situation": "  情形: {text}",
        "problem": "  问题: {text}",
        "fix": "  解法: {text}",
        "principle_line": "  原则 #{n} (sim={sim:.2f}) [{severity}]: {title}",
        "trust_verified": "已验证",
        "trust_speculative": "未验证猜测",
        "recurred": "·复发{n}次",
        "footer_new": "  记忆已写入，下次自动匹配。\n  (未验证，建议空闲时用 Agent 深度验证)",
        "rule_line": "  历史近似 #{n} [sim={sim:.2f}·{trust}·{date}起{count}次] — 供参考，先判断是否适用 {tags}",
    },
}


def strings(locale: str) -> dict:
    return STRINGS.get(locale, STRINGS["en"])
