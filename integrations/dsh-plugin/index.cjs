/**
 * painmemory-dsh — Pain Memory as a first-class DeepSeek Harness plugin (v4).
 *
 * Integration contract (dsh 0.1.1-rc.2):
 *  - `agent/created` (global listener): hands us the live Agent. The agent
 *    carries its own cordis context (`agent.ctx`) on which session lifecycle
 *    events are emitted — we subscribe there.
 *  - `session/event` on the agent ctx: every committed session event,
 *    including `tool/call` and `tool/result`.
 *  - `agent.inject(UserMessage)`: the DSH-native injection path — appends a
 *    message to the session so the next model context assembly includes it.
 *
 * Pipeline: tool/result → pain-memory engine (pre-filter → embed → cosine
 * match → judge) → agent.inject(behavior rule).
 */

const { execFile } = require('node:child_process')
const { randomUUID } = require('node:crypto')

const name = 'painmemory-dsh'

const agents = new Map() // sessionId -> Agent
const callMap = new Map() // callId -> { tool, command }
let busy = false
let pendingFailure = null // busy 期间最近的失败事件（合并，不丢）
let failureSeen = false // 本会话是否见过失败——成功捕获只在此之后转发

// 文本级失败预滤：host 不标 isError，只能从结果文本识别（权威判定在引擎）
const FAILURE_RE = /\b(error|failed|failure|exception|traceback|fatal|denied|refused|not found|no such|cannot|unable|mismatch|invalid|premature|abort\w*)\b/i

function log(...args) {
  try {
    console.error('[painmemory]', ...args)
  } catch {}
}

function runEngine(payload) {
  return new Promise((resolve) => {
    const proc = execFile(
      process.env.PAINMEMORY_PYTHON || 'python',
      ['-m', 'painmemory.adapters.exec_runner'],
      { timeout: 240000, maxBuffer: 4 * 1024 * 1024 },
      (err, stdout, stderr) => {
        if (err) log('engine err:', String(err).slice(0, 120), '| stderr:', String(stderr).slice(0, 160))
        log('engine done: out=%s', String(stdout || '').slice(0, 200))
        try {
          const out = JSON.parse(stdout.toString('utf-8'))
          resolve(out.inject || null)
        } catch {
          resolve(null)
        }
      },
    )
    proc.stdin.end(JSON.stringify(payload))
    log('engine spawned pid', proc.pid, '| payload tool:', payload.tool)
    proc.on('error', (e) => {
      log('engine spawn error:', String(e).slice(0, 120))
      resolve(null)
    })
    proc.on('exit', (code) => {
      log('engine exited code', code)
    })
  })
}

function blockText(block) {
  if (!block) return ''
  const pieces = []
  for (const key of ['text', 'output', 'stdout', 'content', 'result']) {
    const v = block[key]
    if (typeof v === 'string' && v.trim()) pieces.push(v)
    else if (v && typeof v === 'object') {
      try {
        pieces.push(JSON.stringify(v))
      } catch {}
    }
  }
  return pieces.join('\n').slice(0, 4000)
}

function dispatchEngine(payload, agent) {
  log('dispatch: tool=%s exit_code=%s success=%s busy=%s',
      payload.tool, payload.exit_code, Boolean(payload.success), busy)
  if (busy) {
    // busy 期间：失败合并排队（只保留最近一条），成功直接丢弃
    if (payload.exit_code !== 0) pendingFailure = payload
    return
  }
  busy = true
  runEngine(payload).then((inject) => {
    busy = false
    if (inject && agent) {
      try {
        agent.inject({
          id: randomUUID(),
          role: 'user',
          content: [{ type: 'text', text: inject }],
          source: { kind: 'user' },
        })
        log('injected known-pain context (%d chars) via agent.inject', inject.length)
      } catch (e) {
        log('agent.inject failed:', String(e).slice(0, 160))
      }
    }
    if (pendingFailure) {
      const p = pendingFailure
      pendingFailure = null
      dispatchEngine(p, agent)
    }
  })
}

function handleSessionEvent(agent, session, event) {
  try {
    if (!event) return
    const d = event.data || {}

    if (event.type === 'user/message') {
      failureSeen = false
      pendingFailure = null
      return
    }

    if (event.type === 'tool/call') {
      if (d.callId) callMap.set(d.callId, {
        tool: d.name || 'unknown',
        command: String(d.arguments || '').slice(0, 400),
      })
      return
    }
    if (event.type !== 'tool/result') return

    const block = (d.message && d.message.content && d.message.content[0]) || {}
    const callId = block.toolCallId || d.callId || ''
    const meta = callMap.get(callId) || { tool: 'unknown', command: '' }
    const text = blockText(block)
    // DSH 0.1.1-rc.2 的工具结果对非零退出也不设 isError（d.error 只覆盖
    // 结构化异常），失败信号只能靠文本预滤；权威判定仍在引擎侧 prefilter
    const hostFailed = Boolean(d.error || block.isError)
    const textFailed = FAILURE_RE.test(text)
    const failed = hostFailed || textFailed
    log('tool/result: tool=%s hostFailed=%s textFailed=%s len=%d',
        meta.tool, hostFailed, textFailed, text.length)
    if (failed) failureSeen = true
    // 成功事件默认跳过（成功占绝大多数，逐条冷启动引擎进程会把会话拖死）；
    // 只有见过失败之后的第一批成功才转发给引擎做成功捕获（{"success": true}）
    if (!failed && !failureSeen) return

    dispatchEngine({
      tool: meta.tool,
      command: meta.command,
      output: text,
      exit_code: failed ? 1 : 0,
      stderr: '',
      cwd: process.cwd(),
      ...(failed ? {} : { success: true }),
    }, agent)
  } catch (e) {
    busy = false
    log('session/event handler error:', String(e).slice(0, 160))
  }
}

function apply(ctx) {
  log('plugin applied')

  ctx.on('agent/created', (payload) => {
    try {
      const agent = payload && payload.agent
      if (!agent || !agent.session) return
      agents.set(agent.session.id, agent)
      log('agent registered for session', agent.session.id)

      // 根级 global 监听：按 dispatch 源码，global hooks 应通过过滤器
      ctx.on('session/event', (session, event) => {
        try { log('session/event:', event && event.type) } catch {}
        handleSessionEvent(agent, session, event)
      }, { global: true })
      log('session/event listener registered on ROOT ctx (global)')
    } catch (e) {
      log('agent/created handler error:', String(e).slice(0, 120))
    }
  }, { global: true })
}

module.exports = { name, apply }
