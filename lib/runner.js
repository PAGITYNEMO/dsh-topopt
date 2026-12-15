/**
 * Spawn the Python SIMP worker for one topopt run / verify call.
 *
 * The worker reads one JSON request from stdin and ends stdout with a single
 * sentinel-prefixed JSON line.  stderr is diagnostic only (progress, warnings,
 * tracebacks) and is capped.  If a candidate interpreter exits non-zero (for
 * example because it lacks numpy/scipy) the next candidate is tried.
 */
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const WORKER_PATH = fileURLToPath(new URL('../worker.py', import.meta.url))
const SENTINEL = '@@DSH_TOPOPT@@'
export const PROCESS_TIMEOUT_MS = 225_000
const MAX_STDOUT_BYTES = 8 * 1024 * 1024
const MAX_STDERR_BYTES = 64 * 1024

export class TopoptBackendError extends Error {
  constructor(code, message, fix) {
    super(message)
    this.name = 'TopoptBackendError'
    this.code = code
    this.fix = fix
  }
}

function candidates() {
  const commands = []
  const explicit = (
    process.env.DSH_TOPOPT_PYTHON
    || process.env.DSH_MATH_PYTHON
    || ''
  ).trim()
  if (explicit) commands.push([explicit])
  commands.push(['python'], ['python3'])
  if (process.platform === 'win32') commands.push(['py', '-3'])
  const seen = new Set()
  return commands.filter((command) => {
    const key = command.join(' ')
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function aborted() {
  return Object.assign(new Error('topopt request aborted'), { kind: 'aborted' })
}

function runOnce(command, payload, signal, timeoutMs) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(aborted()); return }
    let child
    try {
      child = spawn(command[0], [...command.slice(1), WORKER_PATH], {
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          MPLBACKEND: 'Agg',
        },
      })
    } catch (error) {
      reject(Object.assign(new Error(`cannot start ${command[0]}: ${error.message}`), { kind: 'spawn' }))
      return
    }

    const out = []
    const err = []
    let outBytes = 0
    let errBytes = 0
    let settled = false
    let timer

    const cleanup = () => {
      clearTimeout(timer)
      signal?.removeEventListener?.('abort', onAbort)
    }
    const finish = (error, value) => {
      if (settled) return
      settled = true
      cleanup()
      if (error) reject(error)
      else resolve(value)
    }
    const kill = () => { try { child.kill() } catch { /* already gone */ } }
    const onAbort = () => { kill(); finish(aborted()) }

    signal?.addEventListener?.('abort', onAbort, { once: true })
    timer = setTimeout(() => {
      kill()
      finish(new TopoptBackendError(
        'TIMEOUT',
        `topopt backend exceeded ${Math.round(timeoutMs / 1000)} s`,
        'Reduce mesh nx*ny (160x80 is the largest configured study mesh), reduce optimizer.max_iter, '
          + 'or raise optimizer.plateau_rtol. v0.1 runs synchronously and has no background-job handle.',
      ))
    }, timeoutMs)

    child.on('error', (error) => {
      finish(Object.assign(new Error(`cannot start ${command[0]}: ${error.message}`), { kind: 'spawn' }))
    })
    child.stdout.on('data', (chunk) => {
      outBytes += chunk.length
      if (outBytes > MAX_STDOUT_BYTES) {
        kill()
        finish(new TopoptBackendError(
          'BACKEND_OVERFLOW',
          'topopt response exceeded 8 MiB',
          'Use a smaller mesh; the response is a compact summary and should be well under 100 KiB.',
        ))
        return
      }
      out.push(chunk)
    })
    child.stderr.on('data', (chunk) => {
      if (errBytes >= MAX_STDERR_BYTES) return
      const room = MAX_STDERR_BYTES - errBytes
      err.push(chunk.subarray(0, room))
      errBytes += Math.min(chunk.length, room)
    })
    child.on('close', (code, signalName) => {
      if (settled) return
      finish(null, {
        code,
        signal: signalName,
        stdout: Buffer.concat(out).toString('utf8'),
        stderr: Buffer.concat(err).toString('utf8'),
      })
    })
    child.stdin.on('error', () => { /* exited before consuming stdin */ })
    if (signal?.aborted) { onAbort(); return }
    child.stdin.end(JSON.stringify(payload), 'utf8')
  })
}

function parseSentinelledOutput(stdout) {
  const lines = stdout.split(/\r?\n/)
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const at = lines[index].indexOf(SENTINEL)
    if (at < 0) continue
    try {
      return JSON.parse(lines[index].slice(at + SENTINEL.length))
    } catch {
      // continue looking for a complete sentinel line
    }
  }
  return null
}

export async function runTopoptWorker(payload, { signal, timeoutMs = PROCESS_TIMEOUT_MS } = {}) {
  let lastSpawn
  let lastFailure
  for (const command of candidates()) {
    let run
    try {
      run = await runOnce(command, payload, signal, timeoutMs)
    } catch (error) {
      if (error?.kind === 'spawn') { lastSpawn = error; continue }
      if (error?.kind === 'aborted') throw new TopoptBackendError('ABORTED', 'topopt request was aborted')
      if (error instanceof TopoptBackendError) throw error
      throw new TopoptBackendError('BACKEND_ERROR', error?.message ?? String(error))
    }
    if (run.code !== 0) {
      const detail = (run.stderr || run.stdout || '').trim().slice(0, 900)
      lastFailure = new TopoptBackendError(
        'BACKEND_FAILED',
        `topopt worker exited ${run.code ?? `with signal ${run.signal}`}${detail ? `: ${detail}` : ''}`,
        'Check that this Python can import numpy and scipy (run worker.py directly to see the traceback), '
          + 'or set DSH_TOPOPT_PYTHON to a suitable interpreter.',
      )
      continue
    }
    const response = parseSentinelledOutput(run.stdout)
    if (response !== null) return response
    const detail = (run.stderr || run.stdout || '').trim().slice(0, 700)
    lastFailure = new TopoptBackendError(
      'BACKEND_BAD_OUTPUT',
      `topopt worker returned unreadable output${detail ? `: ${detail}` : ''}`,
      'The worker must end with the DSH_TOPOPT sentinel line.',
    )
  }
  if (lastFailure) throw lastFailure
  throw new TopoptBackendError(
    'BACKEND_UNAVAILABLE',
    `Could not start Python (${lastSpawn?.message ?? 'no interpreter found'})`,
    'Install Python 3 with numpy and scipy (e.g. pip install numpy scipy), or set '
      + 'DSH_TOPOPT_PYTHON to the interpreter path.',
  )
}
