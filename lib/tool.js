/**
 * The `topopt` tool: 2-D SIMP topology optimisation with verifiable artifacts.
 */
import path from 'node:path'
import { runTopoptWorker, TopoptBackendError } from './runner.js'
import { HELP_TEXT } from './help.js'

export const TOOL_NAME = 'topopt'

export const DESCRIPTION =
  '2-D SIMP topology optimisation (minimum compliance): Q4 plane-stress FEA + cone density filter '
  + '+ optimality criteria. Given a rectangular design domain, mesh, supports, point loads and a '
  + 'volume fraction, returns compliance/volume/verification metrics and writes a density PNG preview, '
  + 'NPZ, thresholded STL and manifest.json; op:"verify" re-checks a run from disk. '
  + 'v0.1 is 2-D only (single material, single load case, experimental, not a manufacturing certificate). '
  + 'Call op:"help" for the full spec schema and limits.'

const ARGS_HINT =
  'run: {spec?, spec_path?, out_dir?, overwrite?, run_id?} (or the spec fields inline; omit spec for '
  + 'the default 120x60 cantilever). Spec: {name?, domain:{Lx,Ly,thickness}, mesh:{nx,ny}, '
  + 'material:{E,nu,penalty,Emin_ratio}, supports:[{edge:"left"|"right"|"top"|"bottom",dofs:["ux","uy"]}], '
  + 'loads:[{at:[x,y],force:[Fx,Fy]}], volume_fraction, filter:{type:"density",radius}, '
  + 'optimizer:{max_iter,move,tol,patience,plateau_window,plateau_rtol,x_min,x_max}, '
  + 'stl_threshold?, keep_largest_component?}; flat synonyms E, nu, penal, iterations, filter_radius, '
  + 'nx, ny are accepted. verify: {out_dir}. help: {}. See op:"help" for defaults, units, outputs, limits.'

export const PARAMETERS = {
  type: 'object',
  required: ['op'],
  properties: {
    op: {
      type: 'string',
      enum: ['run', 'verify', 'help'],
      description: 'topopt operation.',
    },
    args: {
      type: 'object',
      description: ARGS_HINT,
    },
  },
}

export const OUTPUT_SCHEMA = {
  type: 'object',
  properties: {
    ok: { type: 'boolean' },
    op: { type: 'string' },
    run_id: { type: 'string' },
    error: { type: 'object' },
  },
  required: ['ok'],
}

function cwdFor(exec, options = {}) {
  const cwd = options.cwd
    ?? exec?.agent?.session?.header?.cwd
    ?? exec?.agent?.session?.meta?.cwd
    ?? exec?.agent?.cwd
    ?? process.cwd()
  return typeof cwd === 'string' && cwd.trim() ? path.resolve(cwd) : process.cwd()
}

function normalizeRequest(args) {
  if (args === null || typeof args !== 'object' || Array.isArray(args)) {
    return {
      error: {
        code: 'INVALID_ARGUMENT',
        message: 'arguments must be an object',
        fix: 'Use {"op":"run","args":{}} for the default cantilever, or {"op":"help"}.',
      },
    }
  }
  const op = typeof args.op === 'string' ? args.op.trim() : ''
  if (!op) {
    return {
      error: {
        code: 'INVALID_ARGUMENT',
        message: 'op is required',
        fix: 'Try {"op":"help"} or {"op":"run","args":{}}.',
      },
    }
  }
  const topKeys = Object.keys(args).filter((key) => key !== 'op' && key !== 'args')
  let opArgs = args.args
  if (opArgs !== undefined && (opArgs === null || typeof opArgs !== 'object' || Array.isArray(opArgs))) {
    return {
      error: {
        code: 'INVALID_ARGUMENT',
        message: 'args must be an object',
        fix: 'Put operation fields inside args, e.g. {"op":"run","args":{"spec":{...}}} or '
          + '{"op":"verify","args":{"out_dir":"topopt-out/..."}}.',
      },
    }
  }
  if (topKeys.length > 0) {
    if (opArgs !== undefined && Object.keys(opArgs).length > 0) {
      return {
        error: {
          code: 'INVALID_ARGUMENT',
          message: 'send operation fields inside args only, not at the top level',
          fix: 'Use {"op":"...", "args":{...}}.',
        },
      }
    }
    opArgs = Object.fromEntries(topKeys.map((key) => [key, args[key]]))
  }
  return { op, args: opArgs ?? {} }
}

const KNOWN_OPS = new Set(['run', 'verify', 'help'])

export async function executeTopopt(args, exec, options = {}) {
  const request = normalizeRequest(args)
  if (request.error) return { ok: false, error: request.error }
  if (!KNOWN_OPS.has(request.op)) {
    return {
      ok: false,
      error: {
        code: 'UNKNOWN_OP',
        message: `unknown op ${JSON.stringify(request.op)}`,
        fix: 'Known ops: run, verify, help. Call {"op":"help"} for usage.',
      },
    }
  }
  if (request.op === 'help') {
    return { ok: true, op: 'help', text: HELP_TEXT }
  }
  const cwd = cwdFor(exec, options)
  try {
    const payload = { op: request.op, args: request.args, cwd }
    const response = await runTopoptWorker(payload, {
      signal: exec?.signal,
      ...(options.timeoutMs ? { timeoutMs: options.timeoutMs } : {}),
    })
    if (response === null || typeof response !== 'object' || typeof response.ok !== 'boolean') {
      return {
        ok: false,
        error: { code: 'BACKEND_BAD_OUTPUT', message: 'topopt worker returned an unexpected payload' },
      }
    }
    return response
  } catch (error) {
    if (error instanceof TopoptBackendError) {
      return {
        ok: false,
        error: {
          code: error.code,
          message: error.message,
          ...(error.fix ? { fix: error.fix } : {}),
        },
      }
    }
    return { ok: false, error: { code: 'INTERNAL_ERROR', message: String(error?.message ?? error) } }
  }
}

function failureLine(error) {
  if (error === null || typeof error !== 'object') return 'topopt: ERROR — no detail.'
  const code = typeof error.code === 'string' ? error.code : 'ERROR'
  const message = String(error.message ?? '').replace(/\.$/, '')
  const fix = String(error.fix ?? '').replace(/\.$/, '')
  return `topopt: ${code} — ${message}${fix === '' ? '.' : `. ${fix}.`}`
}

function fmt(value, digits = 4) {
  if (value === null || value === undefined) return 'n/a'
  if (typeof value !== 'number' || !Number.isFinite(value)) return String(value)
  if (Object.is(value, -0)) return '0'
  if (value !== 0 && (Math.abs(value) >= 1e7 || Math.abs(value) < 1e-4)) {
    return value.toExponential(3)
  }
  return String(Number(value.toFixed(digits)))
}

function checksLine(checks) {
  const entries = Object.entries(checks ?? {})
  const failed = entries.filter(([, ok]) => ok !== true).map(([name]) => name)
  const passed = entries.length - failed.length
  return {
    passed: failed.length === 0 && entries.length > 0,
    text: `${passed}/${entries.length} checks${failed.length ? ` — failed: ${failed.join(', ')}` : ''}`,
  }
}

function runText(value) {
  const m = value.metrics ?? {}
  const v = value.verification ?? {}
  const stl = v.stl ?? {}
  const td = v.threshold_design ?? {}
  const s = value.spec ?? {}
  const mesh = value.mesh ?? {}
  const cl = checksLine(v.checks)
  const lines = []
  lines.push(
    `topopt: run ${value.run_id ?? '?'} — ${s.name ?? 'topopt'}, `
    + `${mesh.nx ?? '?'}×${mesh.ny ?? '?'} Q4, V*=${fmt(s.volume_fraction, 3)}, `
    + `filter r=${fmt(s.filter?.radius, 6)} (${fmt((s.filter?.radius ?? 0) / (mesh.h_ref ?? 1), 2)}h)`,
  )
  lines.push(
    `compliance: ${fmt(m.initial_compliance)} → ${fmt(m.final_compliance)} `
    + `(${fmt(m.compliance_reduction_pct, 2)}% lower); C/C_solid=${fmt(m.compliance_ratio_to_solid, 3)}; `
    + `C/C_uniform_vf=${fmt(m.compliance_ratio_to_uniform_vf, 3)}`,
  )
  lines.push(
    `volume=${fmt(m.volume_fraction, 6)} (target ${fmt(m.volume_target, 3)}, `
    + `|err|=${fmt(m.volume_abs_error, 8)}); grayness=${fmt(m.grayness, 4)}; `
    + `residual=${fmt(m.residual_rel, 4)}; energy_rel=${fmt(m.energy_rel, 4)}`,
  )
  lines.push(
    `iterations=${m.iterations} (evaluations=${m.evaluations}, best_iter=${m.best_iter}); `
    + `termination=${m.termination}; converged=${m.converged} (plateau diagnostic, not a KKT certificate)`,
  )
  if (td.available === true) {
    lines.push(
      `threshold ρ≥${fmt(stl.threshold ?? s.stl_threshold, 3)}: solid_cells=${stl.solid_cells}, `
      + `V=${fmt(td.volume_fraction, 6)}, C=${fmt(td.compliance)} (recomputed on the binary mask); `
      + `C/C_solid=${fmt(td.compliance_ratio_to_solid, 3)}`,
    )
  } else {
    lines.push(`threshold design: NOT AVAILABLE${td.reason ? ` — ${td.reason}` : ''}`)
  }
  if (stl.available !== false && stl.watertight !== undefined) {
    lines.push(
      `STL: watertight=${stl.watertight}; ${stl.n_triangles} triangles, ${stl.n_vertices} vertices; `
      + `boundary_edges=${stl.boundary_edges}, nonmanifold_edges=${stl.nonmanifold_edges}, `
      + `nonmanifold_vertices=${stl.nonmanifold_vertices}; volume_rel_error=${fmt(stl.volume_relative_error, 4)}; `
      + `euler=${stl.euler_characteristic}; written=${stl.written}`,
    )
  }
  lines.push(
    `verification: ${cl.passed && v.passed === true ? 'PASS' : 'FAIL'} (${cl.text}); status=${value.status ?? '?'}; `
    + `elapsed=${fmt(value.elapsed_s, 1)} s`,
  )
  const warnings = Array.isArray(value.warnings) ? value.warnings : []
  if (warnings.length > 0) {
    lines.push('warnings:')
    for (const w of warnings) lines.push(`  - ${w}`)
  }
  const artifacts = value.artifacts ?? {}
  lines.push('artifacts:')
  for (const [name, p] of Object.entries(artifacts)) {
    if (typeof p === 'string') lines.push(`  ${name}: ${p}`)
  }
  lines.push(
    'caveats: continuous SIMP density ≠ threshold STL (different C and V); local optimum; 2-D plane stress; '
    + 'no stress/manufacturing constraints; mesh-dependent; staircase STL is not B-rep. '
    + 'Full list in manifest.caveats; use op:"verify" to re-check a run from disk.',
  )
  return lines.join('\n')
}

function verifyText(value) {
  const cl = checksLine(value.checks)
  const r = value.recomputed ?? {}
  const lines = []
  lines.push(
    `topopt: verify ${value.passed === true && cl.passed ? 'PASS' : 'FAIL'} — ${cl.text} on ${value.out_dir ?? '?'}`
    + `${value.run_id ? ` (run ${value.run_id})` : ''}`,
  )
  if (r.density) {
    lines.push(
      `recomputed density: C=${fmt(r.density.compliance)} (rel diff ${fmt(r.density.compliance_rel_diff, 4)}), `
      + `V=${fmt(r.density.volume_fraction, 6)}, residual=${fmt(r.density.residual_rel, 4)}`,
    )
  }
  if (r.threshold) {
    lines.push(
      `recomputed threshold mask: C=${fmt(r.threshold.compliance)} (rel diff ${fmt(r.threshold.compliance_rel_diff, 4)}), `
      + `V=${fmt(r.threshold.volume_fraction, 6)}, residual=${fmt(r.threshold.residual_rel, 4)}`,
    )
  }
  if (r.stl) {
    lines.push(
      `STL readback: watertight=${r.stl.watertight}, ${r.stl.n_triangles} triangles, `
      + `boundary_edges=${r.stl.boundary_edges}, nonmanifold_edges=${r.stl.nonmanifold_edges}, `
      + `nonmanifold_vertices=${r.stl.nonmanifold_vertices}, volume_rel_error=${fmt(r.stl.volume_relative_error, 4)}`,
    )
  }
  const errors = Array.isArray(value.errors) ? value.errors : []
  if (errors.length > 0) {
    lines.push('errors:')
    for (const e of errors) lines.push(`  - ${e}`)
  }
  lines.push(`manifest: ${value.manifest_path ?? '?'}`)
  return lines.join('\n')
}

export function render(_args, value) {
  if (value === null || typeof value !== 'object') return [{ type: 'text', text: 'topopt: ERROR — no result.' }]
  if (value.ok === false || value.error) return [{ type: 'text', text: failureLine(value.error) }]
  if (value.ok !== true) return [{ type: 'text', text: 'topopt: ERROR — unexpected result.' }]
  if (value.op === 'help') return [{ type: 'text', text: String(value.text ?? '') }]
  if (value.op === 'verify') return [{ type: 'text', text: verifyText(value) }]
  if (value.op === 'run') return [{ type: 'text', text: runText(value) }]
  return [{ type: 'text', text: JSON.stringify(value) }]
}

export function createTopoptTool() {
  return {
    name: TOOL_NAME,
    description: DESCRIPTION,
    parameters: PARAMETERS,
    output: { schema: OUTPUT_SCHEMA, render },
    timeoutMs: 240_000,
    isConcurrencySafe: () => false,
    execute: executeTopopt,
  }
}
