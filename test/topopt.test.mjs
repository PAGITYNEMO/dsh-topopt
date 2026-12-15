import test, { after } from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { createTopoptTool, executeTopopt, render } from '../lib/tool.js'

const root = mkdtempSync(path.join(tmpdir(), 'dsh-topopt-test-'))
let sessionCounter = 0

after(() => {
  try {
    rmSync(root, { recursive: true, force: true })
  } catch {
    // best-effort cleanup of the temp directory only
  }
})

function newSession(label = 's') {
  sessionCounter += 1
  const cwd = path.join(root, `${label}-${sessionCounter}`)
  mkdirSync(cwd, { recursive: true })
  const exec = {
    agent: { session: { id: `topopt-test-${sessionCounter}`, header: { cwd } } },
    signal: new AbortController().signal,
  }
  const call = (op, args) => executeTopopt({ op, args }, exec)
  return { cwd, exec, call }
}

function textOf(value) {
  return render(null, value).map((block) => block.text).join('\n')
}

function sha256(buf) {
  return createHash('sha256').update(buf).digest('hex')
}

// One small run is shared by the custom-spec, verification and render tests.
let smallPromise = null
function getSmall() {
  if (!smallPromise) {
    const session = newSession('small')
    smallPromise = session
      .call('run', {
        nx: 32,
        ny: 16,
        volume_fraction: 0.4,
        iterations: 160,
        out_dir: 'small-run',
      })
      .then((result) => ({ ...session, result }))
  }
  return smallPromise
}

test('tool metadata: one topopt door with run/verify/help, timeout and renderer', () => {
  const tool = createTopoptTool()
  assert.equal(tool.name, 'topopt')
  assert.deepEqual(tool.parameters.required, ['op'])
  assert.deepEqual(tool.parameters.properties.op.enum, ['run', 'verify', 'help'])
  assert.equal(typeof tool.output.render, 'function')
  assert.equal(typeof tool.output.schema, 'object')
  assert.ok(tool.description.includes('SIMP'))
  assert.ok(tool.description.includes('2-D'))
  assert.ok(tool.description.includes('help'))
  const hint = tool.parameters.properties.args.description
  for (const needle of ['volume_fraction', 'filter_radius', 'iterations', 'penal', 'E', 'nu', 'nx', 'out_dir']) {
    assert.ok(hint.includes(needle), `args hint should mention ${needle}`)
  }
  assert.ok(tool.timeoutMs >= 240_000)
  assert.equal(tool.isConcurrencySafe(), false)
})

test('help is local, complete, renders as text and rejects unknown ops without Python', async () => {
  const help = await executeTopopt({ op: 'help' }, {})
  assert.equal(help.ok, true)
  assert.equal(help.op, 'help')
  const text = help.text
  for (const needle of [
    'volume_fraction', 'filter', 'max_iter', 'penalty', 'Emin_ratio', 'nx', 'ny',
    'verify', 'UNSUPPORTED_3D', 'manufacturing', '2-D', 'threshold_design', 'stl_threshold',
    'supports', 'loads', 'plateau_window', 'density_preview.png', 'topopt_result.npz',
    'optimization_converged', 'threshold_no_cells_dropped', 'threshold_volume_feasible',
    'threshold_compliance_reasonable', 'threshold_connectivity_ok', 'quality_failed',
  ]) {
    assert.ok(text.includes(needle), `help should mention ${needle}`)
  }
  assert.ok(text.length > 4000)
  assert.equal(textOf(help), text)

  const unknown = await executeTopopt({ op: 'nope' }, {})
  assert.equal(unknown.ok, false)
  assert.equal(unknown.error.code, 'UNKNOWN_OP')
  assert.ok(textOf(unknown).includes('UNKNOWN_OP'))

  const badArgs = await executeTopopt({ op: 'run', args: 'not-an-object' }, {})
  assert.equal(badArgs.ok, false)
  assert.equal(badArgs.error.code, 'INVALID_ARGUMENT')
})

test('default spec: 120x60 cantilever runs, writes all artifacts and passes verification', { timeout: 180_000 }, async () => {
  const session = newSession('default')
  const t0 = Date.now()
  const r = await session.call('run', { out_dir: 'default-run' })
  const wallMs = Date.now() - t0
  assert.equal(r.ok, true, textOf(r))
  assert.equal(r.op, 'run')
  assert.equal(r.status, 'ok')
  assert.equal(r.run_id, 'default-run')
  assert.equal(r.mesh.nx, 120)
  assert.equal(r.mesh.ny, 60)
  assert.equal(r.mesh.n_elem, 7200)
  assert.ok(Math.abs(r.spec.filter.radius - 0.03333333333333333) < 1e-12)
  assert.ok(Math.abs(r.spec.volume_fraction - 0.5) < 1e-12)
  assert.equal(r.spec.optimizer.max_iter, 160)

  // Metrics: compliance must go down, volume must be feasible, FE balance must hold.
  assert.ok(r.metrics.compliance_reduction_pct > 78, `reduction ${r.metrics.compliance_reduction_pct}`)
  assert.ok(r.metrics.final_compliance < r.metrics.initial_compliance)
  assert.ok(Math.abs(r.metrics.volume_fraction - 0.5) <= 1e-6)
  assert.ok(Math.abs(r.metrics.volume_abs_error) <= 1e-6)
  assert.ok(r.metrics.residual_rel <= 1e-9, `residual ${r.metrics.residual_rel}`)
  assert.ok(r.metrics.energy_rel <= 1e-9, `energy_rel ${r.metrics.energy_rel}`)
  assert.ok(r.metrics.compliance_ratio_to_uniform_vf < 1, 'must beat equal-volume uniform material')
  assert.ok(r.metrics.compliance_ratio_to_solid > 1)
  assert.ok(r.metrics.grayness >= 0 && r.metrics.grayness <= 1)
  assert.ok(r.metrics.iterations <= 160)
  assert.equal(r.metrics.evaluations, r.metrics.iterations + 1)
  assert.equal(r.metrics.termination, 'plateau')
  assert.equal(r.metrics.converged, true)

  // Verification block (run-level, from disk round-trip).
  assert.equal(r.verification.passed, true)
  const checkNames = Object.keys(r.verification.checks)
  assert.equal(checkNames.length, 15)
  for (const name of checkNames) assert.equal(r.verification.checks[name], true, name)
  // Threshold-geometry quality gate: default run must pass it as well.
  const q = r.verification.quality
  assert.equal(q.passed, true)
  assert.equal(q.dropped_cells, 0)
  assert.equal(q.connected_components_raw, 1)
  assert.equal(q.threshold_volume_tolerance, 0.05)
  assert.ok(q.threshold_volume_abs_error <= q.threshold_volume_tolerance)
  assert.ok(q.threshold_compliance_ratio_to_solid < 100)
  assert.equal(q.connectivity.ok, true)
  assert.equal(q.connectivity.loads_touched, true)
  assert.equal(q.connectivity.support_touched, true)
  assert.equal(q.issues.length, 0)
  assert.equal(r.warnings.length, 0)
  const stl = r.verification.stl
  assert.equal(stl.available, true)
  assert.equal(stl.written, true)
  assert.equal(stl.watertight, true)
  assert.equal(stl.boundary_edges, 0)
  assert.equal(stl.nonmanifold_edges, 0)
  assert.equal(stl.nonmanifold_vertices, 0)
  assert.equal(stl.oriented, true)
  assert.ok(stl.n_triangles > 10_000)
  assert.ok(stl.volume_relative_error <= 1e-5)
  assert.equal(stl.euler_characteristic, -10)
  assert.equal(stl.validation_readback.watertight, true)
  assert.equal(stl.validation_readback.boundary_edges, 0)
  assert.equal(stl.validation_readback.nonmanifold_edges, 0)

  const td = r.verification.threshold_design
  assert.equal(td.available, true)
  assert.ok(td.compliance < r.metrics.initial_compliance)
  assert.ok(td.residual_rel <= 1e-9)
  assert.ok(Math.abs(td.volume_fraction - 0.5) < 0.01)
  // The thresholded design is NOT the filtered field: it is reported separately.
  assert.notEqual(td.compliance, r.metrics.final_compliance)
  const npz = r.verification.npz
  assert.equal(npz.roundtrip, true)
  assert.equal(npz.compliance_rel_diff, 0)
  assert.ok(npz.keys.includes('density'))
  assert.ok(npz.keys.includes('solid_mask'))
  assert.ok(npz.keys.includes('history_compliance'))

  // Artifacts on disk.
  const expectedFiles = [
    'density_preview.png', 'density_raw.png', 'convergence.png', 'density_final.npy',
    'design_variables.npy', 'topopt_result.npz', 'solid_mask.npy', 'history.csv', 'design.stl',
    'manifest.json',
  ]
  for (const file of expectedFiles) {
    const p = path.join(r.artifacts.dir, file)
    assert.ok(existsSync(p), `missing ${file}`)
    assert.ok(statSync(p).size > 100, `${file} is too small`)
  }
  assert.equal(readFileSync(path.join(r.artifacts.dir, 'density_preview.png')).subarray(0, 8).toString('hex'), '89504e470d0a1a0a')
  assert.equal(readFileSync(path.join(r.artifacts.dir, 'density_raw.png')).subarray(0, 8).toString('hex'), '89504e470d0a1a0a')
  assert.equal(readFileSync(path.join(r.artifacts.dir, 'convergence.png')).subarray(0, 8).toString('hex'), '89504e470d0a1a0a')

  // manifest ↔ response consistency and artifact hashes.
  const manifest = JSON.parse(readFileSync(r.artifacts.manifest_json, 'utf8'))
  assert.equal(manifest.schema_version, 'dsh-topopt-manifest/1')
  assert.equal(manifest.status, 'ok')
  assert.equal(manifest.verification.passed, true)
  assert.equal(manifest.metrics.final_compliance, r.metrics.final_compliance)
  assert.equal(manifest.metrics.initial_compliance, r.metrics.initial_compliance)
  assert.equal(manifest.history.length, r.metrics.evaluations)
  assert.equal(manifest.history[0].compliance, r.metrics.initial_compliance)
  assert.equal(manifest.history[r.metrics.best_iter].compliance, r.metrics.final_compliance)
  assert.equal(manifest.artifacts.length, 9)
  for (const entry of manifest.artifacts) {
    assert.equal(entry.sha256.length, 64)
    assert.equal(sha256(readFileSync(entry.path)), entry.sha256, entry.file)
    assert.equal(statSync(entry.path).size, entry.bytes)
  }
  assert.equal(manifest.artifacts_by_name.manifest_json, undefined) // manifest cannot hash itself
  assert.equal(manifest.artifacts_by_name.result_npz, r.artifacts.result_npz)

  // op:"verify" re-checks the completed run from disk.
  const v = await session.call('verify', { out_dir: 'default-run' })
  assert.equal(v.ok, true, textOf(v))
  assert.equal(v.passed, true)
  assert.equal(v.status, 'ok')
  assert.equal(v.n_checks, 19)
  assert.equal(v.errors.length, 0)
  for (const [name, ok] of Object.entries(v.checks)) assert.equal(ok, true, name)
  assert.equal(v.quality.passed, true)
  assert.ok(Math.abs(v.recomputed.density.compliance - r.metrics.final_compliance) < 1e-9)
  assert.ok(v.recomputed.density.compliance_rel_diff <= 1e-8)
  assert.equal(v.recomputed.stl.watertight, true)
  assert.equal(v.recomputed.stl.boundary_edges, 0)
  assert.equal(v.recomputed.stl.nonmanifold_edges, 0)
  assert.ok(textOf(v).includes('topopt: verify PASS'))

  // The synchronous 120x60 default is expected well below 60 s; keep a wide CI margin.
  assert.ok(wallMs < 90_000, `default run took ${wallMs} ms`)
})

test('custom spec via flat fields: volume target, history, NPZ and STL summaries agree', { timeout: 90_000 }, async () => {
  const { result: r, cwd } = await getSmall()
  assert.equal(r.ok, true, textOf(r))
  assert.equal(r.mesh.nx, 32)
  assert.equal(r.mesh.ny, 16)
  assert.equal(r.mesh.n_elem, 512)
  assert.ok(Math.abs(r.spec.volume_fraction - 0.4) < 1e-12)
  assert.ok(Math.abs(r.metrics.volume_fraction - 0.4) <= 1e-6)
  assert.ok(r.metrics.iterations > 20 && r.metrics.iterations < 160)
  assert.equal(r.metrics.evaluations, r.metrics.iterations + 1)
  assert.ok(r.metrics.compliance_reduction_pct > 50)
  assert.equal(r.metrics.termination, 'plateau')
  assert.equal(r.metrics.converged, true)
  assert.equal(r.verification.passed, true)
  assert.equal(r.verification.quality.passed, true)
  assert.equal(r.verification.quality.dropped_cells, 0)
  assert.ok(r.verification.quality.threshold_volume_abs_error <= r.verification.quality.threshold_volume_tolerance)
  // Flat fields feed the grouped spec; filter radius defaulted to 2*h = 2*Lx/nx.
  assert.ok(Math.abs(r.spec.filter.radius - 2 * (2.0 / 32)) < 1e-12)
  assert.ok(Math.abs(r.mesh.h_ref - 2.0 / 32) < 1e-12)

  const td = r.verification.threshold_design
  const stl = r.verification.stl
  assert.ok(td.available)
  assert.ok(Math.abs(td.volume_fraction - stl.solid_volume_fraction) < 1e-12)
  assert.ok(Math.abs(stl.solid_volume_fraction - stl.solid_cells / (32 * 16)) < 1e-12)
  assert.equal(stl.watertight, true)
  assert.equal(stl.boundary_edges, 0)
  assert.equal(stl.nonmanifold_edges, 0)
  assert.equal(stl.nonmanifold_vertices, 0)
  assert.ok(stl.volume_relative_error <= 1e-5)
  assert.equal(r.verification.checks.volume_feasible, true)

  // history.csv has one row per evaluated design plus header.
  const csv = readFileSync(path.join(r.artifacts.dir, 'history.csv'), 'utf8').trim().split(/\r?\n/)
  assert.equal(csv.length, 1 + r.metrics.evaluations)
  assert.equal(
    csv[0],
    'iter,compliance,volume_fraction,grayness,max_change,lambda,residual_rel,energy_rel,reaction_sum',
  )
  const firstRow = csv[1].split(',')
  assert.equal(Number(firstRow[0]), 0)
  assert.ok(Math.abs(Number(firstRow[1]) - r.metrics.initial_compliance) < 1e-9)
  const lastRow = csv[csv.length - 1].split(',')
  assert.ok(Math.abs(Number(lastRow[1]) - r.metrics.final_compliance) < 1e-9)

  // manifest ↔ response consistency, hashes over actual bytes.
  const manifest = JSON.parse(readFileSync(r.artifacts.manifest_json, 'utf8'))
  assert.equal(manifest.metrics.final_compliance, r.metrics.final_compliance)
  assert.deepEqual(manifest.spec, r.spec)
  assert.equal(manifest.history.length, r.metrics.evaluations)
  assert.equal(manifest.history[r.metrics.best_iter].compliance, r.metrics.final_compliance)
  assert.equal(manifest.artifacts.length, 9)
  for (const entry of manifest.artifacts) {
    assert.equal(sha256(readFileSync(entry.path)), entry.sha256, entry.file)
  }

  // Independent readback with plain NumPy (not through topopt's verify path).
  const py = [
    'import json, os, struct, sys',
    'import numpy as np',
    'out = sys.argv[1]',
    'z = np.load(os.path.join(out, "topopt_result.npz"), allow_pickle=False)',
    'd = z["density"]',
    'npy = np.load(os.path.join(out, "density_final.npy"))',
    'mask = z["solid_mask"]',
    'with open(os.path.join(out, "design.stl"), "rb") as fh:',
    '    head = fh.read(84)',
    'ntri = struct.unpack("<I", head[80:84])[0]',
    'print(json.dumps({"keys": sorted(z.files), "shape": list(d.shape), "dtype": str(d.dtype),',
    '  "mean": float(d.mean()), "npy_equal": bool(np.array_equal(npy, d)),',
    '  "mask_dtype": str(mask.dtype), "mask_shape": list(mask.shape),',
    '  "history_len": int(z["history_iter"].size), "stl_ntri": ntri,',
    '  "stl_bytes_ok": os.path.getsize(os.path.join(out, "design.stl")) == 84 + 50 * ntri}))',
  ].join('\n')
  const probe = spawnSync('python', ['-c', py, r.artifacts.dir], {
    encoding: 'utf8',
    env: { ...process.env, PYTHONUTF8: '1' },
    timeout: 30_000,
  })
  assert.equal(probe.status, 0, probe.stderr || probe.stdout)
  const info = JSON.parse(probe.stdout.trim())
  assert.deepEqual(info.shape, [16, 32])
  assert.equal(info.dtype, 'float64')
  assert.equal(info.npy_equal, true)
  assert.equal(info.mask_dtype, 'uint8')
  assert.deepEqual(info.mask_shape, [16, 32])
  assert.ok(Math.abs(info.mean - r.metrics.volume_fraction) < 1e-12)
  assert.equal(info.history_len, r.metrics.evaluations)
  assert.equal(info.stl_ntri, stl.n_triangles)
  assert.equal(info.stl_bytes_ok, true)
  assert.ok(info.keys.includes('density'))
  assert.ok(info.keys.includes('solid_mask'))
  assert.ok(info.keys.includes('history_compliance'))
  assert.ok(existsSync(path.join(cwd, 'small-run')))
})

test('invalid specs fail early with structured errors/fixes and create no output directory', { timeout: 120_000 }, async () => {
  const session = newSession('invalid')
  const cases = [
    ['unknown top-level field', { nx: 20, ny: 10, nope: 1 }, 'UNKNOWN_FIELD'],
    ['filter radius below 1.5h', { mesh: { nx: 60, ny: 30 }, filter: { radius: 0.04 } }, 'FILTER_TOO_SMALL'],
    ['mesh above the 16000-element budget', { mesh: { nx: 200, ny: 100 } }, 'MESH_TOO_LARGE'],
    ['volume fraction above 1', { volume_fraction: 1.05 }, 'INVALID_SPEC'],
    ['3-D request through mesh.nz', { mesh: { nx: 20, ny: 10, nz: 8 } }, 'UNSUPPORTED_3D'],
    ['load snapped onto a fixed DOF', { mesh: { nx: 20, ny: 10 }, loads: [{ at: [0, 0.5], force: [0, -1] }] }, 'LOAD_ON_FIXED_NODE'],
    ['load outside the domain', { mesh: { nx: 20, ny: 10 }, loads: [{ at: [3, 0.5], force: [0, -1] }] }, 'LOAD_OUTSIDE_DOMAIN'],
    ['empty load list', { loads: [] }, 'INVALID_SPEC'],
    ['unknown support edge', { supports: [{ edge: 'middle' }] }, 'INVALID_SPEC'],
    ['duplicate mesh.nx / nx', { nx: 20, mesh: { nx: 30, ny: 10 } }, 'CONFLICTING_SPEC'],
    ['penalty out of range', { material: { penalty: 9 } }, 'INVALID_SPEC'],
    ['unknown filter type', { filter: { type: 'sensitivity', radius: 0.1 } }, 'UNSUPPORTED_FILTER'],
  ]
  for (const [label, spec, code] of cases) {
    const outDir = path.join(session.cwd, 'never-created')
    const r = await session.call('run', { spec, out_dir: outDir })
    assert.equal(r.ok, false, label)
    assert.equal(r.error?.code, code, `${label}: ${JSON.stringify(r.error)}`)
    assert.ok(typeof r.error.message === 'string' && r.error.message.length > 0, label)
    assert.ok(typeof r.error.fix === 'string' && r.error.fix.length > 0, `${label}: missing fix`)
    assert.equal(existsSync(outDir), false, `${label}: invalid spec must not create out_dir`)
    assert.ok(textOf(r).startsWith(`topopt: ${code}`), label)
  }
})

test('verify re-checks from disk and detects tampered artifacts and tampered manifest metrics', { timeout: 120_000 }, async () => {
  const { result: r } = await getSmall()
  const outDir = r.artifacts.dir
  const session = newSession('verify')

  const v1 = await session.call('verify', { out_dir: outDir })
  assert.equal(v1.ok, true, textOf(v1))
  assert.equal(v1.passed, true)
  assert.equal(v1.status, 'ok')
  assert.equal(v1.n_checks, 19)
  assert.equal(v1.errors.length, 0)
  for (const [name, ok] of Object.entries(v1.checks)) assert.equal(ok, true, name)
  assert.equal(v1.quality.passed, true)
  assert.ok(Math.abs(v1.recomputed.density.compliance - r.metrics.final_compliance) < 1e-9)
  assert.equal(v1.recomputed.density.compliance_rel_diff <= 1e-8, true)
  assert.equal(v1.recomputed.stl.watertight, true)
  assert.equal(v1.recomputed.stl.boundary_edges, 0)
  assert.equal(v1.recomputed.stl.nonmanifold_edges, 0)
  assert.equal(v1.recomputed.stl.nonmanifold_vertices, 0)
  assert.ok(Math.abs(v1.recomputed.threshold.compliance - r.verification.threshold_design.compliance) < 1e-9)

  // 1) Tamper an artifact: hash check must fail (size may or may not match).
  const pngPath = path.join(outDir, 'density_preview.png')
  const originalPng = readFileSync(pngPath)
  appendFileSync(pngPath, Buffer.from([0]))
  const v2 = await session.call('verify', { out_dir: outDir })
  assert.equal(v2.ok, true)
  assert.equal(v2.passed, false)
  assert.equal(v2.checks.artifact_hashes_match, false)
  assert.ok(v2.errors.length > 0)
  writeFileSync(pngPath, originalPng)

  // 2) Tamper manifest metrics only: manifest is not hashed, but the
  //    independent FEA recomputation must disagree.
  const manifestPath = path.join(outDir, 'manifest.json')
  const originalManifest = readFileSync(manifestPath, 'utf8')
  const tampered = JSON.parse(originalManifest)
  tampered.metrics.final_compliance *= 1.01
  tampered.metrics.compliance_reduction_pct += 1
  writeFileSync(manifestPath, JSON.stringify(tampered, null, 2))
  const v3 = await session.call('verify', { out_dir: outDir })
  assert.equal(v3.passed, false)
  assert.equal(v3.checks.density_compliance_recomputed, false)
  assert.ok(v3.errors.length > 0)
  writeFileSync(manifestPath, originalManifest)

  // 3) Missing run / missing argument are structured errors.
  const missing = await session.call('verify', { out_dir: 'no-such-run' })
  assert.equal(missing.ok, false)
  assert.equal(missing.error.code, 'MANIFEST_NOT_FOUND')
  assert.ok(missing.error.fix)
  const noArg = await session.call('verify', {})
  assert.equal(noArg.ok, false)
  assert.equal(noArg.error.code, 'INVALID_ARGUMENT')
})

test('spec_path, default topopt-out directory, non-empty guard and overwrite', { timeout: 120_000 }, async () => {
  const session = newSession('specpath')
  mkdirSync(path.join(session.cwd, 'specs'), { recursive: true })
  const spec = { name: 'via-file', nx: 32, ny: 16, volume_fraction: 0.4, iterations: 160 }
  writeFileSync(path.join(session.cwd, 'specs', 'via-file.json'), JSON.stringify(spec))

  const r1 = await session.call('run', { spec_path: 'specs/via-file.json' })
  assert.equal(r1.ok, true, textOf(r1))
  assert.equal(r1.spec.name, 'via-file')
  assert.ok(Math.abs(r1.metrics.volume_fraction - 0.4) <= 1e-6)
  assert.ok(r1.artifacts.dir.startsWith(path.join(session.cwd, 'topopt-out') + path.sep))
  assert.ok(path.basename(r1.artifacts.dir).startsWith('via-file-'))
  assert.ok(existsSync(path.join(r1.artifacts.dir, 'manifest.json')))
  assert.equal(r1.verification.passed, true)
  assert.ok(textOf(r1).includes('verification: PASS'))

  // A second default-out_dir call must get a fresh directory, not overwrite.
  const r2 = await session.call('run', { spec_path: 'specs/via-file.json' })
  assert.equal(r2.ok, true, textOf(r2))
  assert.notEqual(r2.artifacts.dir, r1.artifacts.dir)

  // A non-empty out_dir is refused unless overwrite:true.
  const blocked = await session.call('run', { spec_path: 'specs/via-file.json', out_dir: r1.artifacts.dir })
  assert.equal(blocked.ok, false)
  assert.equal(blocked.error.code, 'OUT_DIR_NOT_EMPTY')
  const forced = await session.call('run', { spec_path: 'specs/via-file.json', out_dir: r1.artifacts.dir, overwrite: true })
  assert.equal(forced.ok, true, textOf(forced))
  assert.equal(forced.artifacts.dir, r1.artifacts.dir)
  assert.equal(forced.verification.passed, true)

  // spec and spec_path are mutually exclusive; missing files are explained.
  const conflict = await session.call('run', { spec: { nx: 20, ny: 10 }, spec_path: 'specs/via-file.json' })
  assert.equal(conflict.ok, false)
  assert.equal(conflict.error.code, 'INVALID_ARGUMENT')
  const missing = await session.call('run', { spec_path: 'specs/nope.json' })
  assert.equal(missing.ok, false)
  assert.equal(missing.error.code, 'SPEC_NOT_FOUND')
})

test('unstable or contradictory models are rejected: MODEL_SINGULAR and NO_LOAD leave no run dir', { timeout: 60_000 }, async () => {
  const session = newSession('models')
  const mech = await session.call('run', {
    spec: { mesh: { nx: 20, ny: 10 }, supports: [{ edge: 'left', dofs: ['ux'] }] },
    out_dir: 'mech',
  })
  assert.equal(mech.ok, false)
  assert.equal(mech.error.code, 'MODEL_SINGULAR')
  assert.ok(mech.error.fix)
  assert.equal(existsSync(path.join(session.cwd, 'mech')), false)

  const cancel = await session.call('run', {
    spec: {
      mesh: { nx: 20, ny: 10 },
      loads: [
        { at: [2.0, 0.5], force: [0, -1] },
        { at: [2.0, 0.5], force: [0, 1] },
      ],
    },
    out_dir: 'cancel',
  })
  assert.equal(cancel.ok, false)
  assert.equal(cancel.error.code, 'NO_LOAD')
  assert.ok(cancel.error.fix)
  assert.equal(existsSync(path.join(session.cwd, 'cancel')), false)
})

test('render produces a compact decision summary and a stable error line', async () => {
  const { result } = await getSmall()
  const summary = textOf(result)
  for (const needle of [
    'topopt: run small-run',
    'compliance:',
    'C/C_solid=',
    'C/C_uniform_vf=',
    'volume=',
    `iterations=${result.metrics.iterations}`,
    'verification: PASS',
    'STL: watertight=true',
    'artifacts:',
    'manifest_json:',
    'caveats:',
  ]) {
    assert.ok(summary.includes(needle), `summary missing ${needle}`)
  }
  assert.ok(!summary.includes('"density":'), 'summary must not inline the dense array')
  assert.ok(summary.length < 8000)

  const errorLine = textOf({ ok: false, error: { code: 'FILTER_TOO_SMALL', message: 'radius too small', fix: 'use 2h' } })
  assert.equal(errorLine, 'topopt: FILTER_TOO_SMALL — radius too small. use 2h.')
  assert.ok(textOf(null).includes('ERROR — no result.'))
  assert.ok(textOf({ ok: true, op: 'verify', passed: true, checks: { a: true }, recomputed: {} }).includes('verify PASS'))
})

test('regression P1: under-converged 16x8 run fails the threshold quality gate (run and verify)', { timeout: 60_000 }, async () => {
  const session = newSession('quality')
  const r = await session.call('run', {
    nx: 16,
    ny: 8,
    volume_fraction: 0.4,
    iterations: 8,
    plateau_window: 0,
    out_dir: 'underconverged',
  })
  // The run completes and leaves its arrays on disk for diagnosis, but it must
  // NOT be reported as a verified / ok design.
  assert.equal(r.ok, true, textOf(r))
  assert.equal(r.status, 'quality_failed')
  assert.equal(r.verification.passed, false)
  assert.equal(r.metrics.termination, 'max_iter')
  assert.equal(r.metrics.converged, false)
  assert.equal(Object.keys(r.verification.checks).length, 15)
  const qualityChecks = [
    'optimization_converged',
    'threshold_no_cells_dropped',
    'threshold_volume_feasible',
    'threshold_compliance_reasonable',
    'threshold_connectivity_ok',
  ]
  const consistencyChecks = [
    'volume_feasible',
    'compliance_reduced',
    'equilibrium',
    'energy_consistent',
    'stl_watertight',
    'stl_volume_match',
    'threshold_analysis_ok',
    'npz_roundtrip',
    'density_recompute_matches',
    'artifact_files_present',
  ]
  for (const name of qualityChecks) assert.equal(r.verification.checks[name], false, name)
  for (const name of consistencyChecks) assert.equal(r.verification.checks[name], true, name)

  // The repro numbers from the independent verification report.
  const q = r.verification.quality
  assert.equal(q.passed, false)
  assert.equal(q.dropped_cells, 20)
  assert.equal(r.verification.stl.raw_solid_cells, 36)
  assert.equal(r.verification.stl.solid_cells, 16)
  assert.equal(r.verification.stl.connected_components_raw, 3)
  assert.ok(Math.abs(r.verification.stl.solid_volume_fraction - 0.125) < 1e-12)
  assert.ok(Math.abs(q.threshold_volume_fraction - 0.125) < 1e-12)
  assert.ok(Math.abs(q.threshold_volume_tolerance - 0.04) < 1e-12)
  assert.ok(q.threshold_volume_abs_error > q.threshold_volume_tolerance)
  assert.ok(r.verification.threshold_design.compliance > 1e9)
  assert.ok(r.verification.threshold_design.compliance / r.baselines.solid_compliance > 1e6)
  assert.equal(q.connectivity.support_touched, true)
  assert.equal(q.connectivity.loads_touched, false)
  assert.equal(q.connectivity.ok, false)

  // Top-level warnings explain every failed gate (not silent).
  assert.equal(q.issues.length, 5)
  assert.equal(r.warnings.length, 5)
  for (const needle of [
    'did not converge',
    'dropped 20 of 36',
    'volume fraction 0.125',
    'structurally degraded',
    'load path broken',
  ]) {
    assert.ok(r.warnings.some((w) => w.includes(needle)), needle)
  }

  // Manifest mirrors the non-ok status and the quality block.
  const manifest = JSON.parse(readFileSync(r.artifacts.manifest_json, 'utf8'))
  assert.equal(manifest.status, 'quality_failed')
  assert.equal(manifest.verification.passed, false)
  assert.equal(manifest.verification.quality.passed, false)
  assert.equal(manifest.verification.quality.dropped_cells, 20)
  assert.ok(manifest.warnings.length > 0)

  // op:"verify" must report the same failure from disk (not 19/19 PASS).
  const v = await session.call('verify', { out_dir: 'underconverged' })
  assert.equal(v.ok, true, textOf(v))
  assert.equal(v.passed, false)
  assert.equal(v.status, 'quality_failed')
  assert.equal(v.n_checks, 19)
  for (const name of qualityChecks) assert.equal(v.checks[name], false, name)
  const verifyConsistencyChecks = [
    'artifacts_present',
    'artifact_hashes_match',
    'npz_keys_shape',
    'density_in_unit_range',
    'density_compliance_recomputed',
    'density_volume_matches',
    'density_residual_ok',
    'history_consistent',
    'threshold_mask_matches_rule',
    'stl_watertight',
    'stl_matches_manifest',
    'stl_volume_matches_mask',
    'threshold_compliance_recomputed',
    'threshold_volume_matches',
  ]
  for (const name of verifyConsistencyChecks) assert.equal(v.checks[name], true, name)
  assert.equal(v.quality.passed, false)
  assert.equal(v.quality.dropped_cells, 20)
  assert.ok(v.quality.issues.length >= 5)
  assert.ok(v.errors.length >= 5)
  assert.ok(textOf(v).includes('topopt: verify FAIL'))
  assert.ok(textOf(v).includes('threshold_connectivity_ok'))
})
