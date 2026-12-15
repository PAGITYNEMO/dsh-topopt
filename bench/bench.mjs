/**
 * Benchmark the synchronous 2-D path through the real tool boundary.
 *
 *   node bench/bench.mjs                 # default + 160x80 studies + quality-gate repro
 *   node bench/bench.mjs --quick         # only a 60x30 smoke timing
 *
 * Artifacts are written under bench/out/.  Each run is followed by op:"verify".
 * A run that fails the threshold-geometry quality gate (e.g. the 16x8
 * under-converged repro) prints status=quality_failed and verify=FAIL; that
 * is an expected demonstration, not a benchmark failure.
 */
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { performance } from 'node:perf_hooks'

import { executeTopopt, render } from '../lib/tool.js'

const here = path.dirname(fileURLToPath(import.meta.url))
const pluginRoot = path.resolve(here, '..')
const outRoot = path.join(pluginRoot, 'bench', 'out')
mkdirSync(outRoot, { recursive: true })

const quick = process.argv.includes('--quick')
const cases = quick
  ? [
      { id: '60x30', spec: { name: 'cantilever-60x30', mesh: { nx: 60, ny: 30 } } },
    ]
  : [
      { id: 'default-120x60', spec: { name: 'cantilever-120x60' } },
      {
        // auto 2h radius (0.025).  With the default max_iter=160 this stops at
        // max_iter and is not converged (quality_failed); max_iter=300 lets it
        // plateau at iter 174 in ~33 s.
        id: 'mesh-160x80',
        spec: {
          name: 'cantilever-160x80',
          mesh: { nx: 160, ny: 80 },
          optimizer: { max_iter: 300 },
        },
      },
      {
        id: 'mesh-160x80-fixed-rmin',
        // Hold the 120x60 physical filter radius fixed (0.033333 = 2.67h here),
        // as in the prototype mesh study, for an apples-to-apples comparison.
        spec: {
          name: 'cantilever-160x80-fixed-rmin',
          mesh: { nx: 160, ny: 80 },
          filter: { radius: 0.03333333333333333 },
        },
      },
      {
        // P1 regression from the independent verification report: the filtered
        // field is feasible (V=0.4) but the threshold mask collapses to
        // V=0.125 with 20 dropped cells and C=6.25e9; verification must FAIL.
        id: 'quality-gate-16x8',
        spec: {
          name: 'underconverged-16x8',
          mesh: { nx: 16, ny: 8 },
          volume_fraction: 0.4,
          optimizer: { max_iter: 8, plateau_window: 0 },
        },
      },
    ]

const exec = (cwd) => ({
  agent: { session: { id: 'bench', header: { cwd } } },
  signal: new AbortController().signal,
})

const rows = []
for (const item of cases) {
  const outDir = path.join(outRoot, item.id)
  // Avoid recursive fs.rmSync on this workspace: Node 24.12 on this host
  // hits a fail-fast exception there.  overwrite:true reuses topopt's own
  // artifact names safely.
  const t0 = performance.now()
  const result = await executeTopopt(
    { op: 'run', args: { spec: item.spec, out_dir: outDir, overwrite: true } },
    exec(pluginRoot),
  )
  const wall = (performance.now() - t0) / 1000
  if (!result.ok) {
    console.error(render(null, result)[0].text)
    process.exitCode = 1
    continue
  }
  const t1 = performance.now()
  const verify = await executeTopopt({ op: 'verify', args: { out_dir: outDir } }, exec(pluginRoot))
  const verifyWall = (performance.now() - t1) / 1000
  const m = result.metrics
  const stl = result.verification.stl
  rows.push({
    id: item.id,
    mesh: `${m.evaluations - 1} iter`,
    termination: m.termination,
    C_init: m.initial_compliance,
    C_final: m.final_compliance,
    reduction_pct: m.compliance_reduction_pct,
    C_over_solid: m.compliance_ratio_to_solid,
    C_over_uniform: m.compliance_ratio_to_uniform_vf,
    volume: m.volume_fraction,
    grayness: m.grayness,
    threshold_C: result.verification.threshold_design.compliance,
    threshold_V: result.verification.threshold_design.volume_fraction,
    triangles: stl.n_triangles,
    boundary_edges: stl.boundary_edges,
    nonmanifold_edges: stl.nonmanifold_edges,
    watertight: stl.watertight,
    status: result.status,
    verification: result.verification.passed && verify.ok && verify.passed,
    verify_status: verify.ok ? verify.status : null,
    failed_checks: Object.entries(result.verification.checks)
      .filter(([, ok]) => !ok)
      .map(([name]) => name),
    quality: {
      passed: result.verification.quality.passed,
      dropped_cells: result.verification.quality.dropped_cells,
      threshold_volume_fraction: result.verification.quality.threshold_volume_fraction,
      threshold_volume_tolerance: result.verification.quality.threshold_volume_tolerance,
      threshold_compliance_ratio_to_solid: result.verification.quality.threshold_compliance_ratio_to_solid,
    },
    wall_s: wall,
    verify_s: verifyWall,
    out_dir: outDir,
  })
  console.log(
    `${item.id}: C ${m.initial_compliance.toFixed(3)} -> ${m.final_compliance.toFixed(3)} `
    + `(${m.compliance_reduction_pct.toFixed(2)}%), V=${m.volume_fraction.toFixed(6)}, `
    + `iter=${m.iterations} (${m.termination}, converged=${m.converged}), wall=${wall.toFixed(2)} s, `
    + `status=${result.status}, verify=${verify.passed ? 'PASS' : 'FAIL'} (${verifyWall.toFixed(2)} s), `
    + `watertight=${stl.watertight}`
    + (result.verification.quality.passed ? '' : `, quality issues: ${result.verification.quality.issues.length}`),
  )
}

console.log('\nSUMMARY_JSON')
console.log(JSON.stringify(rows, null, 2))
