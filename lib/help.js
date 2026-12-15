/** Full usage text returned by topopt op:"help". */

export const HELP_TEXT = `topopt — 2-D SIMP topology optimisation (dsh-topopt 0.1.0)

Given a rectangular 2-D design domain, a mesh, plane-stress material, whole-edge supports,
point loads and a volume-fraction target, minimise compliance C = F^T u with the SIMP
material interpolation, a cone density filter and optimality-criteria (OC) updates.
Returns compact metrics + verification and writes density PNG/NPZ, a thresholded STL,
history CSV and manifest.json.  Call op:"help" for this text; op:"run" and op:"verify"
are the working ops.

OPS
  run     Solve one 2-D SIMP problem.  args: {spec?, spec_path?, out_dir?, overwrite?, run_id?};
          args may instead be the spec fields inline (shortcut form).
  verify  Re-check a completed run from disk: artifact hashes, NPZ round-trip, FEA recompute
          for the filtered density and the binary threshold mask, STL readback watertightness.
          args: {out_dir}.  Does not re-run the optimizer.
  help    This text.

SPEC (all fields optional; no spec = default 120x60 cantilever)
  name                    label used in plots/manifest (default "cantilever"); not a path
  domain                  {Lx:2.0, Ly:1.0, thickness:1.0}  positive, consistent user units
  mesh                    {nx:120, ny:60}  4<=nx,ny<=400 and nx*ny<=16000; 3-D is rejected
  material                {E:1.0, nu:0.3, penalty:3.0, Emin_ratio:1e-9}
                          E>0, 0<=nu<0.5, penalty 1..6, 0<Emin_ratio<0.1; Emin = E*Emin_ratio
  supports                [{edge:"left"|"right"|"top"|"bottom", dofs:["ux","uy"]}] (default: left, both)
                          whole-edge supports only; dofs is any non-empty subset of ux, uy
  loads                   [{at:[x,y], force:[Fx,Fy]}] point loads snapped to the nearest node;
                          default at (Lx, Ly/2) with force (0,-1); must be inside/on the domain
  volume_fraction         0<V*<1, measured on the FILTERED density rho (default 0.5)
  filter                  {type:"density", radius:<physical length>}; default radius = 2*h where
                          h = max(Lx/nx, Ly/ny).  radius must be >= 1.5*h (hard error below that).
  optimizer               {max_iter:160, move:0.2, tol:0.002, patience:8, plateau_window:20,
                           plateau_rtol:0.0005, x_min:0.001, x_max:1.0, bisection_steps:80}
                          Stops at max_iter, when max|x_new-x| < tol for patience updates, or when
                          the last plateau_window designs improved C by <= plateau_rtol (and volume
                          is feasible).  plateau_window:0 disables the plateau stop.
  stl_threshold           0<value<1, default 0.5: solid_mask = (rho >= stl_threshold)
  keep_largest_component  true|false, default true: keep only the largest 4-connected solid island

  Flat synonyms: Lx, Ly, thickness, nx, ny, E, E0, nu, penal, penalty, Emin_ratio, iterations,
  filter_radius, move, tol, patience, plateau_window, plateau_rtol, x_min, x_max.  Do not set
  the same leaf twice (grouped field + flat synonym = CONFLICTING_SPEC).  Unknown keys are errors.
  Explicit 3-D fields (mesh.nz, domain.Lz, nz, Lz, dim:3) return UNSUPPORTED_3D: v0.1 is 2-D only.

RUN ARGS (the tool args wrapper)
  spec         the spec object above (omit for the full default cantilever)
  spec_path    path to a JSON spec file, relative to the session cwd; exclusive with spec
  out_dir      output directory, relative to the session cwd; default <cwd>/topopt-out/<run_id>/
  overwrite    default false: a non-empty out_dir is refused (OUT_DIR_NOT_EMPTY);
               true: overwrite topopt's own artifact filenames there (other files are not touched)
  run_id       optional label matching [A-Za-z0-9][A-Za-z0-9._-]{0,63}

EXAMPLE (grouped spec)
  topopt({op:"run", args:{spec:{
    "name":"cantilever-120x60",
    "domain":{"Lx":2,"Ly":1,"thickness":1},
    "mesh":{"nx":120,"ny":60},
    "material":{"E":1,"nu":0.3,"penalty":3,"Emin_ratio":1e-9},
    "supports":[{"edge":"left","dofs":["ux","uy"]}],
    "loads":[{"at":[2,0.5],"force":[0,-1]}],
    "volume_fraction":0.5,
    "filter":{"radius":0.0333333},
    "optimizer":{"max_iter":160}
  }}})

  Shortcut (inline flat fields; filter radius defaults to 2h):
  topopt({op:"run", args:{nx:60, ny:30, volume_fraction:0.4, iterations:40,
                          out_dir:"topopt-out/small"}})

  Verify a run:
  topopt({op:"verify", args:{out_dir:"topopt-out/cantilever-..."}})

MODEL / UNITS
  Q4 plane-stress elements (2x2 Gauss), small-strain linear elasticity.  E_e = Emin + rho_e^penalty *
  (E - Emin); rho = D^-1 W x with cone weights max(0, radius - distance) on element centroids;
  volume fraction = mean(rho).  Objective C = F^T u (external work).  Units are the user's
  consistent units (E, force, length); no conversion is applied.  Geometry is the rectangle
  [0,Lx] x [0,Ly] extruded through thickness in z.  A point load snaps to the nearest node and
  is rejected (LOAD_ON_FIXED_NODE) if a nonzero component lands on a fixed DOF.  Supports that
  leave a mechanism are rejected as MODEL_SINGULAR.

WHAT YOU GET (run response; full detail in manifest.json)
  ok, run_id, status ("ok" | "quality_failed" | "verification_failed"), spec, mesh, baselines,
  metrics, verification {passed, checks, quality, stl, threshold_design, npz}, artifacts,
  warnings, caveats, elapsed_s.  status="ok" only when verification.passed=true.
  metrics: initial_compliance (x=vf penalised gray start), final_compliance (filtered rho),
  compliance_reduction_pct = 100*(1 - C_final/C_init), compliance_ratio_to_solid,
  compliance_ratio_to_uniform_vf (uniform real material at modulus vf*E, same volume),
  compliance_ratio_to_initial, volume_fraction, volume_target, volume_abs_error,
  grayness = 4*mean(rho(1-rho)), gray_fraction_0.05_0.95, near_binary_fraction,
  residual_rel, energy_rel, reaction_sum, iterations (OC updates), evaluations (= iter+1),
  best_iter, termination ("plateau" | "change_tol" | "max_iter"), converged (plateau diagnostic,
  not a KKT certificate), plateau_rel_change, last_max_change, elapsed_s.  The returned design is
  the lowest-compliance evaluated design (best_iter), not always the last evaluation.

  verification.checks (run; 15 = 10 consistency + 5 threshold-geometry quality):
    consistency: volume_feasible, compliance_reduced, equilibrium, energy_consistent,
      stl_watertight, stl_volume_match, threshold_analysis_ok, npz_roundtrip,
      density_recompute_matches, artifact_files_present
    quality gate (also in verification.quality): optimization_converged,
      threshold_no_cells_dropped, threshold_volume_feasible,
      threshold_compliance_reasonable, threshold_connectivity_ok
    verification.passed = all(15 checks) = consistency AND quality.
    Quality gate (generous safety net, not a design/optimality criterion):
      converged=true (termination plateau or change_tol; max_iter does NOT pass);
      keep_largest_component dropped 0 cells;
      abs(V_threshold - V*) <= max(0.03, 0.10*V*);
      C_threshold / C_solid <= 100;
      threshold solid touches a support boundary, covers every load node, and every
      solid cell is connected to a support boundary.
    A failed gate keeps ok=true and the arrays/artifacts on disk, but sets
    verification.passed=false, status="quality_failed" (or "verification_failed" if a
    consistency check also fails), and appends readable warnings.  Do not present such an
    STL as a verified design.  verify recomputes the same quality gate from disk.
  verification.quality: passed, checks, converged, termination, threshold_available,
    dropped_cells, raw_solid_cells, connected_components_raw, threshold_volume_fraction,
    threshold_volume_abs_error, threshold_volume_tolerance, threshold_compliance,
    threshold_compliance_ratio_to_solid, threshold_compliance_ratio_limit_to_solid,
    connectivity {ok, support_touched, support_nodes_solid, loads_touched,
    loads_connected_to_support, all_solid_connected_to_support, solid_node_components,
    load_nodes}, issues[].
  verification.stl: threshold, solid_cells, threshold_volume_fraction,
    connected_components_raw, kept_largest_component, dropped_cells, n_triangles, n_vertices,
    boundary_edges, nonmanifold_edges, nonmanifold_vertices, bad_orientation_pairs, oriented,
    watertight, signed_volume, expected_volume, volume_relative_error, euler_characteristic,
    validation_readback, sha256, file_bytes, written.  Values are from re-reading design.stl.
  verification.threshold_design: compliance / volume_fraction / residual_rel of the binary
    threshold mask, recomputed with the same Q4 model.  This is a DIFFERENT design from rho.
  verification.npz: keys, shapes, dtypes, roundtrip, recomputed_compliance, compliance_rel_diff.

ARTIFACTS (in out_dir)
  density_preview.png    annotated preview: filtered density (white=material), blue threshold
                         contour, green support edges, red load arrows (matplotlib; y up)
  density_raw.png        8-bit grayscale density, nearest-upscaled, physical y up
  convergence.png        compliance (log), volume fraction and grayness history
  density_final.npy      float64 (ny,nx) filtered density; row 0 = y=0, col 0 = x=0
  design_variables.npy   float64 (ny,nx) raw design variables x
  solid_mask.npy         uint8 (ny,nx) threshold mask (rho>=stl_threshold, largest island)
  topopt_result.npz      density, design_variables, solid_mask, history_iter,
                         history_compliance, history_volume_fraction, history_grayness,
                         history_max_change, history_residual_rel, meta_* scalars
  history.csv            iter, compliance, volume_fraction, grayness, max_change, lambda,
                         residual_rel, energy_rel, reaction_sum
  design.stl             binary STL: voxel-extruded threshold solid, x in [0,Lx], y in [0,Ly],
                         z in [0,thickness]; only written when the readback is watertight
  manifest.json          full spec, mesh, filter, snapped loads, baselines, metrics,
                         verification, history, artifact bytes+sha256, environment

  If the threshold STL fails the watertight readback, design.stl is removed, ok stays true but
  status="verification_failed" / verification.passed=false and a warning says so.  Density
  artifacts remain valid; try another stl_threshold or a finer mesh.  If the run did not
  converge or the threshold geometry fails the quality gate (e.g. keep_largest dropped cells,
  threshold volume far from V*, exploded threshold compliance, load path broken), status is
  "quality_failed" and warnings explain which gates failed; the arrays remain on disk for
  diagnosis but verification.passed=false.  Increase max_iter / fix the mesh or threshold.

BOUNDARIES / HONESTY (v0.1, experimental)
  - 2-D plane stress only: Q4, 2x2 Gauss, single material, single load case, rectangular domain,
    whole-edge supports, point loads, small strain.  3-D is not exposed (the 3-D prototype was
    coarse, gray and threshold-sensitive; research only).  No stress / buckling / fatigue /
    thermal / manufacturing constraints.  No passive/void regions, no Heaviside projection,
    no multiple load cases, no distributed/pressure loads.
  - Local optimum from a uniform initial design; no global guarantee.  "converged" is a
    compliance plateau + feasible volume, not a KKT certificate.
  - Mesh-dependent: filter radius is in physical units and must be >= 1.5*h (2*h default).
    The prototype's rmin=1*h produced checkerboards and a non-manifold STL.  Holding
    rmin=0.033333 fixed, 120x60 -> 160x80 changes final C by +1.02% in the reference study;
    with the auto 2h default the 160x80 radius is 0.025 (a different problem), not a mesh study.
    Do not claim mesh independence.
  - Gray boundary cells remain (grayness ~0.14 at default).  Thresholding to a binary mask
    changes both volume fraction and compliance; report the two separately.
  - design.stl is a stair-step voxel extrusion (not a smooth B-rep).  It is not a
    manufacturing certificate and dsh-brep.import does not accept STL.  "Watertight" means
    closed, oriented, vertex-manifold on readback float32 coordinates.
  - Synchronous budget: nx*ny <= 16000, max_iter <= 300; tool timeout 240 s (worker 225 s).
    There is no background-job handle in v0.1.  Measured here: default 120x60 plateau-stops at
    iter 109 in ~12-14 s; 160x80 at the auto 2h radius with max_iter=300 plateau-stops at
    iter 174 in ~33 s (with max_iter=160 it hits max_iter -> quality_failed, not converged);
    160x80 with rmin=0.033333 fixed plateau-stops at iter 98 in ~22 s.
  - verify checks 19 items: the 14 consistency recomputations plus the 5 quality gates above
    (recomputed from disk: dropped cells, threshold volume, threshold compliance, support/load
    connectivity, and the manifest's converged/termination fields).  A failed gate makes
    verify return passed=false with status "quality_failed" and the same issues in errors.
  - Only out_dir is written.  Default is <cwd>/topopt-out/<run_id>/.  A non-empty out_dir is
    refused unless overwrite:true; overwrite only replaces topopt's own artifact filenames.

ERROR CODES (response: {ok:false, error:{code,message,fix?}})
  INVALID_SPEC, UNKNOWN_FIELD, CONFLICTING_SPEC, UNSUPPORTED_3D, MESH_TOO_LARGE,
  FILTER_TOO_SMALL, UNSUPPORTED_FILTER, UNSUPPORTED_LOAD, LOAD_OUTSIDE_DOMAIN,
  LOAD_ON_FIXED_NODE, NO_LOAD, MODEL_SINGULAR, NUMERICAL_ERROR, SPEC_NOT_FOUND,
  INVALID_ARGUMENT, OUT_DIR_NOT_EMPTY, OUT_DIR_INVALID, MANIFEST_NOT_FOUND,
  MANIFEST_UNSUPPORTED, UNKNOWN_OP, TIMEOUT, ABORTED, BACKEND_UNAVAILABLE,
  BACKEND_FAILED, INTERNAL_ERROR.
`
