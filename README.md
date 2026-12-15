# dsh-topopt · 逆设计 / 拓扑优化

**2D SIMP 拓扑优化：给设计域、支撑、点载荷和体积分数，反求材料应该摆在哪。** 一个工具 `topopt`（`run` / `verify` / `help`）；Worker 用 NumPy + SciPy 在 CPU 上解 Q4 平面应力 FEA、锥形密度过滤、SIMP 材料插值与 OC 更新，写出密度预览 PNG、NPZ、阈值 STL、history CSV 和 manifest.json，并把**可复核的 verification metrics** 一起返回。`verify` 可以只读文件独立重算，不重新优化。

包名 `@local/dsh-topopt`，版本 `0.1.0`，工具名 `topopt`；适配 DSH `0.3.0-rc.2` 或兼容的 `0.3.x`（`engines.dsh: ^0.3.0-rc.2`）。

> 实验级 2D 工具：**不是**制造认证、**不是**工业级拓扑优化器、**不做** 3D。STL 是体素挤出的阶梯面，不是 B-rep。连续 SIMP 密度场和阈值化后的实际几何性能不同，下文两种数字都分开列出。
>
> **`verification.passed` 是“自洽性 + 阈值几何质量”双门槛**：不仅要求数字/文件互相一致，还要求 `converged=true`、阈值 mask 没被 `keep_largest_component` 丢单元、阈值体积接近 `V*`、阈值柔度不爆炸、且阈值实体从支撑到载荷连通。门槛失败时 `ok` 仍为 true（数组/STL 留在磁盘供诊断），但 `verification.passed=false`、`status="quality_failed"`（或 `verification_failed`）、`warnings` 写明原因；`verify` 会重算同样的门槛并返回 `passed=false`。默认 120×60 run 仍然 PASS。详见 §3.2。

## 安装（从 GitHub）

要求 DSH `0.3.0-rc.2` 或兼容的 `0.3.x`，以及带 NumPy、SciPy 的 Python 3
（在 Windows / Python 3.11.3 / NumPy 2.4.4 / SciPy 1.17.1 上验证）：

```powershell
python -m pip install -r requirements.txt
# 可选：带标注的密度预览和收敛图
python -m pip install matplotlib==3.11.2
dsh plugin --profile desktop add github:PAGITYNEMO/dsh-topopt
```

也可以在 **插件 → 添加插件** 中输入 `https://github.com/PAGITYNEMO/dsh-topopt`，
安装后点**立即启用**。若 DSH 默认找到的 Python 未安装依赖，把启动 DSH 环境中的
`DSH_TOPOPT_PYTHON` 设为该解释器的绝对路径。也可克隆仓库后用 DSH 插件页从本地目录安装，
或向代理请求 `plugin_manager action=install_bundle target="<绝对路径>"`。

---

## 1. 快速开始

```js
// 完整用法 / 字段 / 限制（纯本地文本，不需要 Python）
topopt({ op: "help" })

// 默认算例：120×60 悬臂、V*=0.5、rmin=2h、最多 160 次迭代
topopt({ op: "run", args: {} })
// → 写到 <session cwd>/topopt-out/cantilever-YYYYMMDD-HHMMSS-xxxx/

// 指定输出目录
topopt({ op: "run", args: { out_dir: "topopt-out/cantilever-a" } })

// 自定义 spec（完整 grouped 写法；所有字段可省略）
topopt({ op: "run", args: { spec: {
  name: "cantilever-120x60",
  domain: { Lx: 2.0, Ly: 1.0, thickness: 1.0 },
  mesh: { nx: 120, ny: 60 },
  material: { E: 1.0, nu: 0.3, penalty: 3.0, Emin_ratio: 1e-9 },
  supports: [{ edge: "left", dofs: ["ux", "uy"] }],
  loads: [{ at: [2.0, 0.5], force: [0.0, -1.0] }],
  volume_fraction: 0.5,
  filter: { type: "density", radius: 0.0333333 },
  optimizer: { max_iter: 160 }
}, out_dir: "topopt-out/my-run" } })

// 简写：扁平字段直接放进 args（不需要 spec 包一层）
topopt({ op: "run", args: {
  nx: 60, ny: 30, volume_fraction: 0.4, iterations: 40, out_dir: "topopt-out/small"
} })

// 只读复核某一次 run（hash、NPZ 回读、FEA 重算、STL 回读）
topopt({ op: "verify", args: { out_dir: "topopt-out/my-run" } })
```

`args.spec` 可以整体省略（用默认悬臂），也可以传 `args.spec_path` 指向相对于 session cwd 的 JSON 文件。`examples/` 里有三份可直接用的 spec：

- [`examples/cantilever-120x60.json`](./examples/cantilever-120x60.json) — 主算例（显式 `radius = 0.033333`）。
- [`examples/cantilever-160x80-fixed-rmin.json`](./examples/cantilever-160x80-fixed-rmin.json) — 固定物理 `rmin=0.033333` 的加密对照（不是自动 2h）。
- [`examples/small-60x30.json`](./examples/small-60x30.json) — 60×30 快速算例（自动 `rmin=2h=0.13333`，默认 160 次上限；实测 93 iter plateau、~3–4 s、PASS）。

`run` 只写 `out_dir`（缺省 `<cwd>/topopt-out/<run_id>/`）。**非空 `out_dir` 默认拒绝**（`OUT_DIR_NOT_EMPTY`）；传 `args.overwrite: true` 才会覆盖 topopt 自己的产物文件名（其它文件不动）。`run_id` 可选，匹配 `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`；不传时用 spec 名 + UTC 时间戳 + 随机后缀。

---

## 2. 输入：你在建模什么

### 2.1 物理模型

- **2D 平面应力**、小变形线弹性、各向同性单材料；结构化 **Q4 双线性单元**，2×2 Gauss 积分。矩形域 `[0,Lx]×[0,Ly]`，沿 z 挤出厚度 `thickness`。
- 边界条件：**整条边**固支/滑支（`edge: left|right|top|bottom`，`dofs` 是 `["ux"]`、`["uy"]` 或两者；默认左边界 `ux+uy` 全固支）。不支持局部支撑窗、弹性支撑。
- 载荷：**点载荷**，吸附到最近节点（在一个单元内）；`at` 必须落在设计域内/边界上。非零分量落在被固定的 DOF 上会报 `LOAD_ON_FIXED_NODE`；只固定 `ux` 的滑支 + 竖向力是允许的。可以多个点载同时作用。
- 目标：`min C(x) = Fᵀu`，满足 `K(ρ)u = F` 与过滤后体积 `mean(ρ) = V*`。`ρ = D⁻¹W x` 是物理密度（过滤后），`x` 是设计变量。
- 材料插值（SIMP）：`E_e = Emin + ρ_e^p (E − Emin)`，`Emin = E·Emin_ratio`，默认 `p=3`、`Emin_ratio=1e-9`。
- 过滤：锥形密度权重 `W_ij = max(0, rmin − ‖c_i − c_j‖)`（单元形心欧氏距离），`D_i = Σ_j W_ij`。`rmin` 是**物理长度**，不是单元数。
- 灵敏度：解析伴随（自伴随问题），`∂C/∂ρ_e = −p ρ_e^(p−1)(E−Emin) u_eᵀK_e u_e`，再链式过过滤矩阵；体积梯度同样链式。不做自动微分、无随机性。
- 更新：经典 OC（optimality criteria）+ 对体积乘子二分，`move=0.2`，`x ∈ [x_min, x_max]`。从均匀初值 `x ≡ V*` 出发。

**单位**：完全由用户保持一致（`E`、`F`、长度同一套单位）。工具不做单位换算。长度（`Lx,Ly,thickness,radius`）决定几何与过滤；`E` 与载荷按线弹性比例缩放 compliance。默认 `E=1, F=1, Lx=2, Ly=1, thickness=1`，所以 `C=Fᵀu` 是无量纲能量。

**数组约定**：`ρ`、`x`、`solid_mask` 形状都是 `(ny, nx)`；**行 0 = y=0（下边），列 0 = x=0（左边）**。PNG 预览按物理 y 向上显示（`origin="lower"`）；`density_raw.png` 也是 y-up。STL 坐标 `x∈[0,Lx]`、`y∈[0,Ly]`、`z∈[0,thickness]`。

### 2.2 spec 字段

下表是 **grouped** 写法（推荐，字段名和 `op:"help"` 一致）。所有字段都可省略：空 spec 即默认 120×60 悬臂。

| 字段 | 默认 | 允许范围 / 说明 |
|---|---|---|
| `name` | `"cantilever"` | 字符串，仅作标题/run 标签，**不是路径**；空白压缩、截到 120 字符 |
| `domain` | `{Lx:2.0, Ly:1.0, thickness:1.0}` | 三个正有限数；任意长宽比（结果受 `h=max(Lx/nx,Ly/ny)` 与过滤半径影响） |
| `mesh` | `{nx:120, ny:60}` | 整数，`4 ≤ nx,ny ≤ 400`，且 **`nx*ny ≤ 16000`**（同步预算）；`mesh.nz` / `domain.Lz` / `dim:3` / 顶层 `nz`,`Lz` 一律 `UNSUPPORTED_3D` |
| `material` | `{E:1.0, nu:0.3, penalty:3.0, Emin_ratio:1e-9}` | `E>0`；`0 ≤ nu < 0.5`；`1 ≤ penalty ≤ 6`；`0 < Emin_ratio < 0.1`；`Emin=E·Emin_ratio` |
| `supports` | `[{edge:"left", dofs:["ux","uy"]}]` | 非空列表；`edge ∈ {left,right,top,bottom}`；`dofs` 是 `["ux","uy"]` 的非空子集、不重复；只支持整边 |
| `loads` | `[{at:[Lx, Ly/2], force:[0,-1]}]` | 非空列表；`at:[x,y]` 在域内；`force:[Fx,Fy]` 有限且不全为 0；`type:"point"` 可省略，其它类型 `UNSUPPORTED_LOAD`；snap 到最近节点 |
| `volume_fraction` | `0.5` | `0 < V* < 1`，且必须落在 `[x_min, x_max]`；约束在**过滤后**的 `mean(ρ)` 上 |
| `filter` | `{type:"density", radius:2h}` | `type` 只能 `"density"`；`h = max(Lx/nx, Ly/ny)`；显式 `radius` 必须 **≥ 1.5h**，低于则 `FILTER_TOO_SMALL`（原型 60×30、rmin=1h 出现棋盘格 + 非流形 STL）；省略则 `2h` |
| `optimizer.max_iter` | `160` | 整数 1..300（同步上限）。`iterations` 是扁平同义词 |
| `optimizer.move` | `0.2` | `0 < move ≤ 1`，OC 每步最大变量改变 |
| `optimizer.tol` | `0.002` | `0 < tol ≤ 0.1`；`max abs(x_new−x) < tol` 连续 `patience` 次 → `change_tol` 提前停 |
| `optimizer.patience` | `8` | 整数 1..100 |
| `optimizer.plateau_window` | `20` | 整数 0..300；0 关闭平台期提前停；> max_iter 时不会触发 |
| `optimizer.plateau_rtol` | `0.0005` | `0 < rtol ≤ 0.1`；最近 `window` 次评估的柔度相对改善 `≤ rtol` 且体积可行 → `plateau` 提前停 |
| `optimizer.x_min` / `x_max` | `0.001` / `1.0` | `0 < x_min < x_max ≤ 1`；设计变量下/上界 |
| `optimizer.bisection_steps` | `80` | 整数 20..200，体积乘子二分次数 |
| `stl_threshold` | `0.5` | `0 < t < 1`；`solid_mask = (ρ ≥ t)`，**过滤后密度**上的阈值 |
| `keep_largest_component` | `true` | 布尔；只保留 4-连通最大实心块（再挤出 STL / 重算阈值设计）。false 则保留全部实心单元 |

**扁平同义词**（可直接写在 args 或 spec 顶层）：`Lx`, `Ly`, `thickness`, `nx`, `ny`, `E`, `E0`, `nu`, `penal`, `penalty`, `Emin_ratio`, `iterations`, `filter_radius`, `radius`, `move`, `tol`, `patience`, `plateau_window`, `plateau_rtol`, `x_min`, `x_max`。

- 同一叶子**只能设一次**：比如 `nx` 与 `mesh.nx` 同时给 → `CONFLICTING_SPEC`；`iterations` 与 `optimizer.max_iter` 同理。
- 未知字段（顶层/各分组/支持/载荷）→ `UNKNOWN_FIELD`，错误里会列出允许字段（防拼写错误）。
- 扁平与分组都会归一化进 resolved spec，并在 `args.spec` 的 JSON 响应与 manifest 里回显（含解析后的 `filter.radius`）。

### 2.3 终止状态怎么读

- `optimizer.max_iter` 到达 → `termination: "max_iter"`（可能仍在缓慢改善，**不代表收敛**）。
- `max|x_new−x| < tol` 连续 `patience` 次 → `termination: "change_tol"`。
- 最近 `plateau_window` 次评估的柔度相对降幅 `≤ plateau_rtol` 且 `|mean(ρ)−V*| ≤ 1e-5` → `termination: "plateau"`。
- `converged = termination ∈ {plateau, change_tol}`。**这只是“目标平台 + 体积可行”的诊断，不是 KKT 证书**（原始报告里 `max|Δx|` 到平台期仍可 ~0.03–0.06；本实现同理）。
- **`verification.passed` 要求 `converged=true`**：`termination="max_iter"` 的中间设计会被标为 `quality_failed`（数组仍保留）。想要 PASS 就增大 `max_iter`（或合理调 `plateau_rtol`/`plateau_window`）直到到 plateau/change_tol。默认 120×60 在 iter 109 plateau，PASS；160×80 自动 2h 默认 `max_iter=160` 会到 max_iter → `quality_failed`，`max_iter=300` 时 iter 174 plateau → PASS（§4）。
- 返回的设计是**已评估过的最低柔度设计**（`best_iter`）；通常就是最后一次评估，但若后面振荡变差会回退到更早的 best。`metrics.iterations` = 做过的 OC 更新次数（= 最后评估的 iter 序号）；`evaluations = iterations + 1`（iter 0 是初始设计）。

---

## 3. 输出：你能得到什么，怎么读

`run` 的响应是**小摘要**（不内联密度场），完整细节在 `manifest.json`：

```json
{
  "ok": true, "op": "run", "run_id": "cantilever-120x60-...", "status": "ok",
  "spec": { "...": "resolved defaults" },
  "mesh": { "nx": 120, "ny": 60, "n_elem": 7200, "n_nodes": 7381, "ndof": 14762, "n_free_dof": 14640, "hx": 0.01667, "hy": 0.01667, "h_ref": 0.01667 },
  "baselines": { "solid_compliance": 40.01, "uniform_vf_compliance": 80.03 },
  "metrics": { "initial_compliance": 320.10, "final_compliance": 67.20, "...": "..." },
  "verification": { "passed": true, "checks": { "...": true }, "stl": { "...": "..." }, "threshold_design": { "...": "..." }, "npz": { "...": "..." } },
  "artifacts": { "dir": "...", "density_preview_png": "...", "result_npz": "...", "design_stl": "...", "manifest_json": "...", "...": "..." },
  "warnings": [], "caveats": ["..."], "elapsed_s": 13.0
}
```

### 3.1 metrics：这些数字的准确含义

| 字段 | 含义 |
|---|---|
| `initial_compliance` | `x ≡ V*` 均匀初值的柔度。SIMP p=3 下这是灰设计（`E≈V*³ E`），**不是全实心**。默认 120×60：320.1026 |
| `final_compliance` | 返回的过滤密度场 `ρ` 的柔度 `Fᵀu`。默认：**67.2041** |
| `compliance_reduction_pct` | `100·(1 − C_final/C_init)`，默认 **79.01%**。这是相对那个灰初值，不是相对实心 |
| `compliance_ratio_to_solid` | `C_final / C_solid`；`C_solid` = 同网格同边界全实心。默认 1.6796 |
| `compliance_ratio_to_uniform_vf` | `C_final / C_uniform`；`C_uniform` = 同体积 `V*`、模量 `V*·E` 的**均匀真实材料**。默认 **0.8398**（比等体积均匀材料低约 16%；更公平的工程基线） |
| `compliance_ratio_to_initial` | `C_final / C_init` |
| `volume_fraction` / `volume_target` / `volume_abs_error` | `mean(ρ)` / `V*` / `abs(差)`；OC 二分把误差压到 ~1e-16 量级 |
| `grayness` | `4·mean(ρ(1−ρ))`；0=黑白，1=全灰。默认 0.1440 |
| `gray_fraction_0.05_0.95` / `near_binary_fraction` | 灰单元比例 / 近二元单元比例 |
| `residual_rel` | `‖K_ff u − f‖ / ‖f‖`（最终密度场），默认 ~1e-12 |
| `energy_rel` | `abs(½uᵀKu − ½Fᵀu) / (½Fᵀu)`，默认 ~2e-12 |
| `reaction_sum` | 反力 + 外力之和（平衡检查） |
| `iterations` / `evaluations` / `best_iter` | OC 更新次数 / 评估的设计数（=iterations+1）/ 返回设计的迭代号 |
| `termination` / `converged` / `plateau_rel_change` / `last_max_change` | 见 2.3；`plateau_rel_change` 是最后窗口的相对柔度降幅，`last_max_change = max abs(x_new−x)` |
| `elapsed_s` / `optimization_loop_s` / `total_elapsed_s` | 优化阶段耗时 / 主循环耗时 / 含写盘+校验的总耗时（秒） |

**怎么正确读“79% 降幅”**：`x≡0.5` 在 SIMP p=3 下是 `E=0.125E` 的灰设计（`C_init≈8×C_solid`）。报告的 79% 是相对该标准 SIMP 初始化。更公平的工程基线是等体积均匀真实材料：默认 `C_final=67.20` vs `C_uniform=80.03` → **0.840×**；全实心是 40.01 → 优化设计用 50% 材料，柔度是全实心的 1.68 倍。三个数都给出。

### 3.2 verification：自洽复核 + 阈值几何质量门槛

`verification.passed = all(checks)`；`checks` 共 **15** 项 = 10 项自洽性 + 5 项阈值几何质量门槛；另有结构化 `verification.quality` 块。**`status`** 取 `"ok"` 只在 `passed=true` 时；否则若是 10 项自洽性全过、只是质量门槛不过 → `"quality_failed"`，若自洽性也有失败 → `"verification_failed"`。失败时 `ok` 仍为 true（数组/STL 留在磁盘供诊断），但 `warnings` 写明原因，**不得把这种 STL 当已验证设计**。

**A. 自洽性 checks（10 项，原样保留）**

| check | 通过条件 |
|---|---|
| `volume_feasible` | `abs(volume_fraction − V*) ≤ 1e-4`（过滤后密度） |
| `compliance_reduced` | `C_final < C_init` |
| `equilibrium` | `residual_rel ≤ 1e-8` |
| `energy_consistent` | `energy_rel ≤ 1e-8` |
| `stl_watertight` | 回读 float32 STL 后：有向一致、边界边=0、非流形边=0、非流形顶点=0（`written=true` 且 `watertight=true`） |
| `stl_volume_match` | 有向体积 vs `solid_cells·hx·hy·thickness` 相对误差 ≤ 1e-5 |
| `threshold_analysis_ok` | 对 binary mask 重算 FEA 成功（residual ≤ 1e-8，compliance>0）——**只说明 FEA 能解，不说明阈值几何有质量** |
| `npz_roundtrip` | 从磁盘重新加载 NPZ：`density`、`design_variables`、`solid_mask` 与内存数组逐元素相等 |
| `density_recompute_matches` | 用 NPZ 重新加载的 `density` 重解 FEA，compliance 相对差 ≤ 1e-10 且 residual ≤ 1e-8 |
| `artifact_files_present` | 7 个核心文件确实存在（PNG 预览/原始、密度 npy、设计变量 npy、NPZ、mask npy、CSV） |

**B. 阈值几何质量门槛（5 项；与 `verification.quality` 同款）**

`verification.passed=true` 还表示这个阈值 mask/STL 没有明显坏掉：

| check | 通过条件 | 失败含义 |
|---|---|---|
| `optimization_converged` | `metrics.converged=true` 且 `termination ∈ {plateau, change_tol}` | `max_iter` 中途停下：过滤场/阈值几何只是中间设计（`converged=false`）→ warning，不 PASS |
| `threshold_no_cells_dropped` | `keep_largest_component` 丢弃的单元数 `dropped_cells == 0` | 原始阈值 mask 有多个 4-连通分量，取最大块丢了材料（阈值 V 掉） |
| `threshold_volume_feasible` | `abs(V_threshold − V*) ≤ tol`，**`tol = max(0.03, 0.10·V*)`** | 阈值后体积严重偏离目标（默认差 0.001389 vs tol 0.05，通过） |
| `threshold_compliance_reasonable` | **`C_threshold / C_solid ≤ 100`**（有限正值） | 阈值几何结构崩坏（默认 1.56；P1 反例 1.63e8） |
| `threshold_connectivity_ok` | 阈值实体接触至少一条支撑边界；每个吸附后的载荷节点都被实体覆盖；载荷节点与支撑节点同属一个实体连通分量；所有实体单元都连到支撑（无漂浮块） | 载荷/支撑不连通 → 阈值 STL 没有载荷通路 |

门槛是**宽容的安全网**，不是设计准则或最优性/KKT 证明；阈值和实际量都写进 `verification.quality`：`passed, checks, converged, termination, threshold_available, dropped_cells, raw_solid_cells, connected_components_raw, threshold_volume_fraction, volume_target, threshold_volume_abs_error, threshold_volume_tolerance, threshold_compliance, solid_compliance, threshold_compliance_ratio_to_solid, threshold_compliance_ratio_limit_to_solid, connectivity {ok, support_touched, support_nodes_solid, loads_touched, loads_connected_to_support, all_solid_connected_to_support, solid_node_components, load_nodes}, issues[]`。

- 默认 120×60：`quality.passed=true`（`dropped_cells=0`；V_thr=0.501389，误差 0.001389 ≤ 0.05；C_thr/C_solid=1.559；support/load 连通），`warnings=[]`，`status="ok"`。
- 门槛失败：`verification.passed=false`（`ok` 仍 true）；10 项自洽性都过 → `status="quality_failed"`，否则 `"verification_failed"`。所有失败原因进顶层 `warnings`（同样写入 manifest、verify 的 `errors` / `quality.issues`）。
- **P1 回归反例**（独立验证报告 §1.3）：`nx=16, ny=8, volume_fraction=0.4, iterations=8, plateau_window=0` → 过滤场 C=240.9945、V=0.4 看着正常；但阈值 raw 36 cells / 3 分量，`keep_largest_component` 丢 20 → 16 cells（V=0.125）、`C_threshold=6.2544e9`（1.63e8×C_solid），载荷节点 (16,4) 未被实体覆盖；`termination=max_iter`、`converged=false`。**现在**：10 项自洽仍 true，5 项质量 check 全 false；`status="quality_failed"`；`warnings` 5 条（did not converge / dropped 20 of 36 / volume 0.125 / compliance 1.63e8× / load path broken）；verify **14/19 FAIL**、`status="quality_failed"`、`quality.passed=false`。回归测试是 `test/topopt.test.mjs` 最后一条；`bench/out/quality-gate-16x8/` 是同复现产物。

**C. 阈值几何数值（与 A 的自洽检查一起看）**

`verification.stl` 里的数字**来自重新读取磁盘上的 STL**（float32 坐标按精确顶点位置重新索引），不是只信内存 mesh：

- `n_triangles` / `n_vertices` / `n_edges` / `boundary_edges` / `nonmanifold_edges` / `nonmanifold_vertices` / `bad_orientation_pairs` / `oriented` / `watertight` / `signed_volume` / `surface_area` / `bbox` / `euler_characteristic` / `volume_relative_error` / `expected_volume` / `solid_cells` / `threshold_volume_fraction` / `solid_volume_fraction` / `connected_components_raw` / `kept_largest_component` / `dropped_cells` / `sha256` / `file_bytes` / `written`；另有完整 `validation_pre_export` 与 `validation_readback`。
- default：16448 triangles、8214 used vertices、24672 edges、0 boundary / 0 nonmanifold edges / 0 nonmanifold vertices、χ=−10（6 个通孔）、volume rel err 3.3e-8。
- **阈值后重算**：`verification.threshold_design` 用 `solid_mask` 作为二元密度（ρ∈{0,1}）在同一 Q4 模型重解 FEA：`compliance`, `volume_fraction`, `residual_rel`, `energy_rel`, `compliance_ratio_to_solid`, `compliance_ratio_to_uniform_vf`。默认：**C=62.3743、V=0.501389**，而过滤灰场是 C=67.2041、V=0.500000。

**阈值设计不是灰场，两者不可混用**：默认阈值化把边界灰单元一律按 E=1 计、体积略增到 0.5014，所以这个算例阈值后 C 反而更低。这不等于“STL 的优化目标是 62.37”。`verification.npz` 记录回读的 keys/shapes/dtypes、`roundtrip`、`recomputed_compliance`、`compliance_rel_diff`。

如果阈值 mask 为空或 STL 回读不水密：`design.stl` 不会留下（或从未写出），`verification.passed=false`、`status="verification_failed"`，但 `ok` 仍为 true 并给出 `warnings`；密度 NPZ/PNG 仍然有效。可以换 `stl_threshold` 或更细网格重跑；**不要**把失败的阈值几何当闭合实体。**水密 ≠ 合格**：P1 反例的 STL 是 watertight=true 的 120 三角闭合体，但它被新质量门槛拦下。

### 3.3 产物清单（都在 `out_dir`）

| 文件 | 内容 |
|---|---|
| `density_preview.png` | 标注预览：灰度=过滤密度（白=材料，黑=空），蓝线=阈值等值线，绿线=固定边，红箭头=吸附后的点载荷；标题含 `C_final`、`V`、迭代数。matplotlib 生成（`origin="lower"`，y 向上） |
| `density_raw.png` | 8-bit 灰度密度、最近邻放大、**y 向上**（无文字/等值线），纯 stdlib PNG 写入；缺 matplotlib 时的 fallback 也会写它 |
| `convergence.png` | 收敛史：compliance（对数轴）、volume fraction、grayness；需要 matplotlib（没有则省略并在 warnings 里说明） |
| `density_final.npy` | `float64 (ny,nx)` 过滤后物理密度 `ρ`，行 0=y=0、列 0=x=0 |
| `design_variables.npy` | `float64 (ny,nx)` 原始设计变量 `x` |
| `solid_mask.npy` | `uint8 (ny,nx)`：`ρ ≥ stl_threshold` 后按 `keep_largest_component` 保留的 mask（0/1） |
| `topopt_result.npz` | 自包含 NPZ：`density`, `design_variables`, `solid_mask`, `history_iter`, `history_compliance`, `history_volume_fraction`, `history_grayness`, `history_max_change`, `history_residual_rel`, `meta_mesh_nx`, `meta_mesh_ny`, `meta_Lx`, `meta_Ly`, `meta_thickness`, `meta_volume_target`, `meta_stl_threshold`, `meta_filter_radius` |
| `history.csv` | `iter,compliance,volume_fraction,grayness,max_change,lambda,residual_rel,energy_rel,reaction_sum`；NaN 写空字符串；行数 = `evaluations` |
| `design.stl` | 二进制 STL（little-endian，每三角 50 字节）：阈值 mask 逐单元沿 z 挤出 `thickness` 的闭合阶梯实体；`x∈[0,Lx], y∈[0,Ly], z∈[0,thickness]`；**只在回读水密时保留**。文件头 `dsh-topopt 0.1.0 voxel-extruded SIMP design; units follow input length` |
| `manifest.json` | 完整记录：`schema_version` (`dsh-topopt-manifest/1`，新字段向后兼容)、plugin、run_id、created_at、status、resolved `spec`、`mesh`、`filter`、`snapped_loads`（requested/snapped/node/force）、`baselines`、`metrics`、`verification`（含 `quality`）、完整 `history`、`artifacts`（name/file/path/bytes/sha256）、`artifacts_by_name`、`caveats`、`warnings`、`renderers`、`environment`（Python/NumPy/SciPy/matplotlib/平台）、`total_elapsed_s` |

`manifest.json` 本身不在 `artifacts` 里（不能给自己算 sha256）。`verify` 会校验 `manifest.artifacts` 列出的每个文件的字节数与 sha256，然后用 manifest 里的 spec 重新加载 NPZ 并重算。

### 3.4 `op:"verify"`：从磁盘独立复核

`topopt({op:"verify", args:{out_dir:"..."}})` 返回 `{ok, passed, status, n_checks: 19, checks, quality, recomputed, errors, manifest_path}`。它**不重新优化**；`n_checks = 14 项自洽重算 + 5 项阈值几何质量门槛`：

1. `artifacts_present` + `artifact_hashes_match`：manifest 里每个产物的存在、字节数、sha256。
2. `npz_keys_shape`、`density_in_unit_range`：重新加载 NPZ，检查 shape = `(ny,nx)`、density ∈ [0,1] 且有限、history 长度 = `evaluations`。
3. `density_compliance_recomputed`、`density_volume_matches`、`density_residual_ok`：用解析出的 spec 重建 Q4 模型，对 NPZ 里的 `density` 重解，compliance 相对差 ≤1e-8、体积差 ≤1e-9、residual ≤1e-8。
4. `history_consistent`：`history_iter` 从 0 到 `iterations`、`best_iter` 行柔度 = `final_compliance`。
5. `threshold_mask_matches_rule`：用 `density ≥ stl_threshold` + `keep_largest_component` 规则从 NPZ 密度重算 mask，必须与 `solid_mask` 逐元素相等。
6. `stl_watertight`、`stl_matches_manifest`、`stl_volume_matches_mask`：重新读取 STL、重新索引顶点、校验流形/方向，与 manifest 的三角数/顶点数/有向体积比较，并与 mask 期望体积比较。
7. `threshold_compliance_recomputed`、`threshold_volume_matches`：对 `solid_mask` 重解 FEA，与 `threshold_design` 的数值比较。
8. **质量门槛重算（5 项，和 run 同一套 `topopt_quality.py`）**：`optimization_converged`（manifest `converged`/`termination`，要求 true 且 plateau/change_tol）；`threshold_no_cells_dropped`（从 NPZ 密度重算 raw mask 与 keep-largest mask 的差）；`threshold_volume_feasible`（重算的阈值 mask 体积 vs `spec.volume_fraction`）；`threshold_compliance_reasonable`（重算的 threshold FEA `C_threshold` / 重算的 solid baseline `C_solid` ≤100）；`threshold_connectivity_ok`（从 `solid_mask` 与支撑边、吸附载荷节点重算连通/覆盖/支撑接触）。`verify` 额外重算 `solid_compliance`。失败时 `passed=false`、`status="quality_failed"`（或自洽也失败时 `verification_failed`），原因进 `quality.issues` 与 `errors`。

`verify` 能抓出：产物被改（hash）、manifest 指标被改（FEA 重算对不上）、STL 被换/损坏（回读校验），以及**阈值几何质量不合格 / 欠收敛**（即使 manifest 是旧版、没写 `verification.quality`，也会从磁盘重算报 FAIL——P1 反例即 14/19）。它**不**验证“这个设计在真实世界安全/可制造”，也不证明全局最优。`out_dir` 不存在或没有 manifest → `MANIFEST_NOT_FOUND`。

---

## 4. 参考结果与本机实测（2026-12-14）

环境：Windows，Python 3.11.3，NumPy 2.4.4、SciPy 1.17.1、matplotlib 3.11.2；20 线程 CPU、16 GB 内存。DSH `0.3.0-rc.2`。命令：`node bench/bench.mjs`（走真实 tool→runner→worker 边界，含写产物与 verify；产物在 `bench/out/`）。

| 算例 | 网格 | 过滤半径 | 迭代 / 终止 | C_init | **C_final** | 降幅 | C/C_solid | C/C_uniform | V | grayness | 阈值 C / V | STL | 门槛 / wall |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **默认**（`op:"run", args:{}`） | 120×60 | 2h=0.033333 | **109 / plateau** | 320.1026 | **67.2041** | **79.01%** | 1.6796 | **0.8398** | 0.500000 | 0.1440 | 62.3743 / 0.501389 | 16448 tri, 0/0/0, χ=−10 | **PASS** · 12.0–14.0 s（3 次：12.0 / 13.0 / 14.0） |
| 160×80 自动 2h（`max_iter:300`） | 160×80 | 2h=0.025 | **174 / plateau** | 321.6073 | 65.7712 | 79.55% | 1.6361 | 0.8180 | 0.500000 | 0.1104 | 62.2546 / 0.500156 | 28324 tri, 0/0/0, χ=−10 | **PASS** · 35.0 s |
| 160×80 固定 rmin（mesh 对照） | 160×80 | 0.033333 (=2.67h) | 98 / plateau | 321.6073 | 67.8929 | 78.89% | 1.6888 | 0.8444 | 0.500000 | 0.1558 | 62.3907 / 0.501563 | 28344 tri, 0/0/0, χ=−10 | **PASS** · 21.5–22.0 s |
| **P1 反例** 16×8（`iterations:8, plateau_window:0`） | 16×8 | 2h=0.25 | 8 / max_iter | 598.7956 | 240.9945 | 59.75% | 6.2885 | 2.5154 | 0.400000 | 0.8007 | **6.2544e9 / 0.125** | 120 tri, 0/0/0, χ=2, watertight=true | **quality_failed / verify FAIL 14/19** · 2.2 s |

三条正常算例 `verification.passed=true`（**15/15**；10 项自洽 + 5 项质量门槛全过）、`verify` **19/19**（约 1.3–1.7 s）、`status="ok"`。P1 反例：10 项自洽仍全 true（它确实数值可解、STL 也闭合），但 5 项质量门槛全 false → `status="quality_failed"`、`verification.passed=false`、5 条 warnings、verify **14/19 FAIL**；数组/STL 留在磁盘供诊断（`bench/out/quality-gate-16x8/`）。阈值 STL 的 `volume_relative_error`：默认 3.3e-8；160×80 约 1.7e-8。`density_recompute_matches` 的 compliance 相对差为 0。默认的 `residual_rel=6.3e-13`、`energy_rel=2.3e-12`、`reaction_sum=5.3e-12`。默认 `verification.quality`: `dropped_cells=0`、`|V_thr−V*|=0.001389 ≤ 0.05`、`C_thr/C_solid=1.559`、connectivity ok。表中的 wall 是 tool 调用墙钟（含 Python 启动）；manifest 里 `total_elapsed_s` 略小（默认 11.2 s 对 12.0 s）。

**这些数字怎么读 / 不能怎么读：**

- 默认 120×60 的 `C_final=67.2041`（在 iter 109 首次满足平台判据就停）与原型 160 次 `67.1657` 只差 0.06%。本实现与原型是同一条优化轨迹：iter 0–100 的柔度相对差 ~1e-12（只来自 SuperLU 排序不同），原型 iter 109 的 C 也是 67.2041。
- **120×60 → 160×80 的 mesh 对照必须固定物理 `rmin`**：`67.2041 → 67.8929` 是 **+1.02%**（`C/C_solid` 1.6796→1.6888，+0.55%）；拓扑一致（6 通孔，χ=−10）。这仍不是网格无关。
- 160×80 的**自动** `2h` 半径是 0.025，不是 0.033333：它是另一个问题（更强过滤 vs 更细的物理尺度），所以 C 更低（65.77）不能拿来宣称“加密更好”。用**默认 `max_iter=160`** 时该算例 160 次、~33.5–33.8 s、C=65.7878、`termination="max_iter"` → 只有 `optimization_converged` 失败 → `status="quality_failed"`、verify 18/19 FAIL；把 `max_iter` 提到 300 后 174 次 plateau、C=65.7712、35.0 s → PASS。这是新质量门槛的预期行为，不是数值回归。
- 本实现的 `plateau` 提前停是滚动窗口：首次满足“最近 20 次降幅 ≤0.05% 且体积可行”就停，因此默认在 109（不是原型事后诊断用的 120）。`gap` 是真实的。
- 原型 60×30、`rmin=1h` 的负对照出现棋盘格、8 条非流形边、STL 被校验拒绝；本工具将 `rmin<1.5h` 直接 `FILTER_TOO_SMALL` 拒绝（默认自动 `2h`）。60×30 自动 `2h`（=0.1333）、默认 `max_iter=160` 的 quick smoke（`node bench/bench.mjs --quick`）是 93 iter plateau、C 316.34→71.12、V=0.5、STL 水密、status ok，约 3–4 s；它是快速 smoke，不是质量结论。
- 耗时随机器/负载浮动（120×60 三次 12.0 / 13.0 / 14.0 s，bench 12.07 s；160×80 自动 max_iter=300 35.0 s；fixed-rmin 21.5–22.0 s；P1 反例 2.2 s 含 verify）。同步预算 `nx*ny≤16000`、`max_iter≤300`，tool timeout 240 s（worker 225 s）；没有后台任务句柄。
- **P1 反例是独立验证报告 §1.3 的缺陷**：`bench/bench.mjs` 的第 4 个算例和 `test/topopt.test.mjs` 的最后一条都复现它，并断言 run 与 verify 都 FAIL（同时 10 项自洽性仍为 true）。`bench/out/quality-gate-16x8/density_preview.png` 可看到被阈值掏空的空壳。

### 复现

```powershell
cd dsh-topopt
node --test test/topopt.test.mjs          # 或 npm test；10 条测试（约 45–55 s）
node bench/bench.mjs                      # 120×60 + 160×80 auto(max_iter=300) + fixed-rmin + 16×8 quality 反例；约 75–90 s
node bench/bench.mjs --quick              # 60×30 / 默认 160 次上限（93 iter plateau）的快速计时 ~3 s
```

测试（`node --test`，**10 条全通过**）覆盖：工具元数据/超时/渲染器；`help` 完整性（含质量门槛字段）+ 未知 op + 非法 args；**默认 120×60 整跑 + 15 项 verification（含 5 项质量门槛）+ STL 水密/体积/欧拉数 + manifest 一致性 + files/sha256 + verify 19 项**；扁平字段自定义 spec（32×16、V*=0.4、160 次上限；86 iter plateau；阈值 V=0.421875/tol 0.04；history CSV、NPZ 独立 NumPy 回读、二进制 STL 字节数）；12 个非法 spec（unknown field、rmin<1.5h、mesh 超预算、V* 越界、3D、固定节点载荷、域外载荷、空载荷、未知支撑边、字段冲突、penalty、filter 类型）全部结构化报错且不创建输出目录；`verify` 的 PASS 与**篡改 PNG → hash 失败、篡改 manifest 指标 → FEA 重算失败**；`spec_path` + 默认 `topopt-out/` + 非空保护 + `overwrite`；`MODEL_SINGULAR` / `NO_LOAD` 且清理空目录；render 文本；**P1 回归：16×8 欠收敛 → status=quality_failed、5 条 warnings、verify 14/19 FAIL，且 10 项自洽仍 true**。详见 `test/topopt.test.mjs`。

---

## 5. 边界（诚实清单）

**模型与数值**

- **只有 2D 平面应力**（Q4、2×2 Gauss、小变形、各向同性单材料、**单工况**、矩形域、整边支撑、点载荷）。没有分布载荷/压力、多点约束、接触、几何/材料非线性、热、动力学、多工况加权/min-max。
- **没有应力、屈曲、疲劳、制造约束**（最小尺寸、拔模、对称、挤出、连通性约束都没有）；也不做柔顺机构或热-力多物理。`min compliance` 不能直接当可制造零件的最终验证。
- **灰度**：默认 120×60 有 ~21.8% 单元在 0.05<ρ<0.95（grayness 0.144）。没做 Heaviside/稳健投影、不需要 continuation；阈值 STL 是派生候选，**未针对制造几何优化**。
- **局部最优**：OC 从均匀初值出发、单起点；不保证全局最优或唯一解。`converged` 只是平台期诊断。
- **网格/过滤依赖**：`rmin` 是物理长度且必须 ≥1.5h（默认 2h）。固定 `rmin=0.033333` 时 120→160 的 C_final 差 +1.02%；**不能声称网格无关**。自动 2h 会让更细网格得到更小物理半径（另一个问题）。
- **阈值化改变体积与柔度**：默认灰场 C=67.2041、V=0.500000；阈值 STL 的 C=62.3743、V=0.501389。阈值设计用二元 ρ；灰场边界单元按 SIMP 的 `ρ^p` 计刚度，所以数值不同，甚至可能阈值后更低。两套数字分开报，不把灰场冒充可制造结构。
- **质量门槛是宽容的安全网，不是完整验证**：`converged=true`、`dropped_cells==0`、`abs(V_threshold−V*) ≤ max(0.03, 0.10·V*)`、`C_threshold/C_solid ≤ 100`、支撑-载荷连通这 5 条能抓住“欠收敛小网格把阈值块掏空/断开”（P1 反例）、`keep_largest` 丢材料、阈值体积严重偏离等失败，但它们是工程选择的安全阈值，可能漏掉更细的力学/制造问题；也不证明全局最优或 KKT。**`watertight=true` 不等于合格**：P1 反例的 120 三角 STL 几何上闭合水密，仍被质量门槛判 `quality_failed`。
- 数值容差是**检查阈值**不是数学保证：residual ≤1e-8、energy ≤1e-8、STL 体积误差 ≤1e-5、体积可行 ≤1e-4（实际默认远好于这些：6.3e-13 / 2.3e-12 / 3.3e-8 / 1e-16）。求解失败（机制/奇异）→ `MODEL_SINGULAR`，不会返回伪结果。

**STL / 与其它插件**

- `design.stl` 是**体素挤出的阶梯实体**（每个 2D 实心单元沿 z 挤出 `thickness` 的直角块，z 只有一层体素），不是平滑轮廓或 B-rep；没有圆角、尺寸标注、孔特征重建、重网格。适合查看、打印种子、后续处理。
- `watertight=true` 指：回读后的 float32 三角形网格闭合、定向一致、每条边恰好被两个反向半边共享、每个顶点 link 连通、有向体积匹配。**不是**制造可行性认证。
- **`dsh-brep.import` 只收 STEP/BREP/IGES，不收 STL**（只读检查其 worker），所以没有 `topopt → brep` 的自动往返；本工具也不产 B-rep。`dsh-rigid` 是杆系/刚体约束核，没有弹性模量/FEM，不能拿它“验证这个 SIMP 梁”。v0.1 与它们是并列独立工具，不互相调用、不改对方状态/句柄。没有自动 bbox/轮廓桥接（用 `brep.inspect` 的 bbox 手填 `domain` 是人工工作流，不是本插件实现）。
- `verify` 做文件层自洽复核 + 相同的 5 项质量门槛重算：它证明“报告数字与磁盘上的数组/网格一致，且阈值几何通过安全门槛”，**不**证明物理假设成立、设计最优或可制造；也不重新优化。

**3D（为什么不做）**

- v0.1 **不暴露 3D**：`mesh.nz`、`domain.Lz`、顶层 `nz`/`Lz`、`dim:3` 都是 `UNSUPPORTED_3D`。原型 3D 20×10×10（Q8，2000 单元，100 次，~78 s）只是可行性试点：grayness 0.348（52% 灰单元）、阈值 0.5 的 STL 有 8 条非流形边被拒、0.45 才水密、阈值重算 C=103.9 vs 灰场 160.2、无网格研究。**不是可交付的 3D 优化器**，所以不暴露、不宣称。

**资源 / 数据**

- 同步预算：`nx*ny ≤ 16000`、`max_iter ≤ 300`；超了直接 `MESH_TOO_LARGE` / `INVALID_SPEC`。无 background job / poll；一次 tool call 最多 240 s（worker 225 s 超时 → `TIMEOUT`，`exec.signal` 取消 → `ABORTED`）。更细网格/更多迭代不在 v0.1。
- 只写 `out_dir`；默认 `<cwd>/topopt-out/<run_id>/`。不写 profile、不写其它插件目录。`overwrite:true` 只覆盖 topopt 的固定产物名，不递归删除目录。
- Python 依赖：**NumPy + SciPy 必须**（验证版本 2.4.4 / 1.17.1）；matplotlib 3.11.2 可选（有则画带标注预览+收敛图，没有则 stdlib PNG fallback，convergence.png 省略并给 warning）。没有联网、没有临时 `--target` 路径、没有 torch/sklearn/etc。解释器优先级：`DSH_TOPOPT_PYTHON` → `DSH_MATH_PYTHON` → `python` → `python3` → `py -3`；前一个启动/import 失败会试下一个。缺依赖时报 `BACKEND_UNAVAILABLE`/`BACKEND_FAILED`，fix 提示装 numpy/scipy 或设 `DSH_TOPOPT_PYTHON`。
- 数值是确定性的（无 RNG；同一 spec 同结果）；同一台机器上 timestamp/run_id 与耗时除外。

---

## 6. 文件与模块

```text
dsh-topopt/
  package.json            @local/dsh-topopt 0.1.0, engines.dsh ^0.3.0-rc.2, exports ./locale/*.json ./icon, dsh.bundle.patch
  cordis.patch.yml        insert id dsh-topopt, name '@local/dsh-topopt'
  index.js                inject ['tools']; ctx.effect(() => ctx.tools.register(createTopoptTool()))
  lib/tool.js             topopt tool metadata; run/verify/help dispatch; compact text renderer; timeout 240s
  lib/runner.js           spawn Python worker; @@DSH_TOPOPT@@ sentinel; 225s timeout; abort; interpreter fallback
  lib/help.js             full op:"help" text (local, no Python)
  worker.py               JSON stdin/stdout worker; run/verify dispatch; TopOptError → {code,message,fix}; diagnostics on stderr
  topopt_spec.py          spec normalization/defaults/validation (unknown fields, conflicts, 3-D rejection, rmin≥1.5h, budget, loads/supports)
  topopt_core.py          Q4 stiffness, Mesh2D, FEM2D (SuperLU MMD_AT_PLUS_A w/ COLAMD fallback), cone filter, analytic sensitivities, OC, optimize_2d
  stl_utils.py            voxel extrusion, binary STL write/read, readback mesh validation (edges, orientation, vertex links, volume)
  topopt_artifacts.py     density preview + convergence plots, stdlib PNG writer, density_raw.png, history CSV, hashing
  topopt_quality.py       shared threshold-geometry quality gate: connectivity (union-find on Q4 nodes), volume/compliance/convergence gate + issues
  topopt_run.py           run orchestration: args → spec → out_dir policy → optimize → artifacts → verification → manifest → response
  topopt_verify.py        independent disk re-check (hashes, NPZ reload, FEA recompute, mask rule, STL readback, quality gate recompute)
  icon.svg                original density-map icon (10×5 cantilever occupancy + fixed edge + point-load arrow)
  locale/zh.json          title 「逆设计 · 拓扑优化」+ description
  locale/en.json          title "Inverse design · topology optimization" + description
  examples/*.json         canonical specs (120×60, 160×80 fixed rmin, small 60×30)
  bench/bench.mjs         end-to-end benchmark through executeTopopt + verify (bench/out/…; incl. 16x8 quality-gate repro)
  test/topopt.test.mjs    10 node:test tests (last one = P1 quality-gate regression)
```

Python 模块用普通顶层 import（worker.py 所在目录自动在 `sys.path[0]`）；不需要打包安装、没有第三方 Python 包以外的依赖。

## 7. 错误码

统一 `{ok:false, error:{code,message,fix?}}`，渲染 `topopt: CODE — message. fix.`。

- 输入：`INVALID_SPEC`, `UNKNOWN_FIELD`, `CONFLICTING_SPEC`, `UNSUPPORTED_3D`, `MESH_TOO_LARGE`, `FILTER_TOO_SMALL`, `UNSUPPORTED_FILTER`, `UNSUPPORTED_LOAD`, `LOAD_OUTSIDE_DOMAIN`, `LOAD_ON_FIXED_NODE`, `NO_LOAD`, `SPEC_NOT_FOUND`, `INVALID_ARGUMENT`, `OUT_DIR_NOT_EMPTY`, `OUT_DIR_INVALID`, `UNKNOWN_OP`
- 求解：`MODEL_SINGULAR`（支撑不足/机构等导致刚度系统奇异或病态），`NUMERICAL_ERROR`, `OUT_OF_MEMORY`, `INTERNAL_ERROR`
- 运行/后端：`TIMEOUT`, `ABORTED`, `BACKEND_UNAVAILABLE`, `BACKEND_FAILED`, `BACKEND_BAD_OUTPUT`, `BACKEND_OVERFLOW`, `INVALID_JSON`
- verify：`MANIFEST_NOT_FOUND`, `MANIFEST_UNREADABLE`, `MANIFEST_UNSUPPORTED`

## 8. 与原型的关系 / 变更

- 数值内核基于项目早期原型中的 `topopt2d.py` + `stl_utils.py`（原型未随本仓库发布）。本插件新增了输入校验/默认值/3D 拒绝、滚动平台期提前停、`MMD_AT_PLUS_A` SuperLU 排序（实测把 120×60 求解从 ~0.106 s 降到 ~0.056 s/次，160×80 从 ~0.228 s 降到 ~0.120 s）、自包含 NPZ/CSV/manifest + sha256、`verify` op、PNG fallback、density preview/收敛图、错误码与测试。
- 与原型配置的命名差异：`material.E0 → E`（仍接受 `E0`）、`material.penalty → penalty`（仍接受 `penal`/`penalty`）、`optimizer.max_iter` 可扁平写 `iterations`、`filter.radius` 可扁平写 `filter_radius`/`radius`。`optimizer.x_min/x_max` 仍在 `optimizer` 下（也接受顶层）。自动 `radius=2h` 是新增默认；原型要求显式给半径。
- v0.1 没有把 3D 内核带进来；`stl_utils.py` 只保留 2D 路径。

### 0.1.0 P1 修复（独立验证 §1.3，2026-12-14）

- 缺陷：`nx=16, ny=8, volume_fraction=0.4, iterations=8, plateau_window=0` 的过滤场 V=0.4 正常，但阈值化 + keep_largest 后只剩 16/36 cells（V=0.125）、`C_threshold=6.2544e9`、载荷节点未被覆盖；旧版仍 `verification 10/10 PASS`、`status=ok`、`warnings=[]`、`verify 14/14 PASS`。
- 修复：新增 `topopt_quality.py` 共享的**阈值几何质量门槛**（5 项：`optimization_converged`, `threshold_no_cells_dropped`, `threshold_volume_feasible`（`tol=max(0.03,0.10·V*)`）, `threshold_compliance_reasonable`（`C_thr/C_solid ≤ 100`）, `threshold_connectivity_ok`（支撑/载荷/全实体连通））。run 的 `verification.checks` 10→15、`verification.quality` 新块；`verify` 14→19 并重算同一门槛；`status` 新增 `quality_failed`。失败时 **`ok` 仍 true、数组/STL 留在磁盘、`warnings`/`issues` 解释原因**，但 `verification.passed=false`、`status` 非 ok。`verify` 对旧 manifest 也从磁盘重算门槛（不依赖 manifest 里是否已有 `quality` 字段）。
- 默认 120×60 仍 PASS（15/15、verify 19/19、`warnings=[]`）；160×80 自动 2h 在默认 `max_iter=160` 下由 PASS 变为 `quality_failed`（`converged=false`，这是新语义的预期结果）；bench 该算例改用 `max_iter=300`（174 iter plateau → PASS），并新增 16×8 反例（quality_failed / verify 14/19）。
- 回归：`test/topopt.test.mjs` 第 10 条复现并断言 run + verify 都 FAIL、10 项自洽仍 true、5 条 warnings；README §3.2/§4/§5 更新。
