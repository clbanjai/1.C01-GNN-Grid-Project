"""Warm-start the AC OPF with L1-trained surrogates as the initial primal point.

Three injection modes are supported (selectable via --ws-mode), each lifted
from a specific paper in the warm-start literature:

  vp_clip    -- BAKER 2019 ("Learning Warm-Start Points for AC OPF",
                arXiv:1905.08860). Inject only V (mag) and P_g (active),
                projected onto their box bounds [V_min, V_max] / [P_min, P_max].
                Theta is left at flat zeros (not predicted), Q_g is derived by
                the solver from the V profile. This is THE canonical recipe
                for ML-warm-started ACOPF and what every follow-up (Falconer
                & Mones 2022, etc.) uses as a baseline. Default mode.

  full_clip  -- DEEPOPF / PAN 2020 (IEEE TPS, arXiv:2007.01002) style.
                Inject all four channels (V, theta, P_g, Q_g), each clipped
                onto its box bound where one exists (theta is unbounded).
                Higher-information start, but errors in any channel can
                corrupt the IP solver's basin -- this is what the L-IPM
                paper (Amani et al. 2025) flags as the failure mode of
                naive primal warm-starts.

  legacy     -- Original behavior: inject all four channels raw, no
                projection. Kept for ablation; this is *not* the literature
                recipe and predictions usually violate bounds (~40-60% of
                P_g slots in the smoke L1 runs), which forces MIPS to spend
                its first Newton steps on feasibility recovery.

For each (case, model) we

  1. Load the trained checkpoint + standardization stats from a fold_*/.
  2. Pick the same N scenarios as the flat-start baseline by re-using its seed.
  3. Run a single batched forward pass to predict (V, theta, P_g, Q_g) for every
     scenario. Record total inference wall-clock.
  4. For each scenario:
       a. Build a fresh pandapower net and apply that scenario's loads.
       b. Project + inject the prediction per the selected mode (above).
       c. pp.runopp(net, init="results"). Capture iters, wall-clock, cost.
  5. Aggregate and compare to runs/baseline_<case>.json.

Output: runs/warmstart_<case>.json with per-(model, scenario) records and a
summary block (including per-mode clip-rate diagnostics). Console prints a
side-by-side comparison table.

Run:
    cd "level_2_warm_starting"
    python benchmark_warmstart.py --case case14 --n 100 \
        --runs-root "../level_1_opf_surrogate/runs_cloud/runs"

The script auto-discovers every run directory under --runs-root whose name
contains the case prefix and that has a fold_*/best.pt + fold_*/stats.pt.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd
import torch
import yaml
from torch_geometric.loader import DataLoader

# Silence pandapower's "gen vm_pu > bus max_vm_pu" auto-fix warning -- it
# fires per scenario and would print ~400 times across the four models.
logging.getLogger("pandapower").setLevel(logging.ERROR)

# Re-use L1 dataset / model code without copy-pasting it.
_L1_DIR = Path(__file__).resolve().parent.parent / "level_1_opf_surrogate"
sys.path.insert(0, str(_L1_DIR))
from dataset import denormalize_y, load_scenarios  # noqa: E402
from models import build_model  # noqa: E402


# Pandapower network factories. Keys match every prefix we ever use as `--case`.
CASE_NETWORKS = {
    "case14": pn.case14,
    "case30": pn.case_ieee30,
    "case57": pn.case57,
    "case118": pn.case118,
}


def base_case_key(case_name: str) -> str:
    """Map an L1 case name (e.g. 'case14_pglearn') to a pandapower factory key."""
    head = case_name.split("_")[0]
    if head not in CASE_NETWORKS:
        raise ValueError(
            f"No pandapower factory for {case_name!r} (parsed prefix {head!r}). "
            f"Known: {list(CASE_NETWORKS)}"
        )
    return head


def build_net(case_name: str):
    return CASE_NETWORKS[base_case_key(case_name)]()


# --- iteration / convergence extraction (same as benchmark_baseline.py) -----

def _extract_iterations(net) -> int | None:
    try:
        ppc = getattr(net, "_ppc", None)
        if not isinstance(ppc, dict):
            return None
        for path in (("raw", "output", "iterations"),
                     ("raw", "output", "iter"),
                     ("iterations",)):
            cur = ppc
            ok = True
            for key in path:
                if not isinstance(cur, dict) or key not in cur:
                    ok = False
                    break
                cur = cur[key]
            if ok and cur is not None:
                return int(cur)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


# --- scenario application ---------------------------------------------------

def apply_scenario(net, p_d_pu_scn, q_d_pu_scn, load_bus, base_mva):
    """Override loads from one NPZ scenario (mirrors benchmark_baseline.py)."""
    p_mw = (p_d_pu_scn * base_mva).astype(float)
    q_mvar = (q_d_pu_scn * base_mva).astype(float)
    p_by_bus: dict[int, float] = {}
    q_by_bus: dict[int, float] = {}
    for l_idx in range(load_bus.shape[0]):
        b = int(load_bus[l_idx])
        p_by_bus[b] = p_by_bus.get(b, 0.0) + float(p_mw[l_idx])
        q_by_bus[b] = q_by_bus.get(b, 0.0) + float(q_mvar[l_idx])
    net.load["p_mw"] = net.load["bus"].map(p_by_bus).fillna(0.0).astype(float)
    net.load["q_mvar"] = net.load["bus"].map(q_by_bus).fillna(0.0).astype(float)


def build_bus_bounds(meta: dict) -> dict:
    """Aggregate per-gen bounds onto per-bus arrays for projection.

    PGLearn cases happen to put at most one gen at each bus (true for
    case14/30/57/118), but we use np.add.at to be safe. At buses with no
    generator the [pmin, pmax] / [qmin, qmax] interval is [0, 0], which is
    correct: pred_Pg/Pred_Qg at non-gen buses must be 0 anyway, so clipping
    is a no-op as long as the model already learned to predict ~0 there.
    """
    n_bus = int(meta["n_bus"])
    pmin_at_bus = np.zeros(n_bus, dtype=np.float32)
    pmax_at_bus = np.zeros(n_bus, dtype=np.float32)
    qmin_at_bus = np.zeros(n_bus, dtype=np.float32)
    qmax_at_bus = np.zeros(n_bus, dtype=np.float32)
    gb = np.asarray(meta["gen_bus"], dtype=np.int64)
    if gb.size > 0:
        np.add.at(pmin_at_bus, gb, np.asarray(meta["gen_pmin_pu"], dtype=np.float32))
        np.add.at(pmax_at_bus, gb, np.asarray(meta["gen_pmax_pu"], dtype=np.float32))
        np.add.at(qmin_at_bus, gb, np.asarray(meta["gen_qmin_pu"], dtype=np.float32))
        np.add.at(qmax_at_bus, gb, np.asarray(meta["gen_qmax_pu"], dtype=np.float32))
    return {
        "v_min_pu": np.asarray(meta["v_min_pu"], dtype=np.float32),
        "v_max_pu": np.asarray(meta["v_max_pu"], dtype=np.float32),
        "pmin_at_bus": pmin_at_bus,
        "pmax_at_bus": pmax_at_bus,
        "qmin_at_bus": qmin_at_bus,
        "qmax_at_bus": qmax_at_bus,
        "has_gen": np.asarray(meta["has_gen"], dtype=np.float32),
    }


def apply_warmstart(
    net,
    v_pu_per_bus: np.ndarray,        # (N_bus,)
    theta_rad_per_bus: np.ndarray,   # (N_bus,)
    pg_pu_per_bus: np.ndarray,       # (N_bus,) sum of gens at each bus
    qg_pu_per_bus: np.ndarray,       # (N_bus,)
    base_mva: float,
    *,
    mode: str = "vp_clip",
    bus_bounds: dict | None = None,
) -> dict:
    """Inject the GNN prediction into pandapower as PYPOWER's initial primal point.

    Three modes (see module docstring for citations):

      vp_clip    -- Baker 2019. Project V to [V_min, V_max] and P_g to
                    [P_min, P_max] per bus, then inject ONLY V and P_g.
                    Leave theta=0 (flat) and don't touch Q_g; the solver
                    derives them. Lower-dimensional warm-start surface =>
                    fewer places for surrogate noise to corrupt the IP
                    starting basin.

      full_clip  -- DeepOPF/Pan 2020. Project V, P_g, Q_g onto their boxes
                    and inject all four channels (theta unbounded, used raw).

      legacy     -- Original behavior: inject all four channels raw, no
                    projection. Strictly worse than full_clip; see Baker
                    2019 Fig. 5 for why.

    The L1 prediction is per-bus (zeros at non-gen buses). We rely on the
    PGLearn / pandapower test cases having at most one gen or ext_grid per
    bus, which holds for case14 / case30 / case57 / case118.

    Returns a diagnostic dict:
      {
        "v_clip_count":   how many of N_bus voltage entries got clipped,
        "pg_clip_count":  how many of #gens P_g entries got clipped,
        "qg_clip_count":  how many Q_g entries got clipped (full_clip only),
      }
    so the caller can aggregate clip rates per model.
    """
    if mode not in ("vp_clip", "full_clip", "legacy"):
        raise ValueError(f"Unknown ws mode: {mode!r}")

    n_bus = len(net.bus)
    bus_index = net.bus.index
    bus_bounds = bus_bounds or {}

    # ---- Project predictions onto box bounds --------------------------
    if mode in ("vp_clip", "full_clip"):
        v_min = bus_bounds.get("v_min_pu",
                               np.full(n_bus, 0.94, dtype=np.float32))
        v_max = bus_bounds.get("v_max_pu",
                               np.full(n_bus, 1.06, dtype=np.float32))
        pmin = bus_bounds.get("pmin_at_bus")
        pmax = bus_bounds.get("pmax_at_bus")
        qmin = bus_bounds.get("qmin_at_bus")
        qmax = bus_bounds.get("qmax_at_bus")
        has_gen = bus_bounds.get("has_gen")

        v_proj = np.clip(v_pu_per_bus, v_min, v_max)
        # Only count P_g / Q_g clips at buses that actually have a gen, so
        # the rate is "fraction of gen slots clipped" not "fraction of
        # buses where the prediction at a non-gen bus rounded to 0".
        if pmin is not None and pmax is not None:
            pg_proj = np.clip(pg_pu_per_bus, pmin, pmax)
        else:
            pg_proj = pg_pu_per_bus.copy()

        if mode == "full_clip" and qmin is not None and qmax is not None:
            qg_proj = np.clip(qg_pu_per_bus, qmin, qmax)
        else:
            qg_proj = qg_pu_per_bus

        v_clip_count = int(np.sum(np.abs(v_proj - v_pu_per_bus) > 1e-9))
        if has_gen is not None:
            pg_clip_count = int(np.sum(
                (np.abs(pg_proj - pg_pu_per_bus) > 1e-9) & (has_gen > 0.5)
            ))
            qg_clip_count = int(np.sum(
                (np.abs(qg_proj - qg_pu_per_bus) > 1e-9) & (has_gen > 0.5)
            )) if mode == "full_clip" else 0
        else:
            pg_clip_count = int(np.sum(np.abs(pg_proj - pg_pu_per_bus) > 1e-9))
            qg_clip_count = (
                int(np.sum(np.abs(qg_proj - qg_pu_per_bus) > 1e-9))
                if mode == "full_clip" else 0
            )
    else:
        v_proj = v_pu_per_bus
        pg_proj = pg_pu_per_bus
        qg_proj = qg_pu_per_bus
        v_clip_count = pg_clip_count = qg_clip_count = 0

    # ---- Inject into pandapower input tables --------------------------
    if len(net.gen) > 0:
        gen_buses = net.gen["bus"].values.astype(int)
        net.gen.loc[:, "p_mw"] = pg_proj[gen_buses] * base_mva
        net.gen.loc[:, "vm_pu"] = v_proj[gen_buses]
    if len(net.ext_grid) > 0:
        eg_buses = net.ext_grid["bus"].values.astype(int)
        net.ext_grid.loc[:, "vm_pu"] = v_proj[eg_buses]

    # ---- Inject into result tables (consumed by init="results") ------
    # vp_clip: flat angles (Baker default). Other modes: predicted theta.
    if mode == "vp_clip":
        va_seed = np.zeros(n_bus, dtype=float)
    else:
        va_seed = np.rad2deg(theta_rad_per_bus).astype(float)

    net.res_bus = pd.DataFrame(
        {
            "vm_pu": v_proj.astype(float),
            "va_degree": va_seed,
            "p_mw": np.zeros(n_bus, dtype=float),
            "q_mvar": np.zeros(n_bus, dtype=float),
        },
        index=bus_index,
    )

    # Baker 2019 explicitly does NOT seed Q_g -- the IP solver derives it
    # from the predicted V profile via KCL. Skipping res_gen / res_ext_grid
    # in vp_clip is intentional and matches the literature recipe.
    if mode in ("full_clip", "legacy"):
        if len(net.gen) > 0:
            net.res_gen = pd.DataFrame(
                {
                    "p_mw": pg_proj[gen_buses] * base_mva,
                    "q_mvar": qg_proj[gen_buses] * base_mva,
                    "vm_pu": v_proj[gen_buses],
                    "va_degree": np.rad2deg(theta_rad_per_bus[gen_buses]),
                },
                index=net.gen.index,
            )
        if len(net.ext_grid) > 0:
            net.res_ext_grid = pd.DataFrame(
                {
                    "p_mw": pg_proj[eg_buses] * base_mva,
                    "q_mvar": qg_proj[eg_buses] * base_mva,
                    "vm_pu": v_proj[eg_buses],
                    "va_degree": np.rad2deg(theta_rad_per_bus[eg_buses]),
                },
                index=net.ext_grid.index,
            )
        if len(net.load) > 0:
            net.res_load = pd.DataFrame(
                {
                    "p_mw": net.load["p_mw"].values.astype(float),
                    "q_mvar": net.load["q_mvar"].values.astype(float),
                },
                index=net.load.index,
            )

    return {
        "v_clip_count": v_clip_count,
        "pg_clip_count": pg_clip_count,
        "qg_clip_count": qg_clip_count,
    }


def solve_warmstarted(net) -> dict:
    """OPF solve with init='results'. Mirrors benchmark_baseline.solve_one."""
    t0 = time.perf_counter()
    try:
        pp.runopp(net, verbose=False, init="results")
        elapsed = time.perf_counter() - t0
        return {
            "converged": bool(net.OPF_converged),
            "secs": elapsed,
            "iterations": _extract_iterations(net),
            "cost": float(net.res_cost) if hasattr(net, "res_cost") else None,
            "error": None,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "converged": False,
            "secs": elapsed,
            "iterations": _extract_iterations(net),
            "cost": None,
            "error": str(exc)[:200],
        }


# --- run-directory discovery + inference ------------------------------------

def _find_loadable_fold(run_dir: Path) -> Path | None:
    """Return the first fold_<k>/ that has both best.pt and stats.pt.

    Prefers fold_0; otherwise picks the lowest-numbered fold that has the
    artifacts. Some cloud-training jobs (e.g. our linear run) only saved
    artifacts to one fold, so we can't hardcode fold_0.
    """
    fold_dirs = sorted(
        (p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("fold_")),
        key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 1_000_000,
    )
    for fd in fold_dirs:
        if (fd / "best.pt").exists() and (fd / "stats.pt").exists():
            return fd
    return None


def discover_runs(runs_root: Path, case_name: str) -> list[tuple[Path, Path]]:
    """Find every (run_dir, fold_dir) under runs_root that targets `case_name`."""
    if not runs_root.exists():
        return []
    out: list[tuple[Path, Path]] = []
    for p in sorted(runs_root.iterdir()):
        if not p.is_dir():
            continue
        cfg_path = p / "config.yaml"
        if not cfg_path.exists():
            continue
        cfg = yaml.safe_load(open(cfg_path))
        if cfg.get("case_name") != case_name:
            continue
        fold_dir = _find_loadable_fold(p)
        if fold_dir is None:
            continue
        out.append((p, fold_dir))
    return out


def run_inference(
    run_dir: Path,
    fold_dir: Path,
    data_list,
    meta: dict,
    scenario_idx: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Single batched forward pass over the chosen scenarios.

    Returns (v_pu, theta_rad, pg_pu_bus, qg_pu_bus, total_secs) where each
    array is shaped (n_scn, n_bus). The targets are denormalized back to pu.
    """
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    bundle = torch.load(fold_dir / "stats.pt", map_location="cpu",
                        weights_only=False)
    stats = bundle["stats"]
    x_mean, x_std = stats["x_mean"], stats["x_std"]

    # Standardize x in a fresh copy of every selected scenario; leave the
    # original data_list untouched so we can rerun for other models.
    selected = []
    for i in scenario_idx:
        d = data_list[int(i)].clone()
        d.x = (d.x - x_mean) / x_std
        selected.append(d)

    model = build_model(cfg["model"], meta, cfg["hidden_dim"], cfg["num_layers"]).to(device)
    state = torch.load(fold_dir / "best.pt", map_location=device,
                       weights_only=False)
    model.load_state_dict(state)
    model.eval()

    n_bus = meta["n_bus"]
    preds_per_scn = []
    loader = DataLoader(selected, batch_size=batch_size, shuffle=False)

    # Warm the kernels so the first batch's CUDA-context init time isn't
    # billed to the model. Negligible on CPU, real on GPU.
    with torch.no_grad():
        if len(selected):
            _ = model(next(iter(loader)).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = denormalize_y(model(batch), stats)        # (B*N, 4)
            pred = pred.view(batch.num_graphs, n_bus, 4).cpu().numpy()
            preds_per_scn.append(pred)
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    pred_all = np.concatenate(preds_per_scn, axis=0)         # (n_scn, N, 4)
    v_pu = pred_all[:, :, 0]
    theta_rad = pred_all[:, :, 1]
    pg_pu_bus = pred_all[:, :, 2]
    qg_pu_bus = pred_all[:, :, 3]
    return v_pu, theta_rad, pg_pu_bus, qg_pu_bus, elapsed


# --- per-model evaluation loop ---------------------------------------------

def evaluate_model(
    run_dir: Path,
    fold_dir: Path,
    case_name: str,
    data_list,
    meta: dict,
    scenario_idx: np.ndarray,
    p_d_load: np.ndarray,
    q_d_load: np.ndarray,
    load_bus: np.ndarray,
    base_mva: float,
    batch_size: int,
    device: torch.device,
    *,
    ws_mode: str,
    bus_bounds: dict,
) -> dict:
    """Run inference + warm-started OPF on every selected scenario."""
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    model_name = cfg["model"]
    n_scn = scenario_idx.shape[0]
    print(f"  -- {run_dir.name} ({model_name}, {fold_dir.name}) -- "
          f"inference ({n_scn} scenarios)…", flush=True)
    v_pu, theta_rad, pg_bus, qg_bus, infer_secs = run_inference(
        run_dir, fold_dir, data_list, meta, scenario_idx, batch_size, device,
    )
    ms_per_scn = 1000.0 * infer_secs / max(n_scn, 1)
    print(f"     inference: {infer_secs:.3f} s total ({ms_per_scn:.2f} ms/scenario)")
    print(f"     ws-mode: {ws_mode}", flush=True)

    # Slot counts for normalizing clip rates downstream.
    n_bus = int(meta["n_bus"])
    n_gen_slots = int((bus_bounds.get("has_gen", np.zeros(n_bus)) > 0.5).sum())

    results = []
    v_clip_total = 0
    pg_clip_total = 0
    qg_clip_total = 0
    t_start = time.perf_counter()
    for k, scn in enumerate(scenario_idx):
        net = build_net(case_name)
        apply_scenario(net, p_d_load[scn], q_d_load[scn], load_bus, base_mva)
        clip_info = apply_warmstart(
            net, v_pu[k], theta_rad[k], pg_bus[k], qg_bus[k], base_mva,
            mode=ws_mode, bus_bounds=bus_bounds,
        )
        v_clip_total += clip_info["v_clip_count"]
        pg_clip_total += clip_info["pg_clip_count"]
        qg_clip_total += clip_info["qg_clip_count"]
        row = solve_warmstarted(net)
        row["scenario_idx"] = int(scn)
        results.append(row)
        if (k + 1) % 25 == 0:
            done = k + 1
            convs = [r for r in results if r["converged"]]
            avg = float(np.mean([r["secs"] for r in convs])) if convs else 0.0
            elapsed = time.perf_counter() - t_start
            eta = elapsed / done * (n_scn - done)
            print(f"       {done:>4}/{n_scn}  conv={len(convs):>4}/{done}"
                  f"  avg_secs={avg:.3f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    convs = [r for r in results if r["converged"]]
    times = np.array([r["secs"] for r in convs]) if convs else np.array([])
    iters = np.array([r["iterations"] for r in convs
                      if r.get("iterations") is not None])

    # Clip rate = fraction of clipped slots over (slots/scenario * n_scn).
    v_slots = max(n_bus * n_scn, 1)
    g_slots = max(n_gen_slots * n_scn, 1)
    clip_summary = {
        "v_clip_rate":  float(v_clip_total / v_slots),
        "pg_clip_rate": float(pg_clip_total / g_slots),
        "qg_clip_rate": float(qg_clip_total / g_slots),
        "v_clip_per_scn":  float(v_clip_total / max(n_scn, 1)),
        "pg_clip_per_scn": float(pg_clip_total / max(n_scn, 1)),
        "qg_clip_per_scn": float(qg_clip_total / max(n_scn, 1)),
        "n_bus_per_scn": int(n_bus),
        "n_gen_slots_per_scn": int(n_gen_slots),
    }
    print(f"     warm-start point feasibility (avg per scenario):")
    print(f"       V  clipped {clip_summary['v_clip_per_scn']:.2f}/{n_bus}"
          f"  ({clip_summary['v_clip_rate']:.1%})")
    print(f"       Pg clipped {clip_summary['pg_clip_per_scn']:.2f}/{n_gen_slots}"
          f"  ({clip_summary['pg_clip_rate']:.1%})")
    if ws_mode == "full_clip":
        print(f"       Qg clipped {clip_summary['qg_clip_per_scn']:.2f}/{n_gen_slots}"
              f"  ({clip_summary['qg_clip_rate']:.1%})")

    summary = {
        "run": run_dir.name,
        "fold": fold_dir.name,
        "model": model_name,
        "case": case_name,
        "ws_mode": ws_mode,
        "n_scn": int(n_scn),
        "n_converged": int(len(convs)),
        "convergence_rate": float(len(convs) / n_scn) if n_scn else 0.0,
        "infer_secs_total": float(infer_secs),
        "infer_ms_per_scn": float(ms_per_scn),
        "solve_secs_mean": float(times.mean()) if times.size else 0.0,
        "solve_secs_p50": float(np.median(times)) if times.size else 0.0,
        "solve_secs_p95": float(np.percentile(times, 95)) if times.size else 0.0,
        "solve_secs_total": float(times.sum()) if times.size else 0.0,
        "iter_mean": float(iters.mean()) if iters.size else None,
        "iter_p50": float(np.median(iters)) if iters.size else None,
        "iter_p95": float(np.percentile(iters, 95)) if iters.size else None,
        "iter_total": int(iters.sum()) if iters.size else None,
        "clip": clip_summary,
    }
    return {"summary": summary, "results": results}


# --- comparison + reporting -------------------------------------------------

def load_baseline_summary(case_name: str, baseline_path: Path | None) -> dict | None:
    """Read the flat-start summary block. Returns None if the JSON is missing."""
    if baseline_path is None:
        baseline_path = Path("runs") / f"baseline_{base_case_key(case_name)}.json"
    if not baseline_path.exists():
        return None
    blob = json.load(open(baseline_path))
    return blob.get("summary")


def print_comparison(case_name: str, baseline: dict | None,
                     model_summaries: list[dict]) -> None:
    print(f"\n=== Warm-start vs flat start ({case_name}) ===")
    if baseline is None:
        print("  (no baseline JSON found - run benchmark_baseline.py first to "
              "see ratios)")
        flat_iters = flat_secs = None
    else:
        flat_iters = baseline.get("iter_mean")
        flat_secs = baseline.get("secs_mean")
        flat_p95 = baseline.get("secs_p95")
        flat_conv = baseline.get("convergence_rate", 0.0)
        n_run = baseline.get("n_run", 0)
        print(f"  flat start (n={n_run}):  conv={flat_conv:.1%}  "
              f"iters_mu={flat_iters if flat_iters is not None else 'n/a'}  "
              f"solve_mu={flat_secs:.3f}s  solve_p95={flat_p95:.3f}s")

    hdr = (f"  {'model':<10}{'conv':>8}{'iters_mu':>10}{'iter_red':>10}"
           f"{'solve_mu':>10}{'solve_red':>11}"
           f"{'infer_ms':>10}{'e2e_mu':>10}{'speedup':>10}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for s in model_summaries:
        infer_per_scn_secs = s["infer_ms_per_scn"] / 1000.0
        warm_iters = s["iter_mean"]
        warm_solve = s["solve_secs_mean"]
        e2e_warm = warm_solve + infer_per_scn_secs

        if flat_iters is not None and warm_iters is not None and flat_iters > 0:
            iter_red = (flat_iters - warm_iters) / flat_iters
            iter_red_str = f"{iter_red:>+9.1%}"
        else:
            iter_red_str = "    n/a"

        if flat_secs is not None and flat_secs > 0:
            solve_red = (flat_secs - warm_solve) / flat_secs
            solve_red_str = f"{solve_red:>+10.1%}"
            speedup = flat_secs / e2e_warm if e2e_warm > 0 else float("nan")
            speedup_str = f"{speedup:>9.2f}x"
        else:
            solve_red_str = "      n/a"
            speedup_str = "      n/a"

        print(
            f"  {s['model']:<10}"
            f"{s['convergence_rate']:>7.1%} "
            f"{warm_iters if warm_iters is not None else 0.0:>10.2f}"
            f"{iter_red_str:>10}"
            f"{warm_solve:>10.3f}"
            f"{solve_red_str:>11}"
            f"{s['infer_ms_per_scn']:>10.2f}"
            f"{e2e_warm:>10.3f}"
            f"{speedup_str:>10}"
        )


# --- entry point ------------------------------------------------------------

def pick_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_npz(case_name: str, data_dir: Path) -> dict:
    """Same lookup logic as benchmark_baseline.load_npz."""
    candidates = [
        data_dir / f"{case_name}_pglearn_opf.npz",
        data_dir / f"{case_name}_opf.npz",
        data_dir / f"{base_case_key(case_name)}_pglearn_opf.npz",
        data_dir / f"{base_case_key(case_name)}_opf.npz",
    ]
    for p in candidates:
        if p.exists():
            print(f"  loaded {p.name}")
            return p
    raise FileNotFoundError(
        f"No NPZ for {case_name} under {data_dir}. Tried: {[c.name for c in candidates]}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="case14",
                        help="Pandapower case key OR L1 case_name "
                             "(e.g. 'case14' or 'case14_pglearn'). The script "
                             "auto-discovers runs under --runs-root whose "
                             "config.yaml.case_name matches.")
    parser.add_argument("--n", type=int, default=100,
                        help="Scenarios to evaluate. Same seed as the baseline.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Must match the baseline seed for an apples-to-apples "
                             "scenario subset.")
    parser.add_argument("--runs-root", default="../level_1_opf_surrogate/runs_cloud/runs",
                        help="Where the per-run subdirs live (cloud-trained runs).")
    parser.add_argument("--runs", nargs="+", default=None,
                        help="Override auto-discovery; pick specific run dirs.")
    parser.add_argument("--data-path", default="../level_0_infrastructure/data",
                        help="Directory holding the L0 NPZ files.")
    parser.add_argument("--baseline", default=None,
                        help="Path to runs/baseline_<case>.json. Defaults to the "
                             "match for this --case prefix.")
    parser.add_argument("--out", default=None,
                        help="Output JSON. Defaults to runs/warmstart_<case>.json.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--ws-mode",
        choices=("vp_clip", "full_clip", "legacy"),
        default="vp_clip",
        help=(
            "How to project + inject the GNN prediction. "
            "'vp_clip' (default) = Baker 2019 recipe: clip V to "
            "[V_min,V_max] and P_g to [P_min,P_max], inject only those, "
            "leave theta=0 and Q_g free. "
            "'full_clip' = DeepOPF/Pan 2020: clip V/P_g/Q_g and inject all "
            "four channels. "
            "'legacy' = inject all four channels raw, no projection."
        ),
    )
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    data_dir = Path(args.data_path)
    device = pick_device(args.device)

    # Resolve runs --------------------------------------------------------
    run_pairs: list[tuple[Path, Path]]
    if args.runs:
        run_pairs = []
        for r in args.runs:
            rp = Path(r)
            fold = _find_loadable_fold(rp)
            if fold is None:
                print(f"  warning: skipping {rp} (no loadable fold)")
                continue
            run_pairs.append((rp, fold))
    else:
        candidates = [args.case, f"{args.case}_pglearn", base_case_key(args.case)]
        run_pairs = []
        for cn in candidates:
            run_pairs = discover_runs(runs_root, cn)
            if run_pairs:
                args.case = cn  # use the L1 spelling from here on
                break
    if not run_pairs:
        print(f"No usable runs under {runs_root} for --case {args.case!r}.")
        return

    print(f"Found {len(run_pairs)} run(s) for case_name={args.case!r}:")
    for rp, fp in run_pairs:
        print(f"  - {rp.name} ({fp.name})")

    # Load data once and re-use across models -----------------------------
    npz_path = load_npz(args.case, data_dir)
    blob = dict(np.load(npz_path))
    p_d_load = blob["p_d_pu"].astype(np.float32)
    q_d_load = blob["q_d_pu"].astype(np.float32)
    load_bus = blob["load_bus"].astype(np.int64)
    base_mva = float(blob["base_mva"])
    n_total = p_d_load.shape[0]
    print(f"{args.case}: {n_total} scenarios, base_mva={base_mva}, "
          f"n_loads={load_bus.shape[0]}")

    rng = np.random.default_rng(args.seed)
    if args.n > n_total:
        scenario_idx = np.arange(n_total)
    else:
        scenario_idx = rng.choice(n_total, size=args.n, replace=False)

    print(f"Loading PyG dataset…")
    data_list, meta = load_scenarios(npz_path)

    # Pre-compute per-bus aggregate bounds once for the projection step.
    bus_bounds = build_bus_bounds(meta)
    print(f"Warm-start mode: {args.ws_mode}")

    # Per-model evaluation -----------------------------------------------
    summaries: list[dict] = []
    per_run_records = {}
    for run_dir, fold_dir in run_pairs:
        bundle = evaluate_model(
            run_dir=run_dir,
            fold_dir=fold_dir,
            case_name=args.case,
            data_list=data_list,
            meta=meta,
            scenario_idx=scenario_idx,
            p_d_load=p_d_load,
            q_d_load=q_d_load,
            load_bus=load_bus,
            base_mva=base_mva,
            batch_size=args.batch_size,
            device=device,
            ws_mode=args.ws_mode,
            bus_bounds=bus_bounds,
        )
        summaries.append(bundle["summary"])
        per_run_records[run_dir.name] = bundle["results"]

    # Comparison + dump --------------------------------------------------
    baseline = load_baseline_summary(
        args.case, Path(args.baseline) if args.baseline else None,
    )
    print_comparison(args.case, baseline, summaries)

    # Default output path encodes the ws-mode so a single case can hold
    # multiple ablations side by side without overwriting.
    if args.out:
        out_path = Path(args.out)
    else:
        suffix = "" if args.ws_mode == "vp_clip" else f"_{args.ws_mode}"
        out_path = (Path("runs")
                    / f"warmstart_{base_case_key(args.case)}{suffix}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "case": args.case,
            "n_scn": int(scenario_idx.shape[0]),
            "seed": int(args.seed),
            "device": str(device),
            "ws_mode": args.ws_mode,
            "baseline_summary": baseline,
            "summaries": summaries,
            "results": per_run_records,
        },
        open(out_path, "w"),
        indent=2,
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
