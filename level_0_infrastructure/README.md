# Level 0 — Infrastructure: dataset and solver of record

Two paths into the same canonical NPZ schema, both writing into `data/`:

```
level_0_infrastructure/
├── data/                                         <- canonical output, both paths land here
│
├── perturbation_sampling/                        <- pandapower self-generation
│   ├── generate.py                                  draw load perturbations, runopp, dump NPZ
│   ├── config.yaml / config_smoke.yaml
│   └── README.md
│
└── PGLearn/                                      <- ingest the published PGLearn-Small dataset
    ├── download_pglearn.py                          huggingface_hub snapshot, AC-OPF primal only
    ├── pglearn_ingest.py                            HDF5 -> our NPZ schema
    └── pglearn/                                     downloaded files (gitignored)
```

## When to use which

| | self-gen (pandapower) | PGLearn (Hugging Face) |
|---|---|---|
| Use for | L1/L2 small / dev iteration; **L3 manipulation counterfactuals** (need to re-solve with markups) | L1/L2 benchmark numbers, comparable to published results; bigger cases (case57, case118) |
| Solver | pandapower's `runopp` (Ipopt) | Same Ipopt, but PGLearn's JuMP+Ipopt formulation |
| Sampling | independent per-load uniform perturbation | global + local correlated noise (paper §3.1) |
| Cost convention | `$/MWh` (pandapower native) | `$/pu` — the ingester divides by `base_mva` so output matches `$/MWh` |
| Scenarios per case | as many as you generate (slow on case118) | up to ~750k pre-solved (~minutes to ingest) |
| Default output filename | `case<N>_opf.npz` | `case<N>_pglearn_opf.npz` |

The two filenames live side by side in `data/` so you can train on either by setting `case_name` in the L1 config.

## Canonical NPZ schema

Both paths produce the same keys; the L1 `dataset.py` reads them without caring which produced them.

**Static (per grid):**

| key | shape | dtype | meaning |
|---|---|---|---|
| `bus_types` | `(N,)` | int64 | 0 slack, 1 PV, 2 PQ |
| `edge_index` | `(2, 2E)` | int64 | undirected, both directions, 0-based |
| `edge_attr` | `(2E, 3)` | float32 | per directed edge: `(r, x, b_shunt)` in pu |
| `edge_smax_pu` | `(2E,)` | float32 | per directed edge: `S_max` in pu |
| `v_min_pu`, `v_max_pu` | `(N,)` | float32 | bus voltage bounds |
| `gen_bus` | `(G,)` | int64 | bus index of each generator (0-based) |
| `gen_pmin_pu`, `gen_pmax_pu` | `(G,)` | float32 | active-power bounds |
| `gen_qmin_pu`, `gen_qmax_pu` | `(G,)` | float32 | reactive-power bounds |
| `gen_cost_c0`, `gen_cost_c1`, `gen_cost_c2` | `(G,)` | float32 | quadratic cost coefficients in `$/MWh` (PGLearn ingest converts from per-pu) |
| `base_mva` | scalar | float32 | usually 100.0 |
| `load_bus` | `(L,)` | int64 | bus index of each load |

**Per scenario:**

| key | shape | dtype | meaning |
|---|---|---|---|
| `p_d_pu`, `q_d_pu` | `(S, L)` | float32 | per-load active/reactive demand |
| `p_g_pu`, `q_g_pu` | `(S, G)` | float32 | OPF-optimal dispatch per generator |
| `v_mag_pu` | `(S, N)` | float32 | OPF-optimal voltage magnitude per bus |
| `theta_rad` | `(S, N)` | float32 | OPF-optimal voltage angle per bus (rad) |
| `cost` | `(S,)` | float32 | OPF objective value (`$/h` if c1 is in `$/MWh`) |

## Quick start: PGLearn case14

```powershell
conda activate c01-gnn
pip install --upgrade huggingface_hub h5py pyarrow

cd "level_0_infrastructure/PGLearn"
python download_pglearn.py --cases 14_ieee
python pglearn_ingest.py --case 14_ieee
# -> ../data/case14_pglearn_opf.npz
```

Then in `level_1_opf_surrogate/config.yaml` set `case_name: case14_pglearn`.

## Quick start: self-generated case14

```powershell
cd "level_0_infrastructure/perturbation_sampling"
python generate.py --config config_smoke.yaml   # 100 scenarios, ~10s
python generate.py --config config.yaml         # 5000 scenarios, parallel
# -> ../data/case14_opf.npz
```

## Subtleties to know about

**PGLearn's per-unit cost convention.** PGLearn stores `c1` such that the
objective is `sum_g c1_g * P_g_pu`, not `sum_g c1_g * P_g_MW`. The ingester
divides by `base_mva` so the saved NPZ uses pandapower's `$/MWh` convention.
Both `evaluate.py` and the manipulation work assume the `$/MWh` convention;
don't skip this conversion.

**Synchronous condensers.** PGLearn case14 (and others) include "generators"
with `pmin = pmax = 0` — these are reactive-only support devices. Our
`has_gen` indicator and the L1 hinge penalty handle them correctly (the model
learns to predict `P_g = 0` for those buses), but `p_violation_rate` is
unforgiving toward them: any predicted `|P_g| > 1e-3` flags a violation. A
fully trained L1 model gets close enough; smoke runs (5 epochs) often don't.

**N-1 datasets.** PGLearn also publishes `*-nminus1` variants where
`gen_status` and `branch_status` vary per scenario. The default
`download_pglearn.py` pulls the base (no-contingency) dataset; we ignore
status flags. Adding contingencies is L4 work.
