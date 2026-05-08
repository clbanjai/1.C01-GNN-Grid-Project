# Level 0 — Perturbation sampling (self-generated OPF scenarios)

Alternate entry point under `perturbation_sampling/`: same idea as the parent
infrastructure folder (random load multipliers → `pandapower.runopp` → NPZ),
kept as a **standalone** script with its own `config.yaml` next to
`generate.py`.

## What's here

```
level_0_infrastructure/perturbation_sampling/
├── config.yaml         default knobs (case, n_scenarios, load scale, workers)
├── config_smoke.yaml   small run for debugging
├── generate.py         parallel AC OPF dataset builder
└── data/               optional local output directory (see config `out_dir`)
```

The **canonical** L0 layout for this project is still
`level_0_infrastructure/generate.py` + `level_0_infrastructure/data/`.
Use this subfolder if you want an isolated copy of the generator without
touching the main tree.

## How to run

```bash
conda activate c01-gnn
cd "level_0_infrastructure/perturbation_sampling"

python generate.py --config config_smoke.yaml
python generate.py --config config.yaml
```

Output path comes from `out_dir` in the YAML (default `data/` relative to the
current working directory, i.e. `perturbation_sampling/data/`).

## Schema

The NPZ keys match the main infrastructure README (per-load demand, per-bus
state, generator dispatch, shared static metadata). See
`../README.md` or `hello.md` / L0 docs for the full table.
