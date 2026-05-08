"""Download the PGLearn-Small monorepo, AC-OPF primal only.

The repo is at https://huggingface.co/datasets/PGLearn/PGLearn-Small. It bundles
all the small IEEE cases (14, 30, 57, 89_pegase, 118, 300) into one tree with
this layout:

    <case>/
        case.json
        <split>/                      train | test | infeasible
            input.h5.gz               per-scenario varying inputs (pd, qd, ...)
            <formulation>/            ACOPF | DCOPF | SOCOPF
                primal.h5.gz          OPF primal solution
                dual.h5.gz            KKT duals (we don't need these at L1)
                meta.h5.gz            solver status + objective value

We only pull `case.json`, `input.h5.gz`, and `ACOPF/{primal,meta}.h5.gz` for
the cases we ask for. Everything else (duals, DC/SOC, infeasible split) is
skipped.

Usage:
    python download_pglearn.py --cases 14_ieee
    python download_pglearn.py --cases 14_ieee 30_ieee 57_ieee 118_ieee
    python download_pglearn.py --cases 118_ieee --no-test   # skip test split
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "PGLearn/PGLearn-Small"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases", nargs="+", default=["14_ieee"],
        help="Case names under PGLearn-Small. Choices include "
             "14_ieee, 30_ieee, 57_ieee, 89_pegase, 118_ieee, 300_ieee.",
    )
    parser.add_argument(
        "--out", default=str(Path(__file__).parent / "pglearn"),
        help="Where to write the downloaded tree.",
    )
    parser.add_argument(
        "--no-test", action="store_true",
        help="Skip the test split (saves ~20%% per case).",
    )
    args = parser.parse_args()

    splits = ("train",) if args.no_test else ("train", "test")
    allow_patterns: list[str] = []
    for case in args.cases:
        # The case file is gzipped on HF (case.json.gz, not case.json).
        # config.toml is the data-generation config used by PGLearn.jl; tiny
        # and useful as provenance for the resulting NPZ.
        allow_patterns += [
            f"{case}/case.json.gz",
            f"{case}/config.toml",
        ]
        for split in splits:
            allow_patterns += [
                f"{case}/{split}/input.h5.gz",
                f"{case}/{split}/ACOPF/primal.h5.gz",
                f"{case}/{split}/ACOPF/meta.h5.gz",
            ]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {len(args.cases)} case(s) into {out_dir}")
    print(f"Splits: {', '.join(splits)}")
    print(f"Patterns: {len(allow_patterns)} ({len(allow_patterns) // (len(splits) * 3 + 1)} per case)")
    print()

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=allow_patterns,
    )

    print()
    print(f"Done. Files under {out_dir}")
    print("Each case dir contains: case.json + train/test split with input.h5.gz, ACOPF/primal.h5.gz, ACOPF/meta.h5.gz")


if __name__ == "__main__":
    main()
