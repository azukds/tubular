"""Sweep ``POLARS_MAX_THREADS`` against batch size for the full tubular pipeline.

Polars reads ``POLARS_MAX_THREADS`` once, at import, so each thread setting is
run in its own subprocess. Each worker fits the pipeline once, then times
``pipe.transform`` on polars frames of increasing row count. This is to check
whether limiting polars to one thread helps single row (live scoring) latency
and where, if anywhere, it starts to hurt bulk throughput.

Usage (from the profiling directory)::

    uv run python benchmark_threads.py
    uv run python benchmark_threads.py --threads default 1 2 4 --rows 1 100 10000 1000000
    uv run python benchmark_threads.py --output threads.md
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess  # noqa: S404
import sys
import warnings

DEFAULT = "default"


def _iterations(n_rows: int, base: int) -> int:
    """Fewer repeats for big frames, so the sweep stays quick."""
    return max(5, min(base, int(base * 1000 / max(n_rows, 1))))


def worker(rows: list[int], fit_rows: int, iterations: int, warmup: int) -> None:
    """Fit once and time transform per row count, printing JSON to stdout."""
    import create_dataset as create  # noqa: PLC0415
    import polars as pl  # noqa: PLC0415
    from benchmark_pipeline import _make_pipeline, _target, _time_once  # noqa: PLC0415

    warnings.simplefilter("ignore")

    df = create.create_dataset(max(fit_rows, *rows))
    pipe = _make_pipeline()
    train = df.head(fit_rows)
    pipe.fit(train, _target(train))

    out = {"pool_size": pl.thread_pool_size(), "medians": {}, "p95": {}}
    for n in rows:
        frame = df.head(n)
        for _ in range(warmup):
            pipe.transform(frame)
        times = sorted(
            _time_once(lambda f=frame: pipe.transform(f))
            for _ in range(_iterations(n, iterations))
        )
        out["medians"][n] = statistics.median(times)
        out["p95"][n] = times[min(len(times) - 1, int(0.95 * len(times)))]
    print(json.dumps(out))


def _fmt(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds * 1e6:.0f} µs"


def run_setting(setting: str, args: argparse.Namespace) -> dict:
    """Run one worker subprocess with the given POLARS_MAX_THREADS."""
    env = os.environ.copy()
    env.pop("POLARS_MAX_THREADS", None)
    if setting != DEFAULT:
        env["POLARS_MAX_THREADS"] = setting
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--worker",
        "--rows",
        *map(str, args.rows),
        "--fit-rows",
        str(args.fit_rows),
        "--iterations",
        str(args.iterations),
        "--warmup",
        str(args.warmup),
    ]
    proc = subprocess.run(  # noqa: S603
        cmd, env=env, capture_output=True, text=True, check=True
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    """Run the sweep and print a markdown table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", nargs="+", default=[DEFAULT, "1", "2", "4"])
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[1, 10, 100, 1_000, 10_000, 100_000]
    )
    parser.add_argument("--fit-rows", type=int, default=100_000)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", help="optional path to write the markdown to")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        worker(args.rows, args.fit_rows, args.iterations, args.warmup)
        return

    results = {}
    for setting in args.threads:
        print(f"POLARS_MAX_THREADS={setting}...", flush=True)
        results[setting] = run_setting(setting, args)

    lines = [
        "### Polars pipeline transform vs POLARS_MAX_THREADS (median / p95)",
        "",
        f"- CPUs: {os.cpu_count()} logical",
        f"- Pipeline fitted on {args.fit_rows:,} rows",
        "",
        "| Rows | "
        + " | ".join(f"{s} ({results[s]['pool_size']} threads)" for s in args.threads)
        + " |",
        "|---|" + "---|" * len(args.threads),
    ]
    for n in args.rows:
        cells = [
            f"{_fmt(results[s]['medians'][str(n)])} / {_fmt(results[s]['p95'][str(n)])}"
            for s in args.threads
        ]
        lines.append(f"| {n:,} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print("\n" + text)
    if args.output:
        pathlib.Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
