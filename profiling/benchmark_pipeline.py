"""Time fit and transform of a realistic tubular pipeline on pandas and polars.

Reports three things, as markdown tables suitable for the README:

1. ``fit`` wall time for the full pipeline at several row counts.
2. Bulk ``transform`` wall time for the full pipeline at several row counts.
3. Single row transform, comparing
   - applying pre-built ``get_transform_exprs`` expressions (construction excluded), with
   - calling ``.transform`` on the same steps and on the full pipeline.

Usage (from the repo root)::

    uv run python profiling/benchmark_pipeline.py
    uv run python profiling/benchmark_pipeline.py --rows 100000 1000000 --output profiling/results.md

Timings are machine dependent: quote them in the README with the machine and
library versions printed in the header.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import pathlib
import platform
import statistics
import time
import warnings
from datetime import date

import create_dataset as create
import pandas as pd
import polars as pl
from pipeline_generator import TubularPipelineGenerator
from sklearn.pipeline import Pipeline

from tubular._utils import _convert_dataframe_to_narwhals
from tubular.pipeline import apply_transform_exprs, gather_transform_exprs

BACKENDS = ("pandas", "polars")


def _make_pipeline(
    transformers: list[str] | None = None,
) -> object:
    return TubularPipelineGenerator().generate_pipeline(transformers)


def _to_backend(df: pl.DataFrame, backend: str) -> pl.DataFrame | pd.DataFrame:
    return df.to_pandas() if backend == "pandas" else df


def _target(df: pl.DataFrame | pd.DataFrame) -> object:
    return df["AveRooms"]


def _time_once(func: callable) -> float:
    start = time.perf_counter()
    func()
    return time.perf_counter() - start


def _summarise(times: list[float]) -> tuple[float, float]:
    """Return median and min of the timings."""
    return statistics.median(times), min(times)


def bench_bulk(
    rows: list[int],
    repeats: int,
) -> tuple[dict, dict]:
    """Time fit and transform of the full pipeline."""
    fit_results = {}
    transform_results = {}

    for n_rows in rows:
        base = create.create_dataset(n_rows)
        for backend in BACKENDS:
            df = _to_backend(base, backend)
            y = _target(df)

            fit_times = []
            for _ in range(repeats):
                pipe = _make_pipeline()
                fit_times.append(_time_once(lambda p=pipe: p.fit(df, y)))
            fit_results[backend, n_rows] = _summarise(fit_times)

            # pipe is fitted from the last repeat; warm up then time
            pipe.transform(df)
            transform_times = [
                _time_once(lambda: pipe.transform(df)) for _ in range(repeats)
            ]
            transform_results[backend, n_rows] = _summarise(transform_times)

            print(f"  done: {backend} {n_rows:,} rows", flush=True)

    return fit_results, transform_results


def _expr_steps(pipe: object) -> tuple[list, list[str]]:
    """Split fitted pipeline steps by whether they expose get_transform_exprs.

    TODO: MappingTransformer has no get_transform_exprs yet, so it is a placeholder
    here (skipped in the expression path, still included in the full pipeline timings).
    Once it gains one, nothing needs to change in this function.
    """
    with_exprs = [(n, s) for n, s in pipe.steps if hasattr(s, "get_transform_exprs")]
    skipped = [n for n, s in pipe.steps if not hasattr(s, "get_transform_exprs")]
    return with_exprs, skipped


def _percentile(times: list[float], q: float) -> float:
    ordered = sorted(times)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def bench_single_row(
    fit_rows: int, iterations: int, warmup: int
) -> tuple[dict, list[str]]:
    """Time single row transforms via expressions and via .transform."""
    base = create.create_dataset(fit_rows)
    results = {}
    skipped: list[str] = []

    for backend in BACKENDS:
        df = _to_backend(base, backend)
        pipe = _make_pipeline()
        pipe.fit(df, _target(df))

        steps, skipped = _expr_steps(pipe)

        row = df.iloc[[0]].copy() if backend == "pandas" else df.head(1)
        row_nw = _convert_dataframe_to_narwhals(row)

        # built once, outside the timed region. Steps without get_transform_exprs
        # are excluded, since gather_transform_exprs raises for them
        expr_lists = gather_transform_exprs(Pipeline(steps))

        # sanity check: exprs must reproduce what .transform does on the same steps
        expected = row
        for _, step in steps:
            expected = step.transform(expected)
        actual = apply_transform_exprs(row_nw, expr_lists).to_native()
        if backend == "pandas":
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
        else:
            assert actual.equals(expected), "polars expr output differs from .transform"

        def run_exprs() -> None:
            apply_transform_exprs(row_nw, expr_lists)

        def run_step_transforms() -> None:
            x = row
            for _, step in steps:
                x = step.transform(x)

        def run_pipeline() -> None:
            pipe.transform(row)

        for label, func in (
            ("get_transform_exprs (pre-built)", run_exprs),
            (".transform, same steps", run_step_transforms),
            (".transform, full pipeline", run_pipeline),
        ):
            for _ in range(warmup):
                func()
            times = [_time_once(func) for _ in range(iterations)]
            results[backend, label] = (
                statistics.median(times),
                _percentile(times, 0.95),
            )
        print(f"  done: single row {backend}", flush=True)

    return results, skipped


def _fmt_seconds(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds * 1e6:.0f} µs"


def _bulk_table(title: str, results: dict, rows: list[int]) -> str:
    lines = [
        f"### {title}",
        "",
        "| Rows | " + " | ".join(BACKENDS) + " |",
        "|---|" + "---|" * len(BACKENDS),
    ]
    lines.extend(
        f"| {n:,} | "
        + " | ".join(_fmt_seconds(results[b, n][0]) for b in BACKENDS)
        + " |"
        for n in rows
    )
    return "\n".join(lines)


def _single_table(results: dict) -> str:
    labels = list(dict.fromkeys(label for _, label in results))
    lines = [
        "### Single row transform (median / p95)",
        "",
        "| Method | " + " | ".join(BACKENDS) + " |",
        "|---|" + "---|" * len(BACKENDS),
    ]
    for label in labels:
        cells = [
            f"{_fmt_seconds(results[b, label][0])} / {_fmt_seconds(results[b, label][1])}"
            for b in BACKENDS
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _header(args: argparse.Namespace, n_steps: int) -> str:
    versions = ", ".join(
        f"{p} {importlib.metadata.version(p)}"
        for p in ("tubular", "narwhals", "pandas", "polars")
    )
    return "\n".join(
        [
            "## Pipeline benchmark",
            "",
            f"- Date: {date.today().isoformat()}",
            f"- Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, "
            f"Python {platform.python_version()}",
            f"- Versions: {versions}",
            f"- Pipeline: {n_steps} transformers (see `pipeline_generator.py`), "
            "synthetic data with 30 columns (see `create_dataset.py`)",
            f"- Bulk timings: median of {args.repeats} runs. Single row timings: median/p95 of "
            f"{args.single_row_iterations} runs after {args.warmup} warm-up runs",
        ],
    )


def main() -> None:
    """Run benchmarks and print markdown tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[10_000, 100_000, 1_000_000]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--single-row-iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--single-row-fit-rows", type=int, default=100_000)
    parser.add_argument(
        "--output", help="optional path to write the markdown report to"
    )
    args = parser.parse_args()

    # deprecation/future warnings would otherwise flood the console
    warnings.simplefilter("ignore")

    print("Bulk fit/transform...", flush=True)
    fit_results, transform_results = bench_bulk(args.rows, args.repeats)

    print("Single row transform...", flush=True)
    single_results, skipped = bench_single_row(
        args.single_row_fit_rows,
        args.single_row_iterations,
        args.warmup,
    )

    n_steps = len(TubularPipelineGenerator().all_tubular_transformers)
    report = [
        _header(args, n_steps),
        "",
        _bulk_table("fit (full pipeline)", fit_results, args.rows),
        "",
        _bulk_table("transform (full pipeline)", transform_results, args.rows),
        "",
        _single_table(single_results),
    ]
    if skipped:
        report.extend(
            [
                "",
                f"Note: {', '.join(skipped)} has no `get_transform_exprs`, so it is excluded from the "
                "expression and 'same steps' rows. The 'full pipeline' row includes it.",
            ],
        )
    text = "\n".join(report)

    print("\n" + text)
    if args.output:
        pathlib.Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
