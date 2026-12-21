Live scoring
============

This page expands on the live scoring notes in the README. It covers how to
apply a fitted pipeline to single rows with low latency, and how to configure
polars for that use case.

Scoring with expressions
------------------------

For low latency scoring, gather the narwhals expressions from each fitted
transformer once, at start-up, then apply them directly to incoming rows.

.. code-block:: python

    import polars as pl
    from sklearn.pipeline import Pipeline

    from tubular.imputers import MeanImputer
    from tubular.numeric import RatioTransformer
    from tubular.pipeline import apply_transform_exprs, gather_transform_exprs

    pipeline = Pipeline(
        [
            ("mean imputation", MeanImputer(columns=["a", "b"])),
            ("divide_b_by_c", RatioTransformer(columns=["b", "c"])),
        ],
    )
    pipeline.fit(pl.DataFrame({"a": [1, 15, 18, 25], "b": [6, 2, 7, 1], "c": [1, 2, 3, 4]}))

    # gathered once, e.g. in container init
    exprs_list = gather_transform_exprs(pipeline)

    # applied to each incoming row
    apply_transform_exprs(pl.DataFrame({"a": [1], "b": [None], "c": [1]}), exprs_list)

Limiting polars threads
-----------------------

Polars spreads work across a thread pool sized to the available cores. For
single rows and small batches the overhead of dispatching to that pool can cost
more than the transformation itself.

Setting ``POLARS_MAX_THREADS=1`` avoids this overhead. Polars reads the value
once, when it is imported, so it must be set before polars is imported.

Reproducing the benchmarks
--------------------------

Run these from the ``profiling`` directory of the repository:

.. code-block:: shell

    uv run python benchmark_threads.py   # POLARS_MAX_THREADS against row count
    uv run python benchmark_pipeline.py  # fit, bulk transform and single row
