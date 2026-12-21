"""Module contains methods for pipeline (de)serialization and expression scoring."""

import inspect
from typing import Any

import narwhals as nw
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from tubular._utils import _convert_dataframe_to_narwhals
from tubular.base import CLASS_REGISTRY


def dump_pipeline_to_json(pipeline: Pipeline) -> dict[str, dict[str, Any]]:
    """Serialize a pipeline into json dictionary.

    Parameters
    ----------
    pipeline: Pipeline
        sequence of transformer objects

    Returns
    -------
    dict
        json dictionary representing the pipeline.

    Raises
    ------
    RuntimeError
        If any of the transformer in pipeline is not jsonable it raises RuntimeError.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from tubular.imputers import MeanImputer, MedianImputer
    >>> from sklearn.pipeline import Pipeline

    >>> df = pl.DataFrame({"a": [1, 5], "b": [10, 20]})
    >>> median_imputer = MedianImputer(columns=["b"])
    >>> mean_imputer = MeanImputer(columns=["b"])
    >>> original_pipeline = Pipeline(
    ...     [("median_imputer", median_imputer), ("mean_imputer", mean_imputer)]
    ... )
    >>> original_pipeline = original_pipeline.fit(df, df["a"])
    >>> pipeline_json = dump_pipeline_to_json(original_pipeline)
    >>> pipeline_json  # doctest: +NORMALIZE_WHITESPACE
    {'median_imputer': {'tubular_version':...,
    'classname': 'MedianImputer',
    'init': {'columns': ['b'],
    'copy': False,
    'verbose': False,
    'return_native': True,
    'weights_column': None},
    'fit': {'is_fitted_': True, 'impute_values_': {'b': 15.0}}},
    'mean_imputer': {'tubular_version':...,
    'classname': 'MeanImputer',
    'init': {'columns': ['b'],
    'copy': False,
    'verbose': False,
    'return_native': True,
    'weights_column': None},
        'fit': {'is_fitted_': True, 'impute_values_': {'b': 15.0}}}}

    ```

    """
    steps = pipeline.steps
    non_jsonable_steps = [step[0] for step in steps if step[1].jsonable is False]
    if non_jsonable_steps:
        msg = f"the following steps are not yet jsonable: {non_jsonable_steps}"
        raise RuntimeError(msg)

    return {step_name: step.to_json() for step_name, step in steps}


def load_pipeline_from_json(pipeline_json: dict[str, dict[str, Any]]) -> Pipeline:
    """Deserialize a pipeline json structure into a pipeline.

    Parameters
    ----------
    pipeline_json: dict
        json dictionary representing the pipeline.

    Returns
    -------
    Pipeline loaded  from json dict

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from tubular.imputers import MeanImputer, MedianImputer
    >>> from sklearn.pipeline import Pipeline
    >>> df = pl.DataFrame({"a": [1, 5], "b": [10, 20]})
    >>> median_imputer = MedianImputer(columns=["b"])
    >>> mean_imputer = MeanImputer(columns=["b"])
    >>> original_pipeline = Pipeline(
    ...     [("median_imputer", median_imputer), ("mean_imputer", mean_imputer)]
    ... )

    >>> original_pipeline = original_pipeline.fit(df, df["a"])
    >>> pipeline_json = dump_pipeline_to_json(original_pipeline)
    >>> pipeline = load_pipeline_from_json(pipeline_json)
    >>> pipeline
    Pipeline(steps=[('median_imputer', MedianImputer(columns=['b'])),
                    ('mean_imputer', MeanImputer(columns=['b']))])

    ```

    """
    steps = [
        (step_name, CLASS_REGISTRY[json_dict["classname"]].from_json(json_dict))
        for step_name, json_dict in pipeline_json.items()
    ]

    return Pipeline(steps)


def _flatten_steps(pipeline: Pipeline, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten (possibly nested) pipeline steps into a list of (name, step).

    Parameters
    ----------
    pipeline: Pipeline
        pipeline to flatten.

    prefix: str
        prefix for step names, used for nested pipelines.

    Returns
    -------
    list of tuple
        (name, step) for each non-pipeline step, in order.

    """
    flat = []
    for name, step in pipeline.steps:
        full_name = f"{prefix}{name}"
        if isinstance(step, Pipeline):
            flat.extend(_flatten_steps(step, prefix=f"{full_name}__"))
        else:
            flat.append((full_name, step))
    return flat


def gather_transform_exprs(pipeline: Pipeline) -> list[list[nw.Expr]]:
    """Gather the transform expressions from each step of a fitted pipeline.

    This is intended to be run once, offline (e.g. at service start-up), with the
    result passed to apply_transform_exprs for low latency scoring.

    Nested pipelines are flattened, preserving step order.

    Parameters
    ----------
    pipeline: Pipeline
        fitted pipeline of tubular transformers.

    Returns
    -------
    list of list of nw.Expr
        one list of expressions per step, in step order.

    Raises
    ------
    TypeError
        If any step does not have a get_transform_exprs method that can be called
        without arguments.

    sklearn.exceptions.NotFittedError
        If any step is not fitted.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from tubular.imputers import MeanImputer
    >>> from sklearn.pipeline import Pipeline

    >>> df = pl.DataFrame({"a": [1, 5, None]})
    >>> pipeline = Pipeline([("impute", MeanImputer(columns=["a"]))])
    >>> pipeline = pipeline.fit(df)
    >>> exprs_list = gather_transform_exprs(pipeline)
    >>> len(exprs_list)
    1

    ```

    """
    steps = _flatten_steps(pipeline)

    unsupported = []
    for name, step in steps:
        method = getattr(step, "get_transform_exprs", None)
        if method is None:
            unsupported.append(
                f"{name} ({type(step).__name__}): no get_transform_exprs"
            )
            continue
        required = [
            p
            for p in inspect.signature(method).parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind not in {p.VAR_POSITIONAL, p.VAR_KEYWORD}
        ]
        if required:
            unsupported.append(
                f"{name} ({type(step).__name__}): get_transform_exprs requires "
                f"arguments {[p.name for p in required]}"
            )

    if unsupported:
        msg = (
            "the following steps cannot be used for expression based scoring: "
            f"{unsupported}"
        )
        raise TypeError(msg)

    for _, step in steps:
        # tubular transformers set is_fitted_ to False on init, so
        # sklearn's attribute based check alone would not catch them
        if getattr(step, "is_fitted_", True) is False:
            msg = f"{type(step).__name__} is not fitted"
            raise NotFittedError(msg)
        check_is_fitted(step)

    return [step.get_transform_exprs() for _, step in steps]


def apply_transform_exprs(df: Any, exprs_list: list[list[nw.Expr]]) -> Any:  # noqa: ANN401
    """Apply gathered transform expressions to a dataframe, step by step.

    Parameters
    ----------
    df: DataFrame
        pandas, polars or narwhals dataframe to transform.

    exprs_list: list of list of nw.Expr
        expressions, as returned by gather_transform_exprs.

    Returns
    -------
    DataFrame
        transformed dataframe, of the same type as the input.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from tubular.imputers import MeanImputer
    >>> from sklearn.pipeline import Pipeline

    >>> df = pl.DataFrame({"a": [1, 5, None]})
    >>> pipeline = Pipeline([("impute", MeanImputer(columns=["a"]))])
    >>> pipeline = pipeline.fit(df)
    >>> exprs_list = gather_transform_exprs(pipeline)
    >>> apply_transform_exprs(pl.DataFrame({"a": [None]}), exprs_list)
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 3.0 │
    └─────┘

    ```

    """
    was_narwhals = isinstance(df, (nw.DataFrame, nw.LazyFrame))
    frame = _convert_dataframe_to_narwhals(df)

    for exprs in exprs_list:
        if exprs:
            frame = frame.with_columns(*exprs)

    return frame if was_narwhals else frame.to_native()
