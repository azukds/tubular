"""Module contains methods for serializing and deserializing pipelines."""

from copy import deepcopy
from typing import Any

from sklearn.pipeline import Pipeline

from tubular.base import CLASS_REGISTRY, BaseTransformer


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
    'return_native': True,
    'weights_column': None},
    'fit': {'is_fitted_': True, 'impute_values_': {'b': 15.0}}},
    'mean_imputer': {'tubular_version':...,
    'classname': 'MeanImputer',
    'init': {'columns': ['b'],
    'copy': False,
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


def _is_noop_step(step: Any) -> bool:  # noqa: ANN401
    """Check if pipeline step is one of sklearn's built in no-op steps.

    sklearn allows steps to be set to None or "passthrough", in which case
    the step does nothing.

    Parameters
    ----------
    step: Any
        pipeline step to check

    Returns
    -------
    bool
        True if step is None or "passthrough"

    """
    return step is None or (isinstance(step, str) and step == "passthrough")


def filter_pipeline_for_features(pipeline: Pipeline, features: list[str]) -> Pipeline:
    """Filter down pipeline to just produce specified features.

    Useful to slim down feature selection pipeline to production
    pipeline, without having to rewrite.

    Steps set to None or "passthrough" (as sklearn allows) do nothing, so are
    always dropped.

    Requested features which no step produces are assumed to be raw input
    columns that need no engineering, so are passed through untouched (note
    this means a mistyped feature name will not raise an error). If every
    requested feature is like this, the returned pipeline is a no-op.

    Parameters
    ----------
    pipeline: Pipeline
        pipeline to filter. This should already be fitted, filtering an
        unfitted pipeline is not currently supported.

    features: list[str]
        features to filter for

    Returns
    -------
    Filtered pipeline

    Raises
    ------
    ValueError
        if two steps share the same transformer instance

    Examples
    --------
    ```pycon
    >>> from sklearn.pipeline import Pipeline
    >>> from tubular.numeric import DifferenceTransformer, RatioTransformer
    >>> from tubular.imputers import MeanImputer
    >>> import polars as pl
    >>> difference_transformer = DifferenceTransformer(columns=["a", "b"])
    >>> ratio_transformer = RatioTransformer(columns=["a", "b"])
    >>> imputer = MeanImputer(columns=["a_minus_b", "a_divided_by_b"])
    >>> pipeline = Pipeline(
    ...     [
    ...         ("difference", difference_transformer),
    ...         ("ratio", ratio_transformer),
    ...         ("imputer", imputer),
    ...     ]
    ... )
    >>> df = pl.DataFrame({"a": [1, 2, None], "b": [4, 5, 6]})
    >>> pipeline.fit(df)
    Pipeline(steps=[('difference', DifferenceTransformer(columns=['a', 'b'])),
                    ('ratio', RatioTransformer(columns=['a', 'b'])),
                    ('imputer',
                     MeanImputer(columns=['a_minus_b', 'a_divided_by_b']))])
    >>> filter_pipeline_for_features(pipeline, ["a", "a_minus_b"])
    Pipeline(steps=[('difference', DifferenceTransformer(columns=['a', 'b'])),
                    ('imputer', MeanImputer(columns=['a_minus_b']))])

    ```

    """
    seen_steps: dict[int, str] = {}
    for name, step in pipeline.steps:
        # skip noop steps
        if _is_noop_step(step):
            continue
        if id(step) in seen_steps:
            msg = (
                f"steps '{seen_steps[id(step)]}' and '{name}' share the same "
                "transformer instance. Filtering narrows each step in place, so "
                "pruning one would silently change the other. Use a separate "
                "instance for each step."
            )
            raise ValueError(msg)
        seen_steps[id(step)] = name

    pipeline = deepcopy(pipeline)
    needed_steps = []
    needed_columns = set(features)

    # walk backwards, so each step only has to produce what later steps need
    for name, step in reversed(pipeline.steps):
        if _is_noop_step(step):
            # does nothing, so can be dropped
            continue

        step_lineage = step.get_features_out_lineage()

        # outputs of this step which are needed downstream
        needed_outputs = sorted(set(step_lineage).intersection(needed_columns))

        if not needed_outputs:
            # step contributes nothing needed, so drop it
            continue

        # columns this step reads to create the needed outputs
        step_inputs = {
            input_column
            for output_column in needed_outputs
            for input_column in step_lineage[output_column]
        }

        # this step provides its outputs, so any earlier step producing them is
        # redundant (unless this step reads them, e.g. imputing in place). earlier
        # steps do need to provide whatever this step reads.
        needed_columns = (needed_columns - set(needed_outputs)) | step_inputs

        # filter step to just produce needed outputs
        step.select(needed_outputs)

        needed_steps.append((name, step))

    needed_steps.reverse()

    if not needed_steps:
        # all requested features are untouched by the pipeline, so need no
        # engineering. sklearn Pipeline cannot be empty, so use a no-op step.
        # (a tubular transformer rather than sklearn's "passthrough" string, so
        # the result can still be dumped to json)
        needed_steps = [("passthrough", BaseTransformer(columns=[]))]

    return Pipeline(needed_steps)
