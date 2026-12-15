import narwhals as nw
import numpy as np
from beartype import beartype

from tubular._utils import _collect_frame, _convert_dataframe_to_narwhals
from tubular.types import DataFrame, Number


@beartype
def _get_median_calculation_expression(
    values_column: str,
    weights_column: str | None = None,
) -> nw.Expr:
    """Produce expressions for calculating medians in provided dataframe.

    Note, this function supports either operating on raw columns or chained expressions,
    this is to enable chaining together longer expressions across transformers. For
    example, we may wish to find the median of a column that has already been mapped,
    in which case (in pseudocode) we would do something like:

    mapped_expr=nw.col('c').map_batches(...)
    median_expr=_get_median_calculation_expressions(
                columns='c',
                initial_columns_exprs=mapped_expr
                )

    Parameters
    ----------
    values_column:
        name of values column

    weights_column:
        name of weights column

    Returns
    -------
    median_value_exprs: dict[str, nw.Expr]
        dict of format col: expression for calculating median

    """
    if weights_column is not None:
        weighted_quantile_expr = _weighted_quantile_expr(
            weights_column=weights_column,
            values_column=values_column,
        )

        QUANTILE_50 = 0.5
        median_expr = (
            nw.col(values_column).filter(weighted_quantile_expr >= QUANTILE_50).min()
        )

    else:
        median_expr = nw.col(values_column).drop_nulls().median()

    return median_expr


@beartype
def _get_mean_calculation_expressions(
    columns: list[str],
    weights_column: str,
    initial_columns_exprs: dict[str, nw.Expr] | None = None,
    initial_weights_expr: nw.Expr | None = None,
) -> dict[str, nw.Expr]:
    """Produce expressions for calculating means in provided dataframe.

    Note, this function supports either operating on raw columns or chained expressions,
    this is to enable chaining together longer expressions across transformers. For
    example, we may wish to find the mean of a column that has already been mapped,
    in which case (in pseudocode) we would do something like:

    mapped_expr=nw.col('c').map_batches(...)
    mean_expr=_get_mean_calculation_expressions(
                columns=['c'],
                initial_columns_exprs={'c': mapped_expr}
                )

    Parameters
    ----------
    columns: list[str]
        list of columns to find means for

    weights_column: str
        name of weights column

    initial_columns_exprs: Optional[dict[str, nw.Expr]]
        dict containing initial column expressions to build on. Defaults to None,
        and in this case nw.col(c) is taken as the initial expr for each column c.

        This argument allows the chaining of longer expressions into calculating
        the mean, so we are not restricted to working with nw.col(c) and
        could pass e.g. (nw.col(c) * 2) if this was of interest.

    initial_weights_expr: Optional[nw.Expr]
        initial expression for weights column. Defaults to None,
        and in this case nw.col(weights_column) is taken as the initial expr

        This argument allows the chaining of longer expressions into calculating
        the mean, so we are not restricted to working with nw.col(weights_column)
        and could pass e.g. (nw.col(weights_column) * 2) if this was of interest.

    Returns
    -------
    mean_value_exprs: dict[str, nw.Expr]
        dict of format col: expression for calculating means

    """
    # if a more complex starting expression for c or weights has been passed,
    # (e.g. we may be working with a version of c that has been mapped)
    # use this, otherwise proceed with the
    # base case nw.col(c) and nw.col(weights_column)
    if initial_columns_exprs is None:
        initial_columns_exprs = {c: nw.col(c) for c in columns}

    if initial_weights_expr is None:
        initial_weights_expr = nw.col(weights_column)

    # for each col c, calculate total weight where c is non-null
    total_weight_expressions = {
        c: (initial_weights_expr.filter(~initial_columns_exprs[c].is_null()).sum())
        for c in columns
    }

    # for each col c, calculate total weighted c where
    # c is not null
    total_weighted_col_expressions = {
        c: ((initial_columns_exprs[c] * initial_weights_expr).drop_nulls().sum())
        for c in columns
    }

    #  for each col c, take the ratio of these and return as weighted mean
    return {
        c: (total_weighted_col_expressions[c] / total_weight_expressions[c])
        for c in columns
    }


@beartype
def _weighted_quantile_expr(
    weights_column: str,
    values_column: str,
) -> nw.Expr:
    """Produce an expression that computes the cumulative fraction of weights.

    The returned expression calculates the running cumulative sum of the weights column,
    divided by the total sum of weights in the same column:
    ``cum_sum(initial_weights_expr) / sum(initial_weights_expr)``.

    This expression assumes that the data has already been sorted by the
    weight column (and any other columns of interest) before evaluation.

    Parameters
    ----------
    weights_column:
        name of weights column

    values_column:
        name of values column

    Returns
    -------
    nw.Expr
        An expression computing the cumulative fraction of weights:
        ``(cum_sum(weights_column)) / (sum(weights_column))``.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> import narwhals as nw
    >>> expr = _weighted_quantile_expr(weights_column="w", values_column="v")
    >>> df = pl.DataFrame({"w": [1, 2, 3], "v": [2, 3, 4]})
    >>> df = nw.from_native(df)
    >>> df.select(expr)
    ┌──────────────────┐
    |Narwhals DataFrame|
    |------------------|
    |  shape: (3, 1)   |
    |  ┌──────────┐    |
    |  │ w        │    |
    |  │ ---      │    |
    |  │ f64      │    |
    |  ╞══════════╡    |
    |  │ 0.166667 │    |
    |  │ 0.5      │    |
    |  │ 1.0      │    |
    |  └──────────┘    |
    └──────────────────┘

    ```

    """
    return (nw.col(weights_column).cum_sum().over(order_by=values_column)) / nw.col(
        weights_column
    ).sum()


@beartype
def _get_weighted_quantiles(
    X: DataFrame,
    quantiles: list[Number],
    values_column: str,
    weights_column: str,
) -> list[Number | None]:
    """Calculate weighted quantiles.

    This function is adapted from the "Completely vectorized numpy
    solution" answer from user Alleo (https://stackoverflow.com/users/498892/alleo)
    to the following stackoverflow question;
    https://stackoverflow.com/questions/21844024/weighted-percentile-using-numpy.
    This method is also licenced under the CC-BY-SA terms, as the
    original code sample posted to stackoverflow (pre February 1,
    2016) was.

    Method is similar to numpy.percentile, but supports weights.
    Supplied quantiles should be in the range [0, 1]. Method
    calculates cumulative % of weight for each observation, then
    interpolates between these observations to calculate the desired
    quantiles. Null values in the observations (values) and 0 weight
    observations are filtered out before calculating.

    Parameters
    ----------
    X : DataFrame
        Dataframe with relevant columns to calculate quantiles from.
    quantiles : list of Number
        Weighted quantiles to calculate. Must all be between 0 and
        1.
    values_column : str
        Name of relevant values column in `X`.
    weights_column : str
        Name of relevant weight column in `X`.

    Returns
    -------
    interp_quantiles : list of Number
        List containing computed quantiles.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> df = pl.DataFrame({"a": [1, 2, 3], "weight": [1, 1, 1]})
    >>> quantiles_to_compute = [
    ...     0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0
    ... ]
    >>> computed_quantiles = _get_weighted_quantiles(
    ...     X=df,
    ...     values_column="a",
    ...     weights_column="weight",
    ...     quantiles=quantiles_to_compute
    ... )
    >>> [round(q, 1) for q in computed_quantiles]
    [1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]

    >>> df = pl.DataFrame({"a": [1, 2, 3], "weight": [0, 1, 0]})
    >>> computed_quantiles = _get_weighted_quantiles(
    ...     X=df,
    ...     values_column="a",
    ...     weights_column="weight",
    ...     quantiles=quantiles_to_compute
    ... )
    >>> [round(q, 1) for q in computed_quantiles]
    [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]

    >>> df = pl.DataFrame({"a": [1, 2, 3], "weight": [1, 1, 0]})
    >>> computed_quantiles = _get_weighted_quantiles(
    ...     X=df,
    ...     values_column="a",
    ...     weights_column="weight",
    ...     quantiles=quantiles_to_compute
    ... )
    >>> [round(q, 1) for q in computed_quantiles]
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

    >>> df = pl.DataFrame(
    ...     {"a": [1, 2, 3, 4, 5], "weight": [1, 1, 1, 1, 1]}
    ... )
    >>> computed_quantiles = _get_weighted_quantiles(
    ...     X=df,
    ...     values_column="a",
    ...     weights_column="weight",
    ...     quantiles=quantiles_to_compute
    ... )
    >>> [round(q, 1) for q in computed_quantiles]
    [1.0, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

    >>> df = pl.DataFrame(
    ...     {"a": [1, 2, 3, 4, 5], "weight": [1, 0, 1, 0, 1]}
    ... )
    >>> computed_quantiles = _get_weighted_quantiles(
    ...     X=df,
    ...     values_column="a",
    ...     weights_column="weight",
    ...     quantiles=[0, 0.5, 1.0]
    ... )
    >>> [round(q, 1) for q in computed_quantiles]
    [1.0, 2.0, 5.0]

    ```

    """
    X = _convert_dataframe_to_narwhals(X)

    quantiles = np.array(quantiles)

    not_null_expr = ~(nw.col(values_column).is_null())
    nonzero_weight_expr = ~(nw.col(weights_column) == 0)
    combined_filter = not_null_expr & nonzero_weight_expr

    X_temp = X.sort(by=values_column, descending=False).filter(combined_filter)

    values_expr = nw.col(values_column)

    weighted_quantiles_expr = _weighted_quantile_expr(
        weights_column=weights_column, values_column=values_column
    )
    results_dict = _collect_frame(
        X_temp.select(weighted_quantiles_expr, values_expr)
    ).to_dict()

    # NOTE - once narwhals implements interpolate, replace this with nw
    # syntax
    weighted_quantiles = results_dict[weights_column].to_numpy()
    values = results_dict[values_column].to_numpy()

    interp_quantiles = (
        np.interp(quantiles, weighted_quantiles, values)
        # if no rows have passed filters, return None
        if len(values) > 0
        else [None] * len(quantiles)
    )

    return [float(value) if value is not None else value for value in interp_quantiles]
