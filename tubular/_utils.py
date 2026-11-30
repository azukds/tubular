import math
import numbers
from collections.abc import Callable
from contextlib import suppress
from functools import wraps
from importlib.metadata import version
from typing import Any, Concatenate, Literal, ParamSpec, Protocol, TypeVar

import narwhals as nw
import pandas as pd
import polars as pl
from beartype import beartype
from narwhals.typing import IntoDType
from numpy.typing import ArrayLike

from tubular.types import DataFrame, LazyFrame, NarwhalsFrame, Series


class SupportsBuiltFromJson(Protocol):
    """Protocol that implies that a class has a `built_from_json` attribute."""

    built_from_json: bool


# Create a type variable that can be used to annotate an object. This
# will tell the type checker that the object has a built_from_json
# attribute.
_T = TypeVar("_T", bound=SupportsBuiltFromJson)
# Represents the parameters of a function
_P = ParamSpec("_P")
# Represents the return type of a function
_R = TypeVar("_R")


@beartype
def _collect_frame(X: DataFrame) -> NarwhalsFrame:
    """Collect lazyframes, or return inputs if eager.

    Parameters
    ----------
    X : DataFrame
        DataFrame to be collected if lazy.

    Returns
    -------
    nw.DataFrame
        Collected frame.

    """
    if isinstance(X, nw.LazyFrame):
        X = X.collect()

    return X


@beartype
def _convert_dataframe_to_narwhals(X: DataFrame) -> NarwhalsFrame:
    """Narwhalifies dataframe, if dataframe is not already narwhals.

    Parameters
    ----------
    X : DataFrame
        DataFrame to narwhalify if pd/pl type.

    Returns
    -------
    NarwhalsFrame
        Narwhalified dataframe.

    """
    if not isinstance(X, (nw.DataFrame, nw.LazyFrame)):
        X = nw.from_native(X)

    return X


@beartype
def _collect_series(y: nw.Series | nw.LazyFrame | None = None) -> nw.Series | None:
    """Collect lazy series/frames, or return inputs if eager.

    Parameters
    ----------
    y : nw.Series or nw.LazyFrame, optional
        Series or LazyFrame to be collected if lazy.

    Returns
    -------
    nw.Series or None
        Collected series if `y` is not None.

    """
    if y is None:
        return None

    if isinstance(y, nw.LazyFrame):
        # Collect directly without converting to native first
        collected_df = y.collect()
        # Get the first column as a Series
        col_name = collected_df.collect_schema().names()[0]
        y = collected_df.get_column(col_name)

    return y


@beartype
def _convert_series_to_narwhals(
    y: Series | LazyFrame | None = None,
) -> nw.Series | nw.LazyFrame | None:
    """Narwhalifies series, if series is not already narwhals.

    Parameters
    ----------
    y : Series or LazyFrame, optional
        Series to narwhalify if pd/pl type.

    Returns
    -------
    nw.Series or nw.LazyFrame or None
        Narwhalified series if `y` is not None.

    """
    if y is not None and not isinstance(y, (nw.Series, nw.LazyFrame)):
        y = nw.from_native(y, allow_series=True)

    return y


@beartype
def _return_narwhals_or_native_dataframe(
    X: DataFrame,
    return_native: bool,
) -> DataFrame:
    """Narwhalifies series, if series is not already narwhals.

    Parameters
    ----------
    X : DataFrame
        DataFrame to process and return.
    return_native : bool
        Whether to return narwhals or native dataframe/lazyframe.

    Returns
    -------
    DataFrame
        Processed dataframe in correct type.

    """
    if return_native:
        if isinstance(X, (nw.DataFrame, nw.LazyFrame)):
            return X.to_native()

        # type hint and beartype means we don't have to check here,
        # will be pandas or polars  frame
        return X

    if isinstance(X, (pl.DataFrame, pd.DataFrame, pl.LazyFrame)):
        return nw.from_native(X)

    # type hint and beartype means we don't have to check here,
    # will be pandas or polars  frame
    return X


def _assess_pandas_object_column(pandas_df: pd.DataFrame, col: str) -> tuple[str, str]:
    """Determine less generic type for object columns.

    Parameters
    ----------
    pandas_df : pd.DataFrame
        Pandas df to assess.
    col : str
        Column to assess.

    Returns
    -------
    pandas_col_type : str
        Deduced pandas col type.
    polars_col_type : str
        Deduced polars col type.

    Raises
    ------
    TypeError
        If provided column is not object type.

    """
    if pandas_df[col].dtype.name != "object":
        msg = "_assess_pandas_object_column only works with object dtype columns"
        raise TypeError(msg)

    pandas_col_type = "object"
    polars_col_type = "Object"

    # pandas would assign dtype object to bools with nulls, but have values like True
    # it would also assign all null cols to object, but have values like None
    # creating a polars col with object type would give values like 'true', 'none'
    # overwrite these cases for better handling
    if pandas_df[col].notna().sum() == 0:
        pandas_col_type = "null"
        polars_col_type = "Unknown"

    # check if all non-null values are bool
    elif sum(isinstance(value, bool) for value in pandas_df[col] if value):
        pandas_col_type = "bool"
        polars_col_type = "Boolean"

    # we may wish to add more cases in future, but starting with these

    return pandas_col_type, polars_col_type


def new_narwhals_series_with_optimal_pandas_types(
    name: str,
    values: ArrayLike,
    backend: Literal["pandas", "polars"],
    dtype: IntoDType,
) -> nw.Series:
    """Create new narwhals series from `values` with optimal types.

    Pandas may default to non-nullable types so ensure that we cast to a
    better type.

    Parameters
    ----------
    name : str
        Name of new series.
    values : ArrayLike
        Values for new series.
    backend : {'pandas', 'polars'}
        Data processing package to use.
    dtype : IntoDType
        Wanted narwhals dtype for output.

    Returns
    -------
    nw.Series
        New narwhals series.

    """
    if backend == "pandas":
        series = pd.Series(name=name, data=values)
        series = nw.maybe_convert_dtypes(nw.from_native(series, allow_series=True))
        # for int/float values, we may still want to cast to better type
        # (e.g. int8)
        # but for bool/str values, maybe_convert_types has already
        # cast to improved typing, so avoid further casting for these
        if dtype not in {nw.String, nw.Object, nw.Boolean}:
            series = series.cast(dtype)

    else:
        series = nw.new_series(name=name, values=values, backend=backend, dtype=dtype)

    return series


def _get_version() -> str:
    """Dynamically retrieve package version.

    Returns
    -------
    str
        Package version.

    """
    with suppress(ModuleNotFoundError):
        return version("tubular")

    return "dev"


def block_from_json(
    method: Callable[Concatenate[_T, _P], _R],
) -> Callable[Concatenate[_T, _P], _R]:
    """Block `method` if the transformer was initialised from json.

    Raises a runtime error if the built_from_json attribute is True.
    Does not change the input parameters or the return type of the
    wrapped method.

    Returns
    -------
    Callable
        Wrapped method.

    """

    @wraps(method)
    def wrapper(self: _T, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        if self.built_from_json:
            msg = (
                "Transformers that are reconstructed from json only support .transform "
                "functionality, reinitialise a new transformer to use this method"
            )
            raise RuntimeError(msg)

        return method(self, *args, **kwargs)

    return wrapper


def _is_null(value: Any) -> bool:  # noqa: ANN401
    """Check if value if None/NaN.

    Returns
    -------
    bool
        True if value is None/NaN.

    """
    return value is None or (
        math.isnan(value) if isinstance(value, numbers.Real) else False
    )


def _sort_dict(dictionary: dict) -> dict:
    """Sort dictionary by keys.

    Parameters
    ----------
    dictionary : dict
        Dictionary to sort.

    Returns
    -------
    dict
        Sorted dictionary.

    """
    return {k: dictionary[k] for k in sorted(dictionary, key=lambda x: (x is None, x))}


def _sort_nested_dict(dictionary: dict) -> dict:
    """Sort nested dictionary by keys.

    Parameters
    ----------
    dictionary : dict
        Dictionary to sort.

    Returns
    -------
    dict
        Sorted dictionary.

    """
    return {
        key: _sort_nested_dict(dictionary[key])
        if isinstance(dictionary[key], dict)
        else dictionary[key]
        for key in _sort_dict(dictionary)
    }


def _filter_column_dict(
    dictionary: dict[str, Any], columns: list[str]
) -> dict[str, Any]:
    """Filter column keyed dictionary with list of provided columns.

    Parameters
    ----------
    dictionary : dict of {str: Any}
        Dictionary to filter.
    columns : list of str
        List of columns to filter for.

    Returns
    -------
    dict of {str: Any}
        Filtered dictionary.

    """
    return {key: dictionary[key] for key in dictionary if key in columns}


def _null_safe_string_cast(input_expr: nw.Expr, handle_nans: bool = False) -> nw.Expr:
    """Cast column to string without corrupting null values.

    Parameters
    ----------
    input_expr : nw.Expr
        Expression to cast.
    handle_nans : bool, default=False
        Indicates whether expression needs to handle nan values (i.e.
        for float columns).

    Returns
    -------
    nw.Expr
        Expression for safely casting to string.

    """
    filter_expr = ~input_expr.is_null()
    if handle_nans:
        filter_expr &= ~input_expr.is_nan()
    return nw.when(filter_expr).then(input_expr.cast(nw.String)).otherwise(None)
