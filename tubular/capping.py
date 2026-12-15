"""Contains transformers that apply capping to numeric columns."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
from beartype import beartype
from typing_extensions import deprecated

from tubular._stats import _get_weighted_quantiles
from tubular._utils import (
    _convert_dataframe_to_narwhals,
    _is_null,
    _return_narwhals_or_native_dataframe,
    _sort_dict,
)
from tubular.base import block_from_json, register
from tubular.functions.capping import (
    CappingValues,
    cap_columns,
    set_out_of_range_to_none,
)
from tubular.mixins import WeightColumnMixin
from tubular.numeric import BaseNumericTransformer
from tubular.types import DataFrame, FloatTypeAnnotated, LazyFrame, Number, Series

if TYPE_CHECKING:
    import narwhals as nw


@register
class BaseCappingTransformer(BaseNumericTransformer):
    """Base class for capping transformers.

    Contains functionality shared across all capping transformer
    classes, regardless of whether capping ranges are supplied directly
    or learnt from quantiles, and regardless of whether out of range
    values are capped or nulled.

    Child classes are expected to provide a `_get_capping_ranges` method
    (where the ranges come from) and a `get_transform_exprs` method
    (what is done with the ranges). These are typically supplied by
    combining one of the range source bases with one of the transform
    mixins in this module.

    Attributes
    ----------
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = True

    jsonable = True

    # attributes which must be present before transform can run, for
    # transformers that need to learn their capping ranges
    _fitted_attributes: tuple[str, ...] = ()

    @beartype
    def check_capping_values_dict(
        self,
        capping_values_dict: dict[str, CappingValues],
        dict_name: Literal["capping_values", "quantiles"],
    ) -> None:
        """Check passed dictionary.

        Parameters
        ----------
        capping_values_dict : dict of {str: float}
            Dict of form {column_name: [lower_cap, upper_cap]}.
        dict_name : {"capping_values", "quantiles"}
            'capping_values' or 'quantiles'.

        Raises
        ------
        ValueError
            If capping values are invalid, e.g. lower_cap>upper_cap, or if
            quantiles are outside the range [0, 1].

        Examples
        --------
        ```pycon
        >>> transformer = ValueCappingTransformer(
        ...     capping_values={"a": [10, 20], "b": [1, 3]},
        ... )

        >>> transformer.check_capping_values_dict(
        ...     transformer.capping_values, "capping_values"
        ... )

        ```

        """
        for k, cap_values in capping_values_dict.items():
            for cap_value in cap_values:
                if (cap_value is not None) and (
                    np.isnan(cap_value) or np.isinf(cap_value)
                ):
                    msg = (
                        f"{self.classname()}: item in {dict_name} lists contains numpy "
                        "NaN or Inf values"
                    )
                    raise ValueError(msg)

            if all(cap_value is not None for cap_value in cap_values) and (
                cap_values[0] >= cap_values[1]
            ):
                msg = (
                    f"{self.classname()}: lower value is greater than or equal to "
                    f"upper value for key {k}"
                )
                raise ValueError(msg)

            if all(cap_value is None for cap_value in cap_values):
                msg = f"{self.classname()}: both values are None for key {k}"
                raise ValueError(msg)

        if dict_name == "quantiles":
            for k, quantile_values in capping_values_dict.items():
                for quantile_value in quantile_values:
                    if (quantile_value is not None) and (
                        quantile_value < 0 or quantile_value > 1
                    ):
                        msg = (
                            f"{self.classname()}: quantile values must be in the range "
                            f"[0, 1] but got {quantile_value} for key {k}"
                        )
                        raise ValueError(msg)

    def _get_capping_ranges(self) -> dict[str, CappingValues]:
        """Get the capping ranges to apply in transform.

        Raises
        ------
        NotImplementedError
            If not overloaded by child class.

        """
        msg = f"{self.classname()}: _get_capping_ranges is not implemented"
        raise NotImplementedError(msg)

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Raises
        ------
        NotImplementedError
            If not overloaded by child class.

        """
        msg = f"{self.classname()}: get_transform_exprs is not implemented"
        raise NotImplementedError(msg)

    def _check_ready_for_transform(self) -> None:
        """Check that any learnt capping ranges are present."""
        if self._fitted_attributes:
            self.check_is_fitted(list(self._fitted_attributes))

    def to_json(self) -> dict:
        """Return a JSON-serializable representation of the transformer.

        Returns
        -------
        dict
            Dictionary containing all necessary attributes to recreate
            the transformer with `from_json`. Keys include 'init'
            (initialization parameters) and 'fit' (fitted values).

        """
        data = super().to_json()

        # columns are derived from the capping dicts at init
        data["init"].pop("columns", None)

        return data

    @beartype
    def transform(
        self,
        X: DataFrame,
        return_native_override: bool | None = None,
    ) -> DataFrame:
        """Apply capping to columns in X.

        Parameters
        ----------
        X : DataFrame
            Data to apply capping to.
        return_native_override : bool, optional
            Option to override return_native attr in transformer, useful
            when calling parent methods.

        Returns
        -------
        X : DataFrame
            Transformed input `X` with capping applied to the specified
            columns.

        """
        self._check_ready_for_transform()

        X = _convert_dataframe_to_narwhals(X)

        return_native = self._process_return_native(return_native_override)

        X = super().transform(X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*transform_exprs) if transform_exprs else X

        return _return_narwhals_or_native_dataframe(X, return_native)


class BaseValueCappingTransformer(BaseCappingTransformer):
    """Base class for capping transformers with user supplied capping values.

    Nothing is learnt from data, so no fit is required before transform.

    Attributes
    ----------
    capping_values : dict of {str: CappingValues}
        Capping values to apply to each column, capping_values argument.

    """

    FITS = False

    @beartype
    def __init__(
        self,
        capping_values: dict[str, CappingValues],
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        capping_values : dict of {str: CappingValues}
            Capping values to apply to each column, in format
            {col: [lower_cap, upper_cap]}. Use None for either value to
            skip that capping.
        **kwargs : bool
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        self.check_capping_values_dict(capping_values, "capping_values")

        super().__init__(columns=list(capping_values.keys()), **kwargs)

        self.capping_values = capping_values

        # nothing to learn, so transformer is always ready
        self.is_fitted_ = True

    def _get_capping_ranges(self) -> dict[str, CappingValues]:
        """Get the capping ranges to apply in transform.

        Returns
        -------
        dict of {str: CappingValues}
            The user supplied capping values.

        """
        return self.capping_values

    def to_json(self) -> dict:
        """Return a JSON-serializable representation of the transformer.

        Returns
        -------
        dict
            Dictionary containing all necessary attributes to recreate
            the transformer with `from_json`. Keys include 'init'
            (initialization parameters) and 'fit' (fitted values).

        """
        data = super().to_json()

        data["init"]["capping_values"] = self.capping_values

        return data


class BaseQuantileCappingTransformer(BaseCappingTransformer, WeightColumnMixin):
    """Base class for capping transformers which learn capping values from quantiles.

    Capping values are learnt in fit, so fit must be run before
    transform.

    Attributes
    ----------
    quantiles : dict of {str, CappingValues}
        Quantiles to set capping values at from input data.
    quantile_capping_values : dict of {str: CappingValues}
        Capping values learned from quantiles to apply to each column.
        Populated when fit is run.
    weights_column : str or None
        weights_column argument.

    """

    FITS = True

    _fitted_attributes = ("quantile_capping_values",)

    @beartype
    def __init__(
        self,
        quantiles: dict[str, CappingValues],
        weights_column: str | None = None,
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        quantiles : dict of {str: CappingValues}
            Quantiles in the range [0, 1] to learn capping values from, in
            format {col: [lower_quantile, upper_quantile]}. Use None for
            either value to skip that capping.
        weights_column : str, optional
            Optional weights column argument that allows weighted
            quantiles to be calculated.
        **kwargs : bool
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        self.check_capping_values_dict(quantiles, "quantiles")

        super().__init__(columns=list(quantiles.keys()), **kwargs)

        self.quantiles = quantiles
        self.weights_column = weights_column

    @block_from_json
    @beartype
    def fit(
        self, X: DataFrame, y: Series | LazyFrame | None = None
    ) -> BaseQuantileCappingTransformer:
        """Learn capping values from input data X.

        Calculates the quantiles to cap at given the quantiles
        dictionary supplied when initialising the transformer. Saves
        learnt values in the quantile_capping_values attribute.

        Parameters
        ----------
        X : DataFrame
            A dataframe with required columns to be capped.
        y : Series or LazyFrame, optional
            Required for pipeline.

        Returns
        -------
        BaseQuantileCappingTransformer
            Fitted instance of class.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = BaseQuantileCappingTransformer(
        ...     quantiles={"a": [0.01, 0.99], "b": [0.05, 0.95]},
        ... )

        >>> test_df = pl.DataFrame({"a": [1, 15, 18, 25], "b": [6, 2, 7, 1]})

        >>> transformer.fit(test_df)
        BaseQuantileCappingTransformer(quantiles={'a': [0.01, 0.99], 'b': [0.05, 0.95]})

        ```

        """
        super().fit(X, y)

        self._fit_quantile_capping_values(X)

        self.is_fitted_ = True

        return self

    def _check_for_failed_fit(self) -> None:
        """Check if fit failed to find needed attrs.

        This is detected by checking self.quantile_capping_values are
        None where values were expected.

        Raises
        ------
        ValueError
            If quantile_capping_values have fit as None where values
            were expected.

        """
        failed_columns = []
        for col in self.quantiles:
            for i, init_value in enumerate(self.quantiles[col]):
                fit_value = self.quantile_capping_values[col][i]
                if not _is_null(init_value) and _is_null(fit_value):
                    failed_columns.append(col)
                    break

        if failed_columns:
            msg = (
                f"fit has failed for columns {failed_columns}, it is possible that all "
                "rows are invalid - check for null/negative weights, all null columns, "
                "or other invalid conditions listed in the docstring"
            )
            raise ValueError(msg)

    def _fit_quantile_capping_values(self, X: DataFrame) -> None:
        """Learn capping values from the quantiles, and save them.

        Saves the learnt values in the quantile_capping_values attribute.

        Parameters
        ----------
        X : DataFrame
            A dataframe with required columns to be capped.

        """
        X = _convert_dataframe_to_narwhals(X)

        weights_column = self.weights_column
        if self.weights_column is None:
            X, weights_column = WeightColumnMixin._create_unit_weights_column(
                X,
                return_native=False,
                verbose=self.verbose,
            )
        WeightColumnMixin.check_weights_column(self, X, weights_column)

        valid_weights_filter_expr = WeightColumnMixin.get_valid_weights_filter_expr(
            weights_column, self.verbose
        )

        X = X.filter(valid_weights_filter_expr)

        self.quantile_capping_values = {}

        for col in self.columns:
            lower_quantile = self.quantiles[col][0]
            upper_quantile = self.quantiles[col][1]

            quantiles = [
                quantile for quantile in self.quantiles[col] if quantile is not None
            ]

            results = self.weighted_quantile(
                X,
                quantiles,
                values_column=col,
                weights_column=weights_column,
            )

            if lower_quantile is None:
                results = [None, results[0]]

            elif upper_quantile is None:
                results = [results[0], None]

            self.quantile_capping_values[col] = results

        self._check_for_failed_fit()

    @block_from_json
    @beartype
    def weighted_quantile(  # noqa: PLR6301, self is implicitly used by block_from_json
        self,
        X: DataFrame,
        quantiles: list[Number],
        values_column: str,
        weights_column: str,
    ) -> list[Number | None]:
        """Calculate weighted quantiles.

        Method is similar to numpy.percentile, but supports weights.
        Supplied quantiles should be in the range [0, 1]. Null values in
        the observations (values) and 0 weight observations are filtered
        out before calculating. See `_get_weighted_quantiles` for details
        of the calculation.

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
        >>> x = QuantileCappingTransformer(quantiles={"a": [0.1, 0.9]})
        >>> df = pl.DataFrame({"a": [1, 2, 3], "weight": [1, 1, 1]})
        >>> x.weighted_quantile(
        ...     X=df,
        ...     quantiles=[0, 0.5, 1.0],
        ...     values_column="a",
        ...     weights_column="weight",
        ... )
        [1.0, 1.5, 3.0]

        ```

        """
        return _get_weighted_quantiles(X, quantiles, values_column, weights_column)

    def _get_capping_ranges(self) -> dict[str, CappingValues]:
        """Get the capping ranges to apply in transform.

        Returns
        -------
        dict of {str: CappingValues}
            The capping values learnt in fit.

        """
        return self.quantile_capping_values

    def to_json(self) -> dict:
        """Return a JSON-serializable representation of the transformer.

        Returns
        -------
        dict
            Dictionary containing all necessary attributes to recreate
            the transformer with `from_json`. Keys include 'init'
            (initialization parameters) and 'fit' (fitted values).

        """
        self.check_is_fitted(["quantile_capping_values"])

        data = super().to_json()

        data["init"].update(
            {"quantiles": self.quantiles, "weights_column": self.weights_column},
        )
        data["fit"]["quantile_capping_values"] = _sort_dict(
            self.quantile_capping_values
        )

        return data


class _ClipExprsMixin:
    """Mixin to cap values outside the capping ranges at the range limits."""

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return cap_columns(
            columns=self.columns, column_capping_ranges=self._get_capping_ranges()
        )


class _OutOfRangeNullExprsMixin:
    """Mixin to set values outside the capping ranges to null."""

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return set_out_of_range_to_none(
            columns=self.columns,
            column_capping_ranges=self._get_capping_ranges(),
            dtype=self.dtype,
        )

    def to_json(self) -> dict:
        """Return a JSON-serializable representation of the transformer.

        Returns
        -------
        dict
            Dictionary containing all necessary attributes to recreate
            the transformer with `from_json`. Keys include 'init'
            (initialization parameters) and 'fit' (fitted values).

        """
        data = super().to_json()

        data["init"]["dtype"] = self.dtype

        return data


@register
class ValueCappingTransformer(_ClipExprsMixin, BaseValueCappingTransformer):
    """Transformer to cap numeric values at user supplied minimum and/or maximum values.

    For max capping any values above the cap value will be set to the
    cap. Similarly for min capping any values below the cap will be set
    to the cap. Only works for numeric columns.

    To learn capping values from the data, see
    `QuantileCappingTransformer`.

    Parameters
    ----------
    capping_values : dict of {str: CappingValues}
        Dictionary of capping values to apply to each column.
        The keys in the dict should be the column names and each
        item in the dict should be a list of length 2.
        Items in the lists should be ints or floats or None.
        The first item in the list is the minimum capping value and
        the second item in the list is the maximum capping value.
        If None is supplied for either value then that capping will
        not take place for that particular column. Both items in the
        lists cannot be None.
    **kwargs : bool
        Arbitrary bool keyword arguments passed onto
        BaseTransformer.init method.

    Attributes
    ----------
    capping_values : dict of {str: CappingValues}
        Capping values to apply to each column, capping_values argument.
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from pprint import pprint

    >>> transformer = ValueCappingTransformer(
    ...     capping_values={"a": [10, 20], "b": [1, 3]},
    ... )

    >>> test_df = pl.DataFrame(
    ...     {"a": [1, 15, 18, 25], "b": [6, 2, 7, 1], "c": [1, 2, 3, 4]}
    ... )

    >>> transformer.transform(test_df)
    shape: (4, 3)
    ┌─────┬─────┬─────┐
    │ a   ┆ b   ┆ c   │
    │ --- ┆ --- ┆ --- │
    │ i64 ┆ i64 ┆ i64 │
    ╞═════╪═════╪═════╡
    │ 10  ┆ 3   ┆ 1   │
    │ 15  ┆ 2   ┆ 2   │
    │ 18  ┆ 3   ┆ 3   │
    │ 20  ┆ 1   ┆ 4   │
    └─────┴─────┴─────┘

    >>> # transformer can also be dumped to json and reinitialised

    >>> json_dump = transformer.to_json()
    >>> pprint(json_dump)
    {'classname': 'ValueCappingTransformer',
     'fit': {'is_fitted_': True},
     'init': {'capping_values': {'a': [10, 20], 'b': [1, 3]},
              'copy': False,
              'return_native': True,
              'verbose': False},
     'tubular_version': ...}

    >>> ValueCappingTransformer.from_json(json_dump)
    ValueCappingTransformer(capping_values={'a': [10, 20], 'b': [1, 3]})

    ```

    """


@register
class QuantileCappingTransformer(_ClipExprsMixin, BaseQuantileCappingTransformer):
    """Transformer to cap numeric values at quantiles learnt from the data.

    Quantiles are supplied for the lower and/or upper cap of each
    column, and the corresponding capping values are learnt in fit
    (optionally weighted by a weights column). For max capping any
    values above the upper cap value will be set to the cap. Similarly
    for min capping any values below the lower cap will be set to the
    cap. Only works for numeric columns.

    To supply capping values directly, see `ValueCappingTransformer`.

    Parameters
    ----------
    quantiles : dict of {str: CappingValues}
        Dictionary of quantiles in the range [0, 1] to set capping
        values at for each column.
        The keys in the dict should be the column names and each
        item in the dict should be a list of length 2.
        Items in the lists should be ints or floats or None.
        The first item in the list is the lower quantile and the
        second item is the upper quantile to set the capping value
        from.
        The fit method calculates the values quantile from the input
        data X.
        If None is supplied for either value then that capping will
        not take place for that particular column. Both items in the
        lists cannot be None.
    weights_column : str, optional
        Optional weights column argument that allows weighted
        quantiles to be calculated.
    **kwargs : bool
        Arbitrary bool keyword arguments passed onto
        BaseTransformer.init method.

    Attributes
    ----------
    quantiles : dict of {str, CappingValues}
        Quantiles to set capping values at from input data.
    quantile_capping_values : dict of {str: CappingValues}
        Capping values learned from quantiles to apply to each column.
        Populated when fit is run.
    weights_column : str or None
        weights_column argument.
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from pprint import pprint

    >>> transformer = QuantileCappingTransformer(
    ...     quantiles={"a": [0.4, 0.8], "b": [None, 0.8]},
    ... )

    >>> test_df = pl.DataFrame(
    ...     {"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50], "c": [1, 2, 3, 4, 5]}
    ... )

    >>> transformer.fit(test_df)
    QuantileCappingTransformer(quantiles={'a': [0.4, 0.8], 'b': [None, 0.8]})

    >>> transformer.transform(test_df)
    shape: (5, 3)
    ┌─────┬─────┬─────┐
    │ a   ┆ b   ┆ c   │
    │ --- ┆ --- ┆ --- │
    │ i64 ┆ i64 ┆ i64 │
    ╞═════╪═════╪═════╡
    │ 2   ┆ 10  ┆ 1   │
    │ 2   ┆ 20  ┆ 2   │
    │ 3   ┆ 30  ┆ 3   │
    │ 4   ┆ 40  ┆ 4   │
    │ 4   ┆ 40  ┆ 5   │
    └─────┴─────┴─────┘

    >>> # transformer can also be dumped to json and reinitialised

    >>> json_dump = transformer.to_json()
    >>> pprint(json_dump)
    {'classname': 'QuantileCappingTransformer',
     'fit': {'is_fitted_': True,
             'quantile_capping_values': {'a': [2.0, 4.0], 'b': [None, 40.0]}},
     'init': {'copy': False,
              'quantiles': {'a': [0.4, 0.8], 'b': [None, 0.8]},
              'return_native': True,
              'verbose': False,
              'weights_column': None},
     'tubular_version': ...}

    >>> QuantileCappingTransformer.from_json(json_dump)
    QuantileCappingTransformer(quantiles={'a': [0.4, 0.8], 'b': [None, 0.8]})

    ```

    """


@register
class ValueOutOfRangeNullTransformer(
    _OutOfRangeNullExprsMixin, BaseValueCappingTransformer
):
    """Transformer to set values outside of a user supplied range to null.

    Cut off values are supplied directly by the user. To learn them from
    the data, see `QuantileOutOfRangeNullTransformer`.

    Attributes
    ----------
    capping_values : dict of {str: CappingValues}
        Capping values to apply to each column, capping_values argument.
    dtype : {"Float64", "Float32"}
        dtype of the transformed columns.
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from pprint import pprint

    >>> transformer = ValueOutOfRangeNullTransformer(
    ...     capping_values={"a": [10, 20], "b": [1, 3]},
    ... )
    >>> transformer
    ValueOutOfRangeNullTransformer(capping_values={'a': [10, 20], 'b': [1, 3]})

    >>> test_df = pl.DataFrame(
    ...     {"a": [1, 15, 18, 25], "b": [6, 2, 7, 1], "c": [1, 2, 3, 4]}
    ... )

    >>> transformer.transform(test_df)
    shape: (4, 3)
    ┌──────┬──────┬─────┐
    │ a    ┆ b    ┆ c   │
    │ ---  ┆ ---  ┆ --- │
    │ f64  ┆ f64  ┆ i64 │
    ╞══════╪══════╪═════╡
    │ null ┆ null ┆ 1   │
    │ 15.0 ┆ 2.0  ┆ 2   │
    │ 18.0 ┆ null ┆ 3   │
    │ null ┆ 1.0  ┆ 4   │
    └──────┴──────┴─────┘

    >>> # transformer can also be dumped to json and reinitialised

    >>> json_dump = transformer.to_json()
    >>> pprint(json_dump)
    {'classname': 'ValueOutOfRangeNullTransformer',
     'fit': {'is_fitted_': True},
     'init': {'capping_values': {'a': [10, 20], 'b': [1, 3]},
              'copy': False,
              'dtype': 'Float64',
              'return_native': True,
              'verbose': False},
     'tubular_version': ...}

    >>> ValueOutOfRangeNullTransformer.from_json(json_dump)
    ValueOutOfRangeNullTransformer(capping_values={'a': [10, 20], 'b': [1, 3]})

    ```

    """

    @beartype
    def __init__(
        self,
        capping_values: dict[str, CappingValues],
        dtype: FloatTypeAnnotated = "Float64",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        capping_values : dict of {str: CappingValues}
            Dictionary of capping values to apply to each column.
            The keys in the dict should be the column names and each
            item in the dict should be a list of length 2.
            Items in the lists should be ints or floats or None.
            The first item in the list is the minimum capping value and
            the second item in the list is the maximum capping value.
            If None is supplied for either value then that capping will
            not take place for that particular column. Both items in the
            lists cannot be None.
        dtype : {"Float64", "Float32"}
            Control dtype to return.
        **kwargs : bool
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        Examples
        --------
        ```pycon
        >>> ValueOutOfRangeNullTransformer(
        ...     capping_values={"a": [10, 20], "b": [1, 3]},
        ... )
        ValueOutOfRangeNullTransformer(capping_values={'a': [10, 20], 'b': [1, 3]})

        ```

        """
        super().__init__(capping_values=capping_values, **kwargs)

        self.dtype = dtype


@register
class QuantileOutOfRangeNullTransformer(
    _OutOfRangeNullExprsMixin, BaseQuantileCappingTransformer
):
    """Transformer to set values outside of quantiles learnt from the data to null.

    Cut off values are learnt in fit from the supplied quantiles
    (optionally weighted by a weights column). To supply cut off values
    directly, see `ValueOutOfRangeNullTransformer`.

    Attributes
    ----------
    quantiles : dict of {str, CappingValues}
        Quantiles to set capping values at from input data.
    quantile_capping_values : dict of {str: CappingValues}
        Capping values learned from quantiles to apply to each column.
        Populated when fit is run.
    weights_column : str or None
        weights_column argument.
    dtype : {"Float64", "Float32"}
        dtype of the transformed columns.
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.

    Examples
    --------
    ```pycon
    >>> import polars as pl
    >>> from pprint import pprint

    >>> transformer = QuantileOutOfRangeNullTransformer(
    ...     quantiles={"a": [0.4, 0.8], "b": [None, 0.8]},
    ... )

    >>> test_df = pl.DataFrame(
    ...     {"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50], "c": [1, 2, 3, 4, 5]}
    ... )

    >>> transformer.fit(test_df)
    QuantileOutOfRangeNullTransformer(quantiles={'a': [0.4, 0.8], 'b': [None, 0.8]})

    >>> transformer.transform(test_df)
    shape: (5, 3)
    ┌──────┬──────┬─────┐
    │ a    ┆ b    ┆ c   │
    │ ---  ┆ ---  ┆ --- │
    │ f64  ┆ f64  ┆ i64 │
    ╞══════╪══════╪═════╡
    │ null ┆ 10.0 ┆ 1   │
    │ 2.0  ┆ 20.0 ┆ 2   │
    │ 3.0  ┆ 30.0 ┆ 3   │
    │ 4.0  ┆ 40.0 ┆ 4   │
    │ null ┆ null ┆ 5   │
    └──────┴──────┴─────┘

    >>> # transformer can also be dumped to json and reinitialised

    >>> json_dump = transformer.to_json()
    >>> pprint(json_dump)
    {'classname': 'QuantileOutOfRangeNullTransformer',
     'fit': {'is_fitted_': True,
             'quantile_capping_values': {'a': [2.0, 4.0], 'b': [None, 40.0]}},
     'init': {'copy': False,
              'dtype': 'Float64',
              'quantiles': {'a': [0.4, 0.8], 'b': [None, 0.8]},
              'return_native': True,
              'verbose': False,
              'weights_column': None},
     'tubular_version': ...}

    >>> QuantileOutOfRangeNullTransformer.from_json(json_dump)
    QuantileOutOfRangeNullTransformer(quantiles={'a': [0.4, 0.8], 'b': [None, 0.8]})

    ```

    """

    @beartype
    def __init__(
        self,
        quantiles: dict[str, CappingValues],
        weights_column: str | None = None,
        dtype: FloatTypeAnnotated = "Float64",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        quantiles : dict of {str: CappingValues}
            Dictionary of quantiles in the range [0, 1] to set capping
            values at for each column.
            The keys in the dict should be the column names and each
            item in the dict should be a list of length 2.
            Items in the lists should be ints or floats or None.
            The first item in the list is the lower quantile and the
            second item is the upper quantile to set the capping value
            from.
            The fit method calculates the values quantile from the input
            data X.
            If None is supplied for either value then that capping will
            not take place for that particular column. Both items in the
            lists cannot be None.
        weights_column : str, optional
            Optional weights column argument that allows weighted
            quantiles to be calculated.
        dtype : {"Float64", "Float32"}
            Control dtype to return.
        **kwargs : bool
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        Examples
        --------
        ```pycon
        >>> QuantileOutOfRangeNullTransformer(
        ...     quantiles={"a": [0.01, 0.99], "b": [0.05, 0.95]},
        ... )
        QuantileOutOfRangeNullTransformer(quantiles={'a': [0.01, 0.99],
                                                     'b': [0.05, 0.95]})

        ```

        """
        super().__init__(quantiles=quantiles, weights_column=weights_column, **kwargs)

        self.dtype = dtype


# DEPRECATED CLASSES


class _LegacyRangesMixin:
    """Mixin for deprecated transformers accepting capping values or quantiles.

    Intended to be combined with both BaseValueCappingTransformer and
    BaseQuantileCappingTransformer. Dispatches to the helper methods of
    those classes depending on which argument was supplied, and skips their
    init/fit/to_json (which only support a single mode) in favour of the
    shared BaseCappingTransformer logic.
    """

    deprecated = True

    FITS = True

    def _skip_single_mode_bases(self) -> super:
        """Get proxy for the classes after the single mode bases in the MRO.

        Used by to_json, so that the single mode to_json methods are skipped
        and the next one in the MRO is used (the action mixin's if it has one,
        otherwise BaseCappingTransformer's).

        Returns
        -------
        super
            Proxy resolving methods after BaseQuantileCappingTransformer.

        """
        return super(BaseQuantileCappingTransformer, self)

    def _init_legacy_ranges(
        self,
        capping_values: dict[str, CappingValues] | None,
        quantiles: dict[str, CappingValues] | None,
        weights_column: str | None,
    ) -> list[str]:
        """Validate and store capping values or quantiles.

        Parameters
        ----------
        capping_values : dict of {str: CappingValues} or None
            Capping values to apply to each column.
        quantiles : dict of {str: CappingValues} or None
            Quantiles to learn capping values from, per column.
        weights_column : str or None
            Optional weights column to use when calculating quantiles.

        Returns
        -------
        list of str
            Columns to cap.

        Raises
        ------
        ValueError
            If both or neither of capping_values and quantiles are
            supplied.

        """
        if capping_values is None and quantiles is None:
            msg = (
                f"{self.classname()}: both capping_values and quantiles are None, "
                "either supply capping values in the capping_values argument or supply "
                "quantiles that can be learnt in the fit method"
            )
            raise ValueError(msg)

        if capping_values is not None and quantiles is not None:
            msg = (
                f"{self.classname()}: both capping_values and quantiles are not None, "
                "supply one or the other"
            )
            raise ValueError(msg)

        self.capping_values = None
        self.quantiles = None
        self.weights_column = weights_column

        if capping_values is not None:
            self.check_capping_values_dict(capping_values, "capping_values")
            self.capping_values = capping_values
            return list(capping_values.keys())

        self.check_capping_values_dict(quantiles, "quantiles")
        self.quantiles = quantiles
        return list(quantiles.keys())

    def _get_capping_ranges(self) -> dict[str, CappingValues]:
        """Get the capping ranges to apply in transform.

        Returns
        -------
        dict of {str: CappingValues}
            The capping values learnt in fit if quantiles were supplied,
            otherwise the user supplied capping values.

        """
        if self.quantiles is not None:
            return self.quantile_capping_values

        return self.capping_values

    def _check_ready_for_transform(self) -> None:
        """Check that any learnt capping ranges are present."""
        if self.quantiles is not None:
            self.check_is_fitted(["quantile_capping_values"])

    @block_from_json
    @beartype
    def fit(
        self, X: DataFrame, y: Series | LazyFrame | None = None
    ) -> _LegacyRangesMixin:
        """Learn capping values from input data X, if quantiles were supplied.

        Parameters
        ----------
        X : DataFrame
            A dataframe with required columns to be capped.
        y : Series or LazyFrame, optional
            Required for pipeline.

        Returns
        -------
        _LegacyRangesMixin
            Fitted instance of class.

        """
        BaseCappingTransformer.fit(self, X, y)

        if self.quantiles is not None:
            self._fit_quantile_capping_values(X)

        else:
            msg = (
                f"{self.classname()}: quantiles not set so no fitting done in "
                f"{self.classname()}"
            )
            warnings.warn(msg, stacklevel=2)

        self.is_fitted_ = True

        return self

    def to_json(self) -> dict:
        """Return a JSON-serializable representation of the transformer.

        Returns
        -------
        dict
            Dictionary containing all necessary attributes to recreate
            the transformer with `from_json`. Keys include 'init'
            (initialization parameters) and 'fit' (fitted values).

        """
        data = self._skip_single_mode_bases().to_json()

        data["init"].update(
            {
                "capping_values": self.capping_values,
                "quantiles": self.quantiles,
                "weights_column": self.weights_column,
            },
        )

        # transformer only fits for quantiles setting
        if self.quantiles is not None:
            self.check_is_fitted(["quantile_capping_values"])

            data["fit"]["quantile_capping_values"] = _sort_dict(
                self.quantile_capping_values
            )

        return data


@register
@deprecated(
    """This transformer has been deprecated and replaced with type specific transformer
    classes, please use QuantileCappingTransformer/ValueCappingTransformer
    from this file instead.
    """,
)
class CappingTransformer(
    _LegacyRangesMixin,
    BaseValueCappingTransformer,
    BaseQuantileCappingTransformer,
    _ClipExprsMixin,
    BaseCappingTransformer,
):
    """Transformer to cap numeric values at both or either minimum and maximum values.

    .. deprecated::
        `CappingTransformer` is deprecated and will be removed in a
        future release. Use `ValueCappingTransformer` to supply capping
        values directly, or `QuantileCappingTransformer` to learn them
        from quantiles.

    For max capping any values above the cap value will be set to the
    cap. Similarly for min capping any values below the cap will be set
    to the cap. Only works for numeric columns.

    Attributes
    ----------
    capping_values : dict of {str: CappingValues} or None
        Capping values to apply to each column, capping_values argument.
    quantiles : dict of {str: CappingValues} or None
        Quantiles to set capping values at from input data.
    quantile_capping_values : dict of {str: CappingValues}
        Capping values learned from quantiles (if provided) to apply to
        each column. Populated when fit is run.
    weights_column : str or None
        weights_column argument.
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.
    deprecated : bool
        Class attribute, indicates the class has been deprecated.

    Examples
    --------
    ```pycon
    >>> import warnings
    >>> import polars as pl

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     transformer = CappingTransformer(
    ...         capping_values={"a": [10, 20], "b": [1, 3]},
    ...     )

    >>> test_df = pl.DataFrame(
    ...     {"a": [1, 15, 18, 25], "b": [6, 2, 7, 1], "c": [1, 2, 3, 4]}
    ... )

    >>> transformer.transform(test_df)
    shape: (4, 3)
    ┌─────┬─────┬─────┐
    │ a   ┆ b   ┆ c   │
    │ --- ┆ --- ┆ --- │
    │ i64 ┆ i64 ┆ i64 │
    ╞═════╪═════╪═════╡
    │ 10  ┆ 3   ┆ 1   │
    │ 15  ┆ 2   ┆ 2   │
    │ 18  ┆ 3   ┆ 3   │
    │ 20  ┆ 1   ┆ 4   │
    └─────┴─────┴─────┘

    ```

    """

    deprecated = True

    @beartype
    def __init__(
        self,
        capping_values: dict[str, CappingValues] | None = None,
        quantiles: dict[str, CappingValues] | None = None,
        weights_column: str | None = None,
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        capping_values : dict of {str: CappingValues}, optional
            Dictionary of capping values to apply to each column.
            The keys in the dict should be the column names and each
            item in the dict should be a list of length 2.
            Items in the lists should be ints or floats or None.
            The first item in the list is the minimum capping value and
            the second item in the list is the maximum capping value.
            If None is supplied for either value then that capping will
            not take place for that particular column. Both items in the
            lists cannot be None.
            Either one of `capping_values` or `quantiles` must be
            supplied.
        quantiles : dict of {str: CappingValues}, optional
            Dictionary of quantiles in the range [0, 1] to set capping
            values at for each column.
            The keys in the dict should be the column names and each
            item in the dict should be a list of length 2.
            Items in the lists should be ints or floats or None.
            The first item in the list is the lower quantile and the
            second item is the upper quantile to set the capping value
            from.
            The fit method calculates the values quantile from the input
            data X.
            If None is supplied for either value then that capping will
            not take place for that particular column. Both items in the
            lists cannot be None.
            Either one of `capping_values` or `quantiles` must be
            supplied.
        weights_column : str, optional
            Optional weights column argument that can be used in
            combination with `quantiles`. Not used if `capping_values`
            is supplied. Allows weighted quantiles to be calculated.
        **kwargs : bool
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        columns = self._init_legacy_ranges(capping_values, quantiles, weights_column)

        BaseCappingTransformer.__init__(self, columns=columns, **kwargs)


@register
@deprecated(
    """This transformer has been deprecated and replaced with type specific transformer
    classes, please use QuantileOutOfRangeNullTransformer/ValueOutOfRangeNullTransformer
    from this file instead.
    """,
)
class OutOfRangeNullTransformer(
    _LegacyRangesMixin,
    BaseValueCappingTransformer,
    BaseQuantileCappingTransformer,
    _OutOfRangeNullExprsMixin,
    BaseCappingTransformer,
):
    """Transformer to set values outside of a range to null.

    .. deprecated::
        `OutOfRangeNullTransformer` is deprecated and will be removed in
        a future release. Use `ValueOutOfRangeNullTransformer` to
        supply cut off values directly, or
        `QuantileOutOfRangeNullTransformer` to learn them from
        quantiles.

    This transformer sets the cut off values in the same way as
    the CappingTransformer. So either the user can specify them
    directly in the capping_values argument or they can be calculated
    in the fit method, if the user supplies the quantiles argument.

    Attributes
    ----------
    capping_values : dict of {str: CappingValues} or None
        Capping values to apply to each column, capping_values argument.
    quantiles : dict of {str: CappingValues} or None
        Quantiles to set capping values at from input data.
    quantile_capping_values : dict of {str: CappingValues}
        Capping values learned from quantiles (if provided) to apply to
        each column. Populated when fit is run.
    weights_column : str or None
        weights_column argument.
    dtype : {"Float64", "Float32"}
        dtype of the transformed columns.
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits it's supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    jsonable : bool
        Class attribute, indicates if transformer supports to/from_json
        methods.
    FITS : bool
        Class attribute, indicates whether transform requires fit to be
        run first.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.
    deprecated : bool
        Class attribute, indicates the class has been deprecated.

    Examples
    --------
    ```pycon
    >>> import warnings
    >>> import polars as pl

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     transformer = OutOfRangeNullTransformer(
    ...         capping_values={"a": [10, 20], "b": [1, 3]},
    ...     )
    >>> transformer
    OutOfRangeNullTransformer(capping_values={'a': [10, 20], 'b': [1, 3]})

    >>> test_df = pl.DataFrame(
    ...     {"a": [1, 15, 18, 25], "b": [6, 2, 7, 1], "c": [1, 2, 3, 4]}
    ... )

    >>> transformer.transform(test_df)
    shape: (4, 3)
    ┌──────┬──────┬─────┐
    │ a    ┆ b    ┆ c   │
    │ ---  ┆ ---  ┆ --- │
    │ f64  ┆ f64  ┆ i64 │
    ╞══════╪══════╪═════╡
    │ null ┆ null ┆ 1   │
    │ 15.0 ┆ 2.0  ┆ 2   │
    │ 18.0 ┆ null ┆ 3   │
    │ null ┆ 1.0  ┆ 4   │
    └──────┴──────┴─────┘

    ```

    """

    deprecated = True

    @beartype
    def __init__(
        self,
        capping_values: dict[str, CappingValues] | None = None,
        quantiles: dict[str, CappingValues] | None = None,
        weights_column: str | None = None,
        dtype: FloatTypeAnnotated = "Float64",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        capping_values : dict of {str: CappingValues}, optional
            Dictionary of capping values to apply to each column.
            The keys in the dict should be the column names and each
            item in the dict should be a list of length 2.
            Items in the lists should be ints or floats or None.
            The first item in the list is the minimum capping value and
            the second item in the list is the maximum capping value.
            If None is supplied for either value then that capping will
            not take place for that particular column. Both items in the
            lists cannot be None.
            Either one of `capping_values` or `quantiles` must be
            supplied.
        quantiles : dict of {str: CappingValues}, optional
            Dictionary of quantiles to set capping values at for each
            column.
            The keys in the dict should be the column names and each
            item in the dict should be a list of length 2.
            Items in the lists should be ints or floats or None.
            The first item in the list is the lower quantile and the
            second item is the upper quantile to set the capping value
            from.
            The fit method calculates the values quantile from the input
            data X.
            If None is supplied for either value then that capping will
            not take place for that particular column. Both items in the
            lists cannot be None.
            Either one of `capping_values` or `quantiles` must be
            supplied.
        weights_column : str, optional
            Optional weights column argument that can be used in
            combination with `quantiles`. Not used if `capping_values`
            is supplied. Allows weighted quantiles to be calculated.
        dtype : {"Float64", "Float32"}
            Control dtype to return.
        **kwargs : bool
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        columns = self._init_legacy_ranges(capping_values, quantiles, weights_column)

        BaseCappingTransformer.__init__(self, columns=columns, **kwargs)

        self.dtype = dtype
