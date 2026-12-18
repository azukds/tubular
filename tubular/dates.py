"""Contains transformers for working with date columns."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, ClassVar, Self

import narwhals as nw
import numpy as np
from beartype import beartype
from typing_extensions import deprecated

from tubular._utils import (
    _convert_dataframe_to_narwhals,
    _return_narwhals_or_native_dataframe,
    block_from_json,
)
from tubular.base import BaseTransformer, register
from tubular.functions.dates import (
    INCLUDE_OPTIONS,
    RANGE_TO_MAP,
    DateDifferenceUnitsOptionsStr,
    DatetimeComponentOptionList,
    DatetimeComponentOptionStr,
    DatetimeInfoOptionList,
    DatetimeInfoOptionStr,
    DatetimeSinusoidUnitsOptionStr,
    MethodOptionList,
    MethodOptionStr,
    NumberNotBool,
    check_if_three_date_columns_are_sequential,
    convert_columns_to_datetime,
    diff_two_dates,
    extract_datetime_components,
    extract_datetime_info,
    extract_datetime_sinusoid_components,
    get_datetime_sinusoid_transformed_col_name,
)
from tubular.types import (
    DataFrame,
    ListOfThreeStrs,
    ListOfTwoStrs,
)

if TYPE_CHECKING:
    from narwhals.typing import FrameT

TIME_UNITS = ["us", "ns", "ms"]


@register
class BaseGenericDateTransformer(
    BaseTransformer,
):
    """Extends BaseTransformer for datetime/date scenarios.

    Attributes
    ----------
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    polars_compatible : bool
        Class attribute, indicates whether transformer has been
        converted to polars/pandas agnostic narwhals framework.
    return_native : bool, default=True
        Controls whether transformer returns narwhals or native
        pandas/polars type.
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
    >>> BaseGenericDateTransformer(
    ...     columns=["a", "b"],
    ...     new_column_name="bla",
    ... )
    BaseGenericDateTransformer(columns=['a', 'b'], new_column_name='bla')

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: list[str] | str,
        new_column_name: str,
        **kwargs: bool | None,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : list of str or str
            Columns to apply the transformation to.
        new_column_name : str
            Name for the new column containing result of transformation.
        **kwargs
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        super().__init__(columns=columns, **kwargs)

        self.new_column_name = new_column_name
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict of {str: dict of {str: Any}}
            Jsonified transformer. Nested dict containing levels for
            attributes set at init and fit.

        Examples
        --------
        ```pycon
        >>> transformer = BaseGenericDateTransformer(
        ...     columns=["a", "b"], new_column_name="bla"
        ... )

        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'BaseGenericDateTransformer',
         'init': {'columns': ['a', 'b'],
         'copy': False,
         'verbose': False,
         'return_native': True,
         'new_column_name': 'bla'},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()

        json_dict["init"]["new_column_name"] = self.new_column_name

        return json_dict

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list of str
            List of features modified/created by the transformer.

        Raises
        ------
        TypeError:
            if called for base classes

        Examples
        --------
        ```pycon
        >>> transformer = DateDifferenceTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="bla",
        ... )

        >>> transformer.get_feature_names_out()
        ['bla']

        ```

        """
        # doesn't make sense to call this for base classes themselves, so skip
        if type(self) in {
            BaseGenericDateTransformer,
            BaseDatetimeTransformer,
        }:
            msg = (
                f"{self.classname()}: get_feature_names_out method can"
                "only be called for child classes"
            )
            raise TypeError(msg)

        return [self.new_column_name]

    def get_features_out_lineage(self) -> dict[str, list[str]]:
        """Map output features to inputs which they depend on.

        This covers the base case where output columns match input
        columns exactly, transformers which break this pattern will
        need to overload this method.

        Returns
        -------
        dict[str, list[str]]:
            dict mapping output features to input features which they depend on

        Raises
        ------
        TypeError:
            if called for base classes

        Examples
        --------
        ```pycon
        >>> transformer = DateDifferenceTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="bla",
        ... )

        >>> transformer.get_features_out_lineage()
        {'bla': ['a', 'b']}

        ```

        """
        # doesn't make sense to call this for base classes themselves, so skip
        if type(self) in {
            BaseGenericDateTransformer,
            BaseDatetimeTransformer,
        }:
            msg = (
                f"{self.classname()}: get_feature_names_out method can "
                "only be called for child classes"
            )
            raise TypeError(msg)

        return {self.new_column_name: self.columns}

    def select(self, features: list[str]) -> Self:
        """Edit transformer to just create selected features.

        Parameters
        ----------
        features:
            list of features to select down to

        Returns
        -------
        Self:
            self, edited in place

        Raises
        ------
        TypeError:
            if called for base classes

        Examples
        --------
        ```pycon
        >>> transformer = DateDifferenceTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="bla",
        ... )
        >>> transformer
        DateDifferenceTransformer(columns=['a', 'b'], new_column_name='bla')

        >>> transformer.select([])
        DateDifferenceTransformer(columns=[], new_column_name='bla')

        ```

        """
        # doesn't make sense to call this for base classes themselves, so skip
        if type(self) in {
            BaseGenericDateTransformer,
            BaseDatetimeTransformer,
        }:
            msg = (
                f"{self.classname()}: get_feature_names_out method can "
                "only be called for child classes"
            )
            raise TypeError(msg)

        selected_columns = None
        for feature in features:
            if feature == self.new_column_name:
                selected_columns = self.columns
                break

        if selected_columns is None:
            self.columns = []

        return self

    @beartype
    def check_columns_are_date_or_datetime(
        self,
        X: DataFrame,
        datetime_only: bool,
    ) -> None:
        """Check types of provided columns.

        Columns must be datetime or date type, depending on the
        `datetime_only` flag. If a column does not meet the expected
        type criteria, a TypeError is raised.

        Parameters
        ----------
        X : DataFrame
            Data to validate.
        datetime_only : bool
            Indicates whether ONLY datetime types are accepted.

        Raises
        ------
        TypeError
            If non date/datetime types are found.
        TypeError
            If mismatched date/datetime types are found, types should be
            consistent.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = BaseGenericDateTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="bla",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [datetime.date(1993, 9, 27),
        ...               datetime.date(2005, 10, 7)],
        ...         "b": [datetime.date(1991, 5, 22),
        ...               datetime.date(2001, 12, 10)],
        ...     },
        ... )

        >>> transformer.check_columns_are_date_or_datetime(
        ...     test_df, datetime_only=False
        ... )

        ```

        """
        X = _convert_dataframe_to_narwhals(X)

        type_msg = ["Datetime"]
        date_type = nw.Date
        allowed_types = [nw.Datetime]
        if not datetime_only:
            allowed_types = [*allowed_types, date_type]
            type_msg += ["Date"]

        schema = X.collect_schema()

        for col in self.columns:
            is_datetime = False
            is_date = False
            if isinstance(schema[col], nw.Datetime):
                is_datetime = True

            elif schema[col] == nw.Date:
                is_date = True

            # first check for invalid types (non date/datetime)
            if (not is_datetime) and (not (not datetime_only and is_date)):
                msg = (
                    f"{self.classname()}: {col} type should be in {type_msg} but got "
                    f"{schema[col]}. Note, Datetime columns should have time_unit in "
                    f"{TIME_UNITS} and time_zones from zoneinfo.available_timezones()"
                )
                raise TypeError(msg)

        # process datetime types for more readable error messages
        present_types = {
            dtype if not isinstance(dtype, nw.Datetime) else nw.Datetime
            for name, dtype in schema.items()
            if name in self.columns
        }

        valid_types = present_types.issubset(set(allowed_types))
        # convert to list and sort to ensure reproducible order
        present_types = {str(value) for value in present_types}
        present_types = list(present_types)
        present_types.sort()

        # next check for consistent types (all date or all datetime)
        if not valid_types or len(present_types) > 1:
            msg = (
                f"{self.classname()}: Columns fed to datetime transformers should "
                f"be {type_msg} and have consistent types, but found {present_types}. "
                f"Note, Datetime columns should have time_unit in {TIME_UNITS} and "
                "time_zones from zoneinfo.available_timezones(). Please use "
                "ToDatetimeTransformer to standardise."
            )
            raise TypeError(msg)

    @beartype
    def transform(
        self,
        X: DataFrame,
        datetime_only: bool = False,
        return_native_override: bool | None = None,
    ) -> DataFrame:
        """Validate data pre transform.

        Parameters
        ----------
        X : DataFrame
            Data containing self.columns.
        datetime_only : bool, default=False
            Indicates whether ONLY datetime types are accepted.
        return_native_override : bool, optional
            Option to override return_native attr in transformer, useful
            when calling parent methods.

        Returns
        -------
        X : DataFrame
            Validated data.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = BaseGenericDateTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="bla",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [datetime.date(1993, 9, 27),
        ...               datetime.date(2005, 10, 7)],
        ...         "b": [datetime.date(1991, 5, 22),
        ...               datetime.date(2001, 12, 10)],
        ...     },
        ... )

        # base transform has no effect on data
        >>> transformer.transform(test_df)
        shape: (2, 2)
        ┌────────────┬────────────┐
        │ a          ┆ b          │
        │ ---        ┆ ---        │
        │ date       ┆ date       │
        ╞════════════╪════════════╡
        │ 1993-09-27 ┆ 1991-05-22 │
        │ 2005-10-07 ┆ 2001-12-10 │
        └────────────┴────────────┘

        ```

        """
        return_native = self._process_return_native(return_native_override)

        X = super().transform(X, return_native_override=False)

        X = _convert_dataframe_to_narwhals(X)

        self.check_columns_are_date_or_datetime(X, datetime_only=datetime_only)

        return _return_narwhals_or_native_dataframe(X, return_native)


@register
class BaseDatetimeTransformer(BaseGenericDateTransformer):
    """Extends BaseTransformer for datetime scenarios.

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

    Examples
    --------
    ```pycon
    >>> BaseDatetimeTransformer(
    ...     columns=["a", "b"],
    ...     new_column_name="bla",
    ... )
    BaseDatetimeTransformer(columns=['a', 'b'], new_column_name='bla')

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = False

    @beartype
    def __init__(
        self,
        columns: list[str] | str,
        new_column_name: str,
        **kwargs: bool | None,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : list of str or str
            Columns to apply the transformation to.
        new_column_name : str
            Name for the new column containing result of transformation.
        **kwargs
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        super().__init__(
            columns=columns,
            new_column_name=new_column_name,
            **kwargs,
        )
        self.is_fitted_ = True  # Does not fit

    @beartype
    def transform(
        self,
        X: DataFrame,
        return_native_override: bool | None = None,
    ) -> DataFrame:
        """Check types of selected columns in provided data.

        Parameters
        ----------
        X : DataFrame
            Data containing self.columns.
        return_native_override : bool, optional
            Option to override return_native attr in transformer, useful
            when calling parent methods.

        Returns
        -------
        X : DataFrame
            Validated data.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = BaseDatetimeTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="bla",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [datetime.datetime(1993, 9, 27),
        ...               datetime.datetime(2005, 10, 7)],
        ...         "b": [datetime.datetime(1991, 5, 22),
        ...               datetime.datetime(2001, 12, 10)],
        ...     },
        ... )

        # base transform has no effect on data
        >>> transformer.transform(test_df)
        shape: (2, 2)
        ┌─────────────────────┬─────────────────────┐
        │ a                   ┆ b                   │
        │ ---                 ┆ ---                 │
        │ datetime[μs]        ┆ datetime[μs]        │
        ╞═════════════════════╪═════════════════════╡
        │ 1993-09-27 00:00:00 ┆ 1991-05-22 00:00:00 │
        │ 2005-10-07 00:00:00 ┆ 2001-12-10 00:00:00 │
        └─────────────────────┴─────────────────────┘

        ```

        """
        return_native = self._process_return_native(return_native_override)

        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(X, datetime_only=True, return_native_override=False)

        return _return_narwhals_or_native_dataframe(X, return_native)


@register
class DateDifferenceTransformer(BaseGenericDateTransformer):
    """Class to calculate the difference between 2 date fields in specified units.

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

    Examples
    --------
    ```pycon
    >>> transformer = DateDifferenceTransformer(
    ...     columns=["a", "b"],
    ...     new_column_name="bla",
    ...     units="common_year",
    ... )
    >>> transformer
    DateDifferenceTransformer(columns=['a', 'b'], new_column_name='bla',
                              units='common_year')

    # transformer can also be dumped to json and reinitialised
    >>> json_dump = transformer.to_json()
    >>> json_dump  # doctest: +NORMALIZE_WHITESPACE
    {'tubular_version': ...,
     'classname': 'DateDifferenceTransformer',
     'init': {'columns': ['a', 'b'],
     'copy': False,
     'verbose': False,
     'return_native': True,
     'new_column_name': 'bla',
     'units': 'common_year',
     'custom_days_divider': None},
     'fit': {'is_fitted_': True}}

    >>> DateDifferenceTransformer.from_json(json_dump)
    DateDifferenceTransformer(columns=['a', 'b'], new_column_name='bla',
                              units='common_year')

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: ListOfTwoStrs,
        new_column_name: str,
        units: DateDifferenceUnitsOptionsStr = "D",
        custom_days_divider: int | None = None,
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : ListOfTwoStrs
            List of 2 columns. First column will be subtracted from
            second.
        new_column_name : str
            Name given to calculated datediff column.
        units : str, default='D'
            Accepted values are "week", "fortnight", "lunar_month",
            "common_year", "custom_days", 'D', 'h', 'm', 's'.
        custom_days_divider : int, optional
            Integer value for the "custom_days" unit.
        **kwargs
            Bool arguments for base class, e.g. verbose.

        """
        self.units = units
        self.custom_days_divider = custom_days_divider

        super().__init__(
            columns=columns,
            new_column_name=new_column_name,
            **kwargs,
        )

        # This attribute is not for use in any method, use 'columns'
        # instead. Here only as a fix to allow string representation of
        # transformer.
        self.column_lower = columns[0]
        self.column_upper = columns[1]
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict of {str: dict of {str: Any}}
            Jsonified transformer. Nested dict containing levels for
            attributes set at init and fit.

        Examples
        --------
        ```pycon
        >>> transformer = DateDifferenceTransformer(
        ...     columns=["a", "b"], new_column_name="a_diff_b"
        ... )

        # version will vary for local vs CI, so use ... as generic match
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'DateDifferenceTransformer',
         'init': {'columns': ['a', 'b'],
         'copy': False, 'verbose': False,
         'return_native': True,
         'new_column_name': 'a_diff_b',
         'units': 'D',
         'custom_days_divider': None},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "new_column_name": self.new_column_name,
                "units": self.units,
                "custom_days_divider": self.custom_days_divider,
            },
        )

        return json_dict

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return [
            diff_two_dates(
                columns=self.columns,
                units=self.units,
                new_column_name=self.new_column_name,
                custom_days_divider=self.custom_days_divider,
            )
        ]

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Calculate difference between the given fields in the specified units.

        Parameters
        ----------
        X : DataFrame
            Data containing self.columns.

        Returns
        -------
        DataFrame
            Dataframe with added date difference column.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = DateDifferenceTransformer(
        ...     columns=["a", "b"],
        ...     new_column_name="a_b_difference_years",
        ...     units="common_year",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [datetime.date(1993, 9, 27),
        ...               datetime.date(2005, 10, 7)],
        ...         "b": [datetime.date(1991, 5, 22),
        ...               datetime.date(2001, 12, 10)],
        ...     },
        ... )

        >>> transformer.transform(test_df)
        shape: (2, 3)
        ┌────────────┬────────────┬──────────────────────┐
        │ a          ┆ b          ┆ a_b_difference_years │
        │ ---        ┆ ---        ┆ ---                  │
        │ date       ┆ date       ┆ f64                  │
        ╞════════════╪════════════╪══════════════════════╡
        │ 1993-09-27 ┆ 1991-05-22 ┆ -2.353425            │
        │ 2005-10-07 ┆ 2001-12-10 ┆ -3.827397            │
        └────────────┴────────────┴──────────────────────┘

        ```

        """
        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(
            *transform_exprs,
        )

        return _return_narwhals_or_native_dataframe(X, self.return_native)


@register
class ToDatetimeTransformer(BaseTransformer):
    """Class to convert specified columns to datetime.

    Class simply uses the pd.to_datetime method on the specified
    columns.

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

    Examples
    --------
    ```pycon
    >>> transformer = ToDatetimeTransformer(
    ...     columns="a",
    ...     time_format="%d/%m/%Y",
    ... )
    >>> transformer
    ToDatetimeTransformer(columns=['a'], time_format='%d/%m/%Y')

    # version will vary for local vs CI, so use ... as generic match
    >>> json_dump = transformer.to_json()
    >>> json_dump  # doctest: +NORMALIZE_WHITESPACE
    {'tubular_version': ...,
     'classname': 'ToDatetimeTransformer',
     'init': {'columns': ['a'],
     'copy': False,
     'verbose': False,
     'return_native': True,
     'time_format': '%d/%m/%Y'},
     'fit': {'is_fitted_': True}}

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: str | list[str],
        time_format: str | None = None,
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : str or list of str
            List of names of the column to convert to datetime.
        time_format : str, optional
            String indicating format of time to parse, e.g. '%d/%m/%Y'.
        **kwargs
            Arbitrary bool keyword arguments passed onto
            pd.to_datetime().

        """
        if not time_format:
            msg = (
                "time_format arg has not been provided, so datetime format will be "
                "inferred"
            )
            warnings.warn(msg, stacklevel=2)

        self.time_format = time_format

        super().__init__(
            columns=columns,
            **kwargs,
        )
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict of {str: dict of {str: Any}}
            Jsonified transformer. Nested dict containing levels for
            attributes set at init and fit.

        Examples
        --------
        ```pycon
        >>> transformer = ToDatetimeTransformer(
        ...     columns="a", time_format="%d/%m/%Y"
        ... )

        # version will vary for local vs CI, so use ... as generic match
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'ToDatetimeTransformer',
         'init': {'columns': ['a'],
         'copy': False,
         'verbose': False,
         'return_native': True,
         'time_format': '%d/%m/%Y'},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()
        json_dict["init"].update(
            {
                "time_format": self.time_format,
            }
        )
        return json_dict

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return convert_columns_to_datetime(
            columns=self.columns, time_format=self.time_format
        )

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Convert specified columns to datetime.

        Parameters
        ----------
        X : DataFrame
            Data with columns to transform.

        Returns
        -------
        DataFrame
            Dataframe with provided columns converted to datetime.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = ToDatetimeTransformer(
        ...     columns="a",
        ...     time_format="%d/%m/%Y",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {"a": ["01/02/2020", "10/12/1996"], "b": [1, 2]}
        ... )

        >>> transformer.transform(test_df)
        shape: (2, 2)
        ┌─────────────────────┬─────┐
        │ a                   ┆ b   │
        │ ---                 ┆ --- │
        │ datetime[μs]        ┆ i64 │
        ╞═════════════════════╪═════╡
        │ 2020-02-01 00:00:00 ┆ 1   │
        │ 1996-12-10 00:00:00 ┆ 2   │
        └─────────────────────┴─────┘

        ```

        """
        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*transform_exprs) if transform_exprs else X

        return _return_narwhals_or_native_dataframe(X, return_native=self.return_native)


@register
class BetweenDatesTransformer(BaseGenericDateTransformer):
    """Transformer to generate a bool col indicating if one date is between two others.

    If any row has `column_lower` greater than `column_upper`, the
    output column for that row will be null instead of raising a
    warning.

    Attributes
    ----------
    built_from_json : bool
        Indicates if transformer was reconstructed from json, which
        limits its supported functionality to .transform.
    column_lower : str
        Name of date column to subtract. This attribute is not for use
        in any method, use `columns` instead. Here only as a fix to
        allow string representation of transformer.
    column_upper : str
        Name of date column to subtract from. This attribute is not for
        use in any method, use `columns` instead. Here only as a fix to
        allow string representation of transformer.
    column_between : str
        Name of column to check if its values fall between
        `column_lower` and `column_upper`. This attribute is not for use
        in any method, use `columns` instead. Here only as a fix to
        allow string representation of transformer.
    columns : list of str
        Contains the names of the columns to compare in the order
        [`column_lower`, `column_between`, `column_upper`].
    new_column_name : str
        new_column_name argument passed when initialising the
        transformer.
    lower_inclusive : bool
        lower_inclusive argument passed when initialising the
        transformer.
    upper_inclusive : bool
        upper_inclusive argument passed when initialising the
        transformer.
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
    >>> BetweenDatesTransformer(
    ...     columns=["a", "b", "c"],
    ...     new_column_name="b_between_a_c",
    ...     lower_inclusive=True,
    ...     upper_inclusive=True,
    ... )
    BetweenDatesTransformer(columns=['a', 'b', 'c'],
                            new_column_name='b_between_a_c')

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: ListOfThreeStrs,
        new_column_name: str,
        lower_inclusive: bool = True,
        upper_inclusive: bool = True,
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : ListOfThreeStrs
            List of columns for comparison, in format
            [lower, to_compare, upper].
        new_column_name : str
            Name for new column to be added to X.
        lower_inclusive : bool, default=True
            If `lower_inclusive` is True the comparison to column_lower
            will be column_lower <= column_between, otherwise the
            comparison will be column_lower < column_between.
        upper_inclusive : bool, default=True
            If `upper_inclusive` is True the comparison to column_upper
            will be column_between <= column_upper, otherwise the
            comparison will be column_between < column_upper.
        **kwargs
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.__init__().

        """
        self.lower_inclusive = lower_inclusive
        self.upper_inclusive = upper_inclusive

        super().__init__(
            columns=columns,
            new_column_name=new_column_name,
            **kwargs,
        )

        # This attribute is not for use in any method, use 'columns'
        # instead. Here only as a fix to allow string representation of
        # transformer.
        self.column_lower = columns[0]
        self.column_upper = columns[2]
        self.column_between = columns[2]
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict of {str: dict of {str: Any}}:
            Jsonified transformer. Nested dict containing levels for
            attributes set at init and fit.

        Examples
        --------
        ```pycon
        >>> transformer = BetweenDatesTransformer(
        ...     columns=["a", "b", "c"],
        ...     new_column_name="b_between_a_c",
        ...     lower_inclusive=True,
        ...     upper_inclusive=False,
        ... )
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'BetweenDatesTransformer',
         'init': {'columns': ['a', 'b', 'c'],
         'copy': False,
         'verbose': False,
         'return_native': True,
         'new_column_name': 'b_between_a_c',
         'lower_inclusive': True,
         'upper_inclusive': False},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "lower_inclusive": self.lower_inclusive,
                "upper_inclusive": self.upper_inclusive,
            },
        )

        return json_dict

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return [
            check_if_three_date_columns_are_sequential(
                columns=self.columns,
                lower_inclusive=self.lower_inclusive,
                upper_inclusive=self.upper_inclusive,
                new_column_name=self.new_column_name,
            )
        ]

    @nw.narwhalify
    def transform(self, X: FrameT) -> FrameT:
        """Create column indicating if middle date is between the other two.

        Rows where the lower bound is greater than the upper bound will
        produce null in the resulting output column for that row.

        Parameters
        ----------
        X : pd/pl/nw.DataFrame
            Data to transform.

        Returns
        -------
        X : pd/pl/nw.DataFrame
            Input X with additional column (self.new_column_name) added.
            This column is boolean and indicates if the middle column is
            between the other 2.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = BetweenDatesTransformer(
        ...     columns=["a", "b", "c"],
        ...     new_column_name="b_between_a_c",
        ...     lower_inclusive=True,
        ...     upper_inclusive=True,
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [
        ...             datetime.date(1990, 9, 27),
        ...             datetime.date(2005, 10, 7),
        ...             datetime.date(2010, 1, 1),
        ...         ],
        ...         "b": [
        ...             datetime.date(1991, 5, 22),
        ...             datetime.date(2001, 12, 10),
        ...             datetime.date(2009, 1, 1),
        ...         ],
        ...         "c": [
        ...             datetime.date(1993, 4, 20),
        ...             datetime.date(2007, 11, 8),
        ...             datetime.date(2008, 1, 1),
        ...         ],
        ...     },
        ... )

        >>> transformer.transform(test_df)
        shape: (3, 4)
        ┌────────────┬────────────┬────────────┬───────────────┐
        │ a          ┆ b          ┆ c          ┆ b_between_a_c │
        │ ---        ┆ ---        ┆ ---        ┆ ---           │
        │ date       ┆ date       ┆ date       ┆ bool          │
        ╞════════════╪════════════╪════════════╪═══════════════╡
        │ 1990-09-27 ┆ 1991-05-22 ┆ 1993-04-20 ┆ true          │
        │ 2005-10-07 ┆ 2001-12-10 ┆ 2007-11-08 ┆ false         │
        │ 2010-01-01 ┆ 2009-01-01 ┆ 2008-01-01 ┆ null          │
        └────────────┴────────────┴────────────┴───────────────┘

        ```

        """
        X = nw.from_native(super().transform(X))

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*transform_exprs)

        return _return_narwhals_or_native_dataframe(X, return_native=self.return_native)


@deprecated(
    """DatetimeInfoExtractor is deprecated and will be removed in a future release.
    Use DatetimeComponentExtractor followed by MappingTransformer with
    DEFAULT_MAPPINGS from tubular.functions.dates instead.
    """,
)
@register
class DatetimeInfoExtractor(BaseDatetimeTransformer):
    """Transformer to extract various features from datetime var.

    Attributes
    ----------
    columns: List[str]
        List of columns for processing

    include : list of str, default = ["timeofday", "timeofmonth", "timeofyear", "dayofweek"]
        Which datetime categorical information to extract

    datetime_mappings : dict, default = None
        Optional argument to define custom mappings for datetime values.

    built_from_json: bool
        indicates if transformer was reconstructed from json, which limits it's supported
        functionality to .transform

    polars_compatible : bool
        class attribute, indicates whether transformer has been converted to polars/pandas agnostic narwhals framework

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Examples
    --------
    ```pycon
    >>> transformer = DatetimeInfoExtractor(
    ...     columns="a",
    ...     include="timeofday",
    ... )
    >>> transformer
    DatetimeInfoExtractor(columns=['a'], datetime_mappings={},
                          include=['timeofday'])

    >>> transformer.to_json()
    {'tubular_version': ..., 'classname': 'DatetimeInfoExtractor', 'init': {'columns': ['a'], 'copy': False, 'verbose': False, 'return_native': True, 'new_column_name': 'dummy', 'include': ['timeofday'], 'datetime_mappings': {}}, 'fit': {'is_fitted_': True}}

    ```

    """  # noqa: E501

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    INCLUDE_OPTIONS = INCLUDE_OPTIONS
    RANGE_TO_MAP = RANGE_TO_MAP

    @beartype
    def __init__(
        self,
        columns: str | list[str],
        include: DatetimeInfoOptionList | DatetimeInfoOptionStr | None = None,
        datetime_mappings: dict[DatetimeInfoOptionStr, dict[int, str]] | None = None,
        **kwargs: str | bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : str or list
            datetime columns to extract information from

        include : list of str, default = ["timeofday", "timeofmonth", "timeofyear", "dayofweek"]
            Which datetime categorical information to extract

        datetime_mappings : dict, default = {}
            Optional argument to define custom mappings for datetime values.
            Keys of the dictionary must be contained in `include`.
            All possible values of each feature must be included in the mappings,
            ie, a mapping for `dayofweek` must include all values 1-7;
            datetime_mappings = {
                                "dayofweek": {
                                            **{i: "week" for i in range(1,6)},
                                            **{i: "week" for i in range(6,8)}
                                            }
                                }

            The required ranges for each mapping are:
                timeofday: 0-23
                timeofmonth: 1-31
                timeofyear: 1-12
                dayofweek: 1-7

            If an option is present in 'include' but no mappings are provided,
            then default values from DEFAULT_MAPPINGS will be used for this
            option.

        **kwargs
            Arbitrary keyword arguments passed onto BaseTransformer.init method.

        """  # noqa: E501
        if include is None:
            include = self.INCLUDE_OPTIONS

        if "new_column_name" in kwargs:
            msg = (
                f"{self.classname()}: new_column_name argument is not used for this "
                "class"
            )
            warnings.warn(msg, stacklevel=2)

            kwargs.pop("new_column_name")

        super().__init__(
            columns=columns,
            new_column_name="dummy",
            **kwargs,
        )

        if isinstance(include, str):
            include = [include]

        self.include = include

        self._check_provided_mappings(datetime_mappings=datetime_mappings)

        self.datetime_mappings = datetime_mappings

        if self.datetime_mappings is None:
            self.datetime_mappings = {}
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict[str, dict[str, Any]]:
            jsonified transformer. Nested dict containing levels for attributes
            set at init and fit.

        Examples
        --------
        >>> transformer=DatetimeInfoExtractor(columns='a')

        >>> transformer.to_json()
        {'tubular_version': ..., 'classname': 'DatetimeInfoExtractor', 'init': {'columns': ['a'], 'copy': False, 'verbose': False, 'return_native': True, 'new_column_name': 'dummy', 'include': ['timeofday', 'timeofmonth', 'timeofyear', 'dayofweek'], 'datetime_mappings': {}}, 'fit': {'is_fitted_': True}}

        """  # noqa: E501
        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "include": self.include,
                "datetime_mappings": self.datetime_mappings,
            },
        )

        return json_dict

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list[str]:
            list of features modified/created by the transformer

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeInfoExtractor(
        ...     columns=["a", "b"],
        ...     include=["timeofday", "timeofmonth"],
        ... )

        >>> transformer.get_feature_names_out()
        ['a_timeofday', 'a_timeofmonth', 'b_timeofday', 'b_timeofmonth']

        ```

        """
        return [
            col + "_" + include_option
            for col in self.columns
            for include_option in self.include
        ]

    def get_features_out_lineage(self) -> dict[str, list[str]]:
        """Map output features to inputs which they depend on.

        This covers the base case where output columns match input
        columns exactly, transformers which break this pattern will
        need to overload this method.

        Returns
        -------
        dict[str, list[str]]:
            dict mapping output features to input features which they depend on

        Examples
        --------
        ```pycon
        >>> from pprint import pprint
        >>> transformer = DatetimeInfoExtractor(
        ...     columns=["a", "b"],
        ...     include=["timeofday", "timeofmonth"],
        ... )

        >>> pprint(transformer.get_features_out_lineage())
        {'a_timeofday': ['a'],
         'a_timeofmonth': ['a'],
         'b_timeofday': ['b'],
         'b_timeofmonth': ['b']}

        ```

        """
        return {
            col + "_" + include_option: [col]
            for col in self.columns
            for include_option in self.include
        }

    def select(self, features: list[str]) -> Self:
        """Edit transformer to just create selected features.

        Returns
        -------
        Self:
            self, edited in place

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeInfoExtractor(
        ...     columns=["a", "b"],
        ...     include=["timeofday", "timeofmonth"],
        ... )
        >>> transformer
        DatetimeInfoExtractor(columns=['a', 'b'], datetime_mappings={},
                              include=['timeofday', 'timeofmonth'])

        >>> transformer.select(["a_timeofday"])
        DatetimeInfoExtractor(columns=['a'], datetime_mappings={},
                              include=['timeofday'])

        ```

        """
        lineage = self.get_features_out_lineage()
        selected_features = [feature for feature in features if feature in lineage]

        # outputs are the cross product of columns and include options, so
        # selecting (e.g.) a_hour and b_day keeps both columns and both options
        self.columns = [
            col
            for col in self.columns
            if any(lineage[feature] == [col] for feature in selected_features)
        ]
        self.include = [
            include_option
            for include_option in self.include
            if any(
                f"{col}_{include_option}" in selected_features for col in self.columns
            )
        ]

        self.datetime_mappings = {
            key: value
            for key, value in self.datetime_mappings.items()
            if key in self.include
        }

        return self

    def _check_provided_mappings(
        self,
        datetime_mappings: dict[DatetimeInfoOptionStr, dict[int, str]] | None,
    ) -> None:
        """Process user provided mappings.

        Sets datetime_mappings attribute, then validates against RANGE_TO_MAP.

        Raises
        ------
        ValueError
            Keys in datetime mapping do not match values in include

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeInfoExtractor(
        ...     columns="a",
        ...     include="timeofday",
        ... )

        >>> transformer._check_provided_mappings(
        ...     {
        ...         "timeofday": {
        ...             **{i: "start" for i in range(0, 12)},
        ...             **{i: "end" for i in range(12, 24)},
        ...         }
        ...     }
        ... )

        ```

        """
        if datetime_mappings:
            for key in datetime_mappings:
                if key not in self.include:
                    msg = f"{self.classname()}: keys in datetime_mappings should be in include"  # noqa: E501
                    raise ValueError(msg)

                # check provided mappings fit required format
                if set(datetime_mappings[key].keys()) != self.RANGE_TO_MAP[key]:
                    msg = f"{self.classname()}: {key} mapping dictionary should contain mapping for all values between {min(self.RANGE_TO_MAP[key])}-{max(self.RANGE_TO_MAP[key])}. {self.RANGE_TO_MAP[key] - set(datetime_mappings[key].keys())} are missing"  # noqa: E501
                    raise ValueError(msg)

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list[nw.Expr]: transform expressions for class

        """
        return extract_datetime_info(
            columns=self.columns,
            datetime_mappings=self.datetime_mappings,
            include=self.include,
        )

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Transform - Extracts new features from datetime variables.

        Parameters
        ----------
        X : DataFrame
            Data with columns to extract info from.

        Returns
        -------
        X : DataFrame
            Transformed input X with added columns of extracted information.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = DatetimeInfoExtractor(
        ...     columns="a",
        ...     include="timeofmonth",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [datetime.datetime(1993, 9, 27), datetime.datetime(2005, 10, 7)],
        ...         "b": [datetime.datetime(1991, 5, 22), datetime.datetime(2001, 12, 10)],
        ...     },
        ... )

        >>> transformer.transform(test_df)
        shape: (2, 3)
        ┌─────────────────────┬─────────────────────┬───────────────┐
        │ a                   ┆ b                   ┆ a_timeofmonth │
        │ ---                 ┆ ---                 ┆ ---           │
        │ datetime[μs]        ┆ datetime[μs]        ┆ enum          │
        ╞═════════════════════╪═════════════════════╪═══════════════╡
        │ 1993-09-27 00:00:00 ┆ 1991-05-22 00:00:00 ┆ end           │
        │ 2005-10-07 00:00:00 ┆ 2001-12-10 00:00:00 ┆ start         │
        └─────────────────────┴─────────────────────┴───────────────┘

        ```

        """  # noqa: E501
        X = super().transform(X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = (
            X.with_columns(
                *transform_exprs,
            )
            if transform_exprs
            else X
        )

        return _return_narwhals_or_native_dataframe(X, self.return_native)


@register
class DatetimeComponentExtractor(BaseDatetimeTransformer):
    """Transformer to extract numeric datetime components.

    Attributes
    ----------
    columns : list of str
        List of columns for processing.
    include : list of str
        Which numeric datetime components to extract.
    polars_compatible : bool
        Indicates whether transformer has been converted to
        polars/pandas agnostic framework.
    lazyframe_compatible : bool
        Class attribute, indicates whether transformer works with
        lazyframes.
    jsonable : bool
        Indicates if transformer supports to/from_json methods.
    FITS : bool
        Indicates whether transform requires fit to be run first.

    Examples
    --------
    ```pycon
    >>> transformer = DatetimeComponentExtractor(
    ...     columns="a",
    ...     include=["hour", "day"],
    ... )
    >>> transformer
    DatetimeComponentExtractor(columns=['a'], include=['hour', 'day'])

    # transformer can also be dumped to json and reinitialised
    >>> json_dump = transformer.to_json()
    >>> json_dump  # doctest: +NORMALIZE_WHITESPACE
    {'tubular_version': ...,
     'classname': 'DatetimeComponentExtractor',
     'init': {'columns': ['a'],
     'copy': False,
     'verbose': False,
     'return_native': True,
     'new_column_name': 'dummy',
     'include': ['hour', 'day']},
     'fit': {'is_fitted_': True}}

    >>> DatetimeComponentExtractor.from_json(json_dump)
    DatetimeComponentExtractor(columns=['a'], include=['hour', 'day'])

    ```

    """

    INCLUDE_OPTIONS: ClassVar[list[str]] = ["hour", "day", "month", "year"]

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: str | list[str],
        include: DatetimeComponentOptionList | DatetimeComponentOptionStr,
        **kwargs: str | bool,
    ) -> None:
        """Initialize the DatetimeComponentExtractor.

        Parameters
        ----------
        columns : str or list of str
            Datetime columns to extract information from.
        include : str or list of str
            Which numeric datetime components to extract.
        **kwargs
            Arbitrary keyword arguments passed onto BaseTransformer.init
            method.

        """
        if isinstance(include, str):
            include = [include]

        if "new_column_name" in kwargs:
            msg = (
                f"{self.classname()}: new_column_name arg is unused by this transformer"
            )
            warnings.warn(msg, stacklevel=2)
            kwargs.pop("new_column_name", None)

        super().__init__(
            columns=columns,
            new_column_name="dummy",
            **kwargs,
        )

        self.include = include
        self.is_fitted_ = True  # Does not fit

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list of str
            List of features modified/created by the transformer.

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeComponentExtractor(
        ...     columns=["a", "b"],
        ...     include=["hour", "day"],
        ... )

        >>> transformer.get_feature_names_out()
        ['a_hour', 'a_day', 'b_hour', 'b_day']

        ```

        """
        return [
            col + "_" + include_option
            for col in self.columns
            for include_option in self.include
        ]

    def get_features_out_lineage(self) -> dict[str, list[str]]:
        """Map output features to inputs which they depend on.

        This covers the base case where output columns match input
        columns exactly, transformers which break this pattern will
        need to overload this method.

        Returns
        -------
        dict[str, list[str]]:
            dict mapping output features to input features which they depend on

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeComponentExtractor(
        ...     columns=["a", "b"],
        ...     include=["hour", "day"],
        ... )

        >>> transformer.get_features_out_lineage()
        {'a_hour': ['a'], 'a_day': ['a'], 'b_hour': ['b'], 'b_day': ['b']}

        ```

        """
        return {
            col + "_" + include_option: [col]
            for col in self.columns
            for include_option in self.include
        }

    def select(self, features: list[str]) -> Self:
        """Edit transformer to just create selected features.

        Returns
        -------
        Self:
            self, edited in place

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeComponentExtractor(
        ...     columns=["a", "b"],
        ...     include=["hour", "day"],
        ... )
        >>> transformer
        DatetimeComponentExtractor(columns=['a', 'b'], include=['hour', 'day'])

        >>> transformer.select(["a_hour"])
        DatetimeComponentExtractor(columns=['a'], include=['hour'])

        ```

        """
        lineage = self.get_features_out_lineage()
        selected_features = [feature for feature in features if feature in lineage]

        # outputs are the cross product of columns and include options, so
        # selecting (e.g.) a_hour and b_day keeps both columns and both options
        self.columns = [
            col
            for col in self.columns
            if any(lineage[feature] == [col] for feature in selected_features)
        ]
        self.include = [
            include_option
            for include_option in self.include
            if any(
                f"{col}_{include_option}" in selected_features for col in self.columns
            )
        ]

        return self

    def to_json(self) -> dict[str, Any]:
        """Convert transformer to JSON format.

        Returns
        -------
        dict of {str: Any}
            JSON representation of the transformer.

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeComponentExtractor(
        ...     columns="a",
        ...     include=["hour", "day"],
        ... )

        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': '...',
         'classname': 'DatetimeComponentExtractor',
         'init': {'columns': ['a'],
         'copy': False,
         'verbose': False,
         'return_native': True,
         'new_column_name': 'dummy',
         'include': ['hour', 'day']},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()
        json_dict["init"]["include"] = self.include
        return json_dict

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return extract_datetime_components(columns=self.columns, include=self.include)

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Transform - extracts numeric datetime components.

        Parameters
        ----------
        X : DataFrame
            Data with columns to extract info from.

        Returns
        -------
        X : DataFrame
            Transformed input `X` with added columns of extracted
            information.


        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = DatetimeComponentExtractor(
        ...     columns="a",
        ...     include=["hour", "day"],
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [
        ...             datetime.datetime(1993, 9, 27, 14, 30),
        ...             datetime.datetime(2005, 10, 7, 9, 45),
        ...         ],
        ...         "b": [
        ...             datetime.datetime(1991, 5, 22, 18, 0),
        ...             datetime.datetime(2001, 12, 10, 23, 59),
        ...         ],
        ...     },
        ... )

        >>> transformer.transform(test_df)
        shape: (2, 4)
        ┌─────────────────────┬─────────────────────┬────────┬───────┐
        │ a                   ┆ b                   ┆ a_hour ┆ a_day │
        │ ---                 ┆ ---                 ┆ ---    ┆ ---   │
        │ datetime[μs]        ┆ datetime[μs]        ┆ f32    ┆ f32   │
        ╞═════════════════════╪═════════════════════╪════════╪═══════╡
        │ 1993-09-27 14:30:00 ┆ 1991-05-22 18:00:00 ┆ 14.0   ┆ 27.0  │
        │ 2005-10-07 09:45:00 ┆ 2001-12-10 23:59:00 ┆ 9.0    ┆ 7.0   │
        └─────────────────────┴─────────────────────┴────────┴───────┘

        ```

        """
        X = super().transform(X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = (
            X.with_columns(
                *transform_exprs,
            )
            if transform_exprs
            else X
        )

        return _return_narwhals_or_native_dataframe(X, self.return_native)


@register
class DatetimeSinusoidCalculator(BaseDatetimeTransformer):
    """Calculate the sine or cosine of a datetime column in a given unit (e.g hour).

    Includes the option to scale period of the sine or cosine to match
    the natural period of the unit (e.g. 24).

    Attributes
    ----------
    columns : str or list of str
        Columns to take the sine or cosine of.
    method : str or list of str
        The function to be calculated; either 'sin', 'cos' or a list
        containing both.
    units : str or dict of {str: str}
        Which time unit the calculation is to be carried out on. Will
        take any of 'year', 'month', 'day', 'hour', 'minute', 'second',
        'microsecond'. Can be a string or a dict containing key-value
        pairs of column name and units to be used for that column.
    period : str, float or dict of {str: str}, default=2*np.pi
        The period of the output in the units specified above. Can be a
        string or a dict containing key-value pairs of column name and
        period to be used for that column.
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
    >>> DatetimeSinusoidCalculator(
    ...     columns="a",
    ...     method="sin",
    ...     units="month",
    ... )
    DatetimeSinusoidCalculator(columns=['a'], method=['sin'], units='month')

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: str | list[str],
        method: MethodOptionStr | MethodOptionList,
        units: DatetimeSinusoidUnitsOptionStr
        | dict[str, DatetimeSinusoidUnitsOptionStr],
        period: NumberNotBool | dict[str, NumberNotBool] = 2 * np.pi,
        **kwargs: bool | str,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : str or list of str
            Columns to take the sine or cosine of. Must be a
            datetime[64] column.
        method : str or list of str
            Argument to specify which function is to be calculated.
            Accepted values are 'sin', 'cos' or a list containing both.
        units : str or dict of {str: str}
            Which time unit the calculation is to be carried out on.
            Accepted values are 'year', 'month', 'day', 'hour',
            'minute', 'second', 'microsecond'.  Can be a string or a
            dict containing key-value pairs of column name and units to
            be used for that column.
        period : int, float or dict of {str: int or float}, default=2*np.pi
            The period of the output in the units specified above. To
            leave the period of the sinusoid output as 2 pi, specify
            2*np.pi (or leave as default). Can be a number or a dict
            containing key-value pairs of column name and period to be
            used for that column.
        **kwargs
            Arguments for base classes, e.g. verbose.

        Raises
        ------
        ValueError
            If keys in provided `units` or `period` dictionary do not
            match provided columns.

        """
        if "new_column_name" in kwargs:
            msg = (
                f"{self.classname()}: new_column_name arg is unused by this transformer"
            )
            warnings.warn(msg, stacklevel=2)
            kwargs.pop("new_column_name", None)

        super().__init__(
            columns=columns,
            new_column_name="dummy",
            **kwargs,
        )

        method_list = [method] if isinstance(method, str) else method

        self.method = method_list
        self.units = units
        self.period = period

        if isinstance(units, dict) and sorted(units.keys()) != sorted(self.columns):
            msg = (
                f"{self.classname()}: unit dictionary keys must be the same as columns "
                f"but got {set(units.keys())}"
            )
            raise ValueError(msg)

        if isinstance(period, dict) and sorted(period.keys()) != sorted(self.columns):
            msg = (
                f"{self.classname()}: period dictionary keys must be the same as "
                f"columns but got {set(period.keys())}"
            )
            raise ValueError(msg)

        self.units_dict = {
            column: self.units
            if not isinstance(self.units, dict)
            else self.units[column]
            for column in self.columns
        }
        self.period_dict = {
            column: self.period
            if not isinstance(self.period, dict)
            else self.period[column]
            for column in self.columns
        }
        self.is_fitted_ = True  # Does not fit

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list of str
            List of features modified/created by the transformer.

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeSinusoidCalculator(
        ...     columns="a",
        ...     method="sin",
        ...     units="month",
        ... )

        >>> transformer.get_feature_names_out()
        ['sin_month_a']

        ```

        """
        return [
            self._get_output_name(method, column)
            for column in self.columns
            for method in self.method
        ]

    def _get_output_name(self, method: str, column: str) -> str:
        """Get name of output feature for a method/column combination.

        Returns
        -------
        str:
            name of output feature

        """
        return get_datetime_sinusoid_transformed_col_name(
            method=method,
            unit=self.units_dict[column],
            column=column,
        )

    def get_features_out_lineage(self) -> dict[str, list[str]]:
        """Map output features to inputs which they depend on.

        This covers the base case where output columns match input
        columns exactly, transformers which break this pattern will
        need to overload this method.

        Returns
        -------
        dict[str, list[str]]:
            dict mapping output features to input features which they depend on

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeSinusoidCalculator(
        ...     columns="a",
        ...     method="sin",
        ...     units="month",
        ... )

        >>> transformer.get_features_out_lineage()
        {'sin_month_a': ['a']}

        ```

        """
        return {
            self._get_output_name(method, column): [column]
            for column in self.columns
            for method in self.method
        }

    def select(self, features: list[str]) -> Self:
        """Edit transformer to just create selected features.

        Returns
        -------
        Self:
            self, edited in place

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeSinusoidCalculator(
        ...     columns="a",
        ...     method="sin",
        ...     units="month",
        ... )
        >>> transformer
        DatetimeSinusoidCalculator(columns=['a'], method=['sin'], units='month')

        >>> transformer.select(["sin_month_a"])
        DatetimeSinusoidCalculator(columns=['a'], method=['sin'], units='month')

        ```

        """
        lineage = self.get_features_out_lineage()
        selected_features = [feature for feature in features if feature in lineage]

        # outputs are the cross product of columns and methods
        self.columns = [
            col
            for col in self.columns
            if any(lineage[feature] == [col] for feature in selected_features)
        ]
        self.method = [
            method
            for method in self.method
            if any(
                self._get_output_name(method, col) in selected_features
                for col in self.columns
            )
        ]

        return self

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict of {str: dict of {str: Any}}:
            Jsonified transformer. Nested dict containing levels for
            attributes set at init and fit.

        Examples
        --------
        ```pycon
        >>> transformer = DatetimeSinusoidCalculator(
        ...     columns="a",
        ...     method="sin",
        ...     units="month",
        ... )
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'DatetimeSinusoidCalculator',
         'init': {'columns': ['a'],
         'copy': False,
         'verbose': False,
         'return_native': True,
         'new_column_name': 'dummy',
         'method': ['sin'],
         'units': 'month',
         'period': 6.283185307179586},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "method": self.method,
                "units": self.units,
                "period": self.period,
            }
        )

        return json_dict

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return extract_datetime_sinusoid_components(
            columns=self.columns,
            period_dict=self.period_dict,
            units_dict=self.units_dict,
            method=self.method,
        )

    @beartype
    def transform(
        self,
        X: DataFrame,
        return_native_override: bool | None = None,
    ) -> DataFrame:
        """Create column containing sine or cosine of a datetime column.

        Which function is used is stored in the self.method attribute.

        Parameters
        ----------
        X : pd/pl/nw.DataFrame
            Data to transform.
        return_native_override : bool, optional
            Option to override return_native attr in transformer, useful
            when calling parent methods.

        Returns
        -------
        X : pd/pl/nw.DataFrame
            Input `X` with additional columns added, these are named
            "<method>_<unit>_<original_column>".

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> import datetime

        >>> transformer = DatetimeSinusoidCalculator(
        ...     columns="a",
        ...     method="sin",
        ...     units="month",
        ... )

        >>> test_df = pl.DataFrame(
        ...     {
        ...         "a": [datetime.datetime(1993, 9, 27),
        ...               datetime.datetime(2005, 10, 7)],
        ...         "b": [datetime.datetime(1991, 5, 22),
        ...               datetime.datetime(2001, 12, 10)],
        ...     },
        ... )

        >>> transformer.transform(test_df)
        shape: (2, 3)
        ┌─────────────────────┬─────────────────────┬─────────────┐
        │ a                   ┆ b                   ┆ sin_month_a │
        │ ---                 ┆ ---                 ┆ ---         │
        │ datetime[μs]        ┆ datetime[μs]        ┆ f64         │
        ╞═════════════════════╪═════════════════════╪═════════════╡
        │ 1993-09-27 00:00:00 ┆ 1991-05-22 00:00:00 ┆ 0.412118    │
        │ 2005-10-07 00:00:00 ┆ 2001-12-10 00:00:00 ┆ -0.544021   │
        └─────────────────────┴─────────────────────┴─────────────┘

        ```

        """
        X = _convert_dataframe_to_narwhals(X)
        return_native = self._process_return_native(return_native_override)

        X = super().transform(X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*transform_exprs) if transform_exprs else X

        return _return_narwhals_or_native_dataframe(X, return_native)
