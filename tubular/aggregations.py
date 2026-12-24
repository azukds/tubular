"""Contains transformers for performing data aggregations."""

from typing import Any, Self

import narwhals as nw
from beartype import beartype

from tubular._utils import (
    _convert_dataframe_to_narwhals,
    _return_narwhals_or_native_dataframe,
    block_from_json,
)
from tubular.base import BaseTransformer, register
from tubular.functions.aggregations import (
    ListOfColumnsOverRowAggregations,
    ListOfRowsOverColumnsAggregations,
    aggregate_over_columns,
    aggregate_over_rows,
)
from tubular.types import DataFrame, ListOfStrs, NumericTypes


@register
class BaseAggregationTransformer(BaseTransformer):
    """Base class for aggregation transformers.

    This class provides the foundation for aggregation-based transformations,
    handling common setup tasks such as validating aggregation methods and
    managing column specifications.

    Attributes:
    ----------
    columns : Union[str, list[str]]
        Columns to apply the transformations to.

    aggregations : list[str]
        Aggregation methods to apply.

    verbose : bool
        Indicator for verbose output.

    built_from_json: bool
        indicates if transformer was reconstructed from json,
        which limits it's supported functionality to .transform

    polars_compatible: bool
        Indicates if transformer will work with polars frames

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Example:
    -------
    ```pycon
    >>> BaseAggregationTransformer(
    ...     columns="a",
    ...     aggregations=["min", "max"],
    ... )
    BaseAggregationTransformer(aggregations=['min', 'max'], columns=['a'])

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: str | ListOfStrs,
        aggregations: (
            ListOfColumnsOverRowAggregations | ListOfRowsOverColumnsAggregations
        ),
        **kwargs: bool,
    ) -> None:
        """Initialise class.

        Parameters
        ----------
        columns : list[str]
            List of column names to apply the aggregation transformations to.
        aggregations : list[str]
            List of aggregation methods to apply. Valid methods include 'min', 'max',
            'mean', 'median', and 'count'.
        kwargs: bool
            parameters for base class, e.g. verbose

        """
        super().__init__(columns=columns, **kwargs)

        self.aggregations = aggregations
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, Any]:
        """Dump transformer to json dict.

        Returns:
        -------
        dict[str, Any]:
            jsonified transformer. Nested dict containing levels for attributes
            set at init and fit.

        Example:
        -------
        ```pycon
        >>> from pprint import pprint
        >>> baseAggregationTransformer = BaseAggregationTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ... )
        >>> pprint(baseAggregationTransformer.to_json())
        {'classname': 'BaseAggregationTransformer',
         'fit': {'is_fitted_': True},
         'init': {'aggregations': ['min', 'max'],
                  'columns': ['a'],
                  'copy': False,
                  'return_native': True,
                  'verbose': False},
         'tubular_version': ...}

        ```

        """
        json_dict = super().to_json()
        json_dict["init"].update({"aggregations": self.aggregations})
        return json_dict

    @beartype
    def transform(
        self,
        X: DataFrame,
        return_native_override: bool | None = None,
    ) -> DataFrame:
        """Perform pre-transform safety checks.

        Parameters
        ----------
        X : DataFrame
            DataFrame to transform by aggregating specified columns.
        return_native_override: bool, optional
            Option to override return_native attr in transformer,
            useful when calling parent methods.

        Returns
        -------
        DataFrame
            Checked dataframe to transform.

        Raises
        ------
        TypeError
            If columns are not numeric or boolean.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = BaseAggregationTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ... )

        >>> test_df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})

        >>> # base transformers have no effect on data
        >>> transformer.transform(test_df)
        shape: (2, 2)
        ┌─────┬─────┐
        │ a   ┆ b   │
        │ --- ┆ --- │
        │ i64 ┆ i64 │
        ╞═════╪═════╡
        │ 1   ┆ 3   │
        │ 2   ┆ 4   │
        └─────┴─────┘

        ```

        """
        return_native = self._process_return_native(return_native_override)

        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(X, return_native_override=False)

        schema = X.collect_schema()

        non_numerical_columns = set()
        for col in self.columns:
            dtype = schema[col]
            if dtype != nw.Boolean and dtype not in NumericTypes:
                non_numerical_columns.add(col)

        # convert to list and sort for consistency in return
        non_numerical_columns = list(non_numerical_columns)
        non_numerical_columns.sort()
        if len(non_numerical_columns) != 0:
            msg = (
                f"{self.classname()}: attempting to call transformer on non-numeric "
                f"columns {non_numerical_columns}, which is not supported"
            )
            raise TypeError(msg)

        return _return_narwhals_or_native_dataframe(X, return_native=return_native)


@register
class AggregateRowsOverColumnTransformer(BaseAggregationTransformer):
    """Aggregation transformer.

    Aggregate rows over specified columns,
    where rows are grouped by provided key column.

    Attributes:
    ----------
    columns : Union[str, list[str]]
        List of column names to apply the aggregation transformations to.

    aggregations : list[str]
        List of aggregation methods to apply.

    key : str
        Column name to group by for aggregation.

    built_from_json: bool
        indicates if transformer was reconstructed from json,
        which limits it's supported functionality to .transform

    polars_compatible: bool
        Indicates if transformer will work with polars frames

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Example:
    -------
    ```pycon
    >>> AggregateRowsOverColumnTransformer(
    ...     columns="a",
    ...     aggregations=["min", "max"],
    ...     key="b",
    ... )
    AggregateRowsOverColumnTransformer(aggregations=['min', 'max'], columns=['a'],
                                       key='b')

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: str | ListOfStrs,
        aggregations: ListOfRowsOverColumnsAggregations,
        key: str,
        **kwargs: bool,
    ) -> None:
        """Initialise class.

        Parameters
        ----------
        columns : Union[str, list[str]]
            List of column names to apply the aggregation transformations to.

        aggregations : list[str]
            List of aggregation methods to apply.

        key : str
            Column name to group by for aggregation.

        kwargs: bool
            parameters for base class, e.g. verbose

        """
        super().__init__(
            columns=columns,
            aggregations=aggregations,
            **kwargs,
        )
        self.key = key
        self.is_fitted_ = True  # Does not fit

    @block_from_json
    def to_json(self) -> dict[str, Any]:
        """Dump transformer to json dict.

        Returns:
        -------
        dict[str, Any]:
            jsonified transformer. Nested dict containing levels for attributes
            set at init and fit.


        Example:
        -------
        ```pycon
        >>> transformer = AggregateRowsOverColumnTransformer(
        ...     columns="a",
        ...     key="c",
        ...     aggregations=["min", "max"],
        ... )
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'AggregateRowsOverColumnTransformer',
         'init': {'columns': ['a'],
         'copy': False,
         'verbose': False,
         'return_native': True,
         'aggregations': ['min', 'max'],
         'key': 'c'},
         'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()
        json_dict["init"].update({"key": self.key})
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
        >>> transformer = AggregateRowsOverColumnTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ...     key="b",
        ... )

        >>> transformer.get_feature_names_out()
        ['a_min', 'a_max']

        ```

        """
        return [f"{col}_{agg}" for col in self.columns for agg in self.aggregations]

    def get_features_out_lineage(self) -> dict[str, list[str]]:
        """Map output features to inputs which they depend on.

        Returns
        -------
        dict[str, list[str]]:
            dict mapping output features to input features which they depend on

        Examples
        --------
        ```pycon
        >>> transformer = AggregateRowsOverColumnTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ...     key="b",
        ... )

        >>> transformer.get_features_out_lineage()
        {'a_min': ['a', 'b'], 'a_max': ['a', 'b']}

        ```

        """
        # each output is aggregated over groups defined by key, so depends on it too
        return {
            col + "_" + agg: list(dict.fromkeys([col, self.key]))
            for col in self.columns
            for agg in self.aggregations
        }

    def select(self, features: list[str]) -> Self:
        """Edit transformer to just create selected features.

        Outputs are the cross product of columns and aggregations, so selecting
        (e.g.) a_min and b_max keeps both columns and both aggregations. The transformer
        may therefore still create extra features beyond those selected.

        Returns
        -------
        Self:
            self, edited in place

        Examples
        --------
        ```pycon
        >>> transformer = AggregateRowsOverColumnTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ...     key="b",
        ... )
        >>> transformer
        AggregateRowsOverColumnTransformer(aggregations=['min', 'max'], columns=['a'],
                                           key='b')

        >>> transformer.select(["a_min"])
        AggregateRowsOverColumnTransformer(aggregations=['min'], columns=['a'], key='b')

        ```

        """
        lineage = self.get_features_out_lineage()
        selected_features = [feature for feature in features if feature in lineage]

        # outputs are the cross product of columns and aggregations, so selecting
        # (e.g.) a_min and b_max keeps both columns and both aggregations.
        # lineage also contains key, which is not itself an aggregated column
        # (unless also in columns), so match on output names rather than lineage
        self.columns = [
            col
            for col in self.columns
            if any(f"{col}_{agg}" in selected_features for agg in self.aggregations)
        ]
        self.aggregations = [
            agg
            for agg in self.aggregations
            if any(f"{col}_{agg}" in selected_features for col in self.columns)
        ]

        return self

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list[nw.Expr]: transform expressions for class

        """
        return aggregate_over_rows(
            columns=self.columns, key=self.key, aggregations=self.aggregations
        )

    @beartype
    def transform(
        self,
        X: DataFrame,
    ) -> DataFrame:
        """Transform the dataframe by aggregating rows over specified columns.

        Parameters
        ----------
        X : DataFrame
            DataFrame to transform by aggregating specified columns.

        Returns
        -------
            DataFrame
                Transformed DataFrame with aggregated columns.

        Raises
        ------
        ValueError
            If the key column is not found in the DataFrame.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = AggregateRowsOverColumnTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ...     key="b",
        ... )

        >>> test_df = pl.DataFrame({"a": [1, 2, 3], "b": [1, 1, 2], "c": [1, 2, 3]})

        >>> transformer.transform(test_df)
        shape: (3, 5)
        ┌─────┬─────┬─────┬───────┬───────┐
        │ a   ┆ b   ┆ c   ┆ a_min ┆ a_max │
        │ --- ┆ --- ┆ --- ┆ ---   ┆ ---   │
        │ i64 ┆ i64 ┆ i64 ┆ i64   ┆ i64   │
        ╞═════╪═════╪═════╪═══════╪═══════╡
        │ 1   ┆ 1   ┆ 1   ┆ 1     ┆ 2     │
        │ 2   ┆ 1   ┆ 2   ┆ 1     ┆ 2     │
        │ 3   ┆ 2   ┆ 3   ┆ 3     ┆ 3     │
        └─────┴─────┴─────┴───────┴───────┘

        ```

        """
        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(X, return_native_override=False)

        if self.key not in X.collect_schema().names():
            msg = f"{self.classname()}: key '{self.key}' not found in dataframe columns"
            raise ValueError(msg)

        self.transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*self.transform_exprs) if self.transform_exprs else X

        return _return_narwhals_or_native_dataframe(X, self.return_native)


@register
class AggregateColumnsOverRowTransformer(BaseAggregationTransformer):
    """Aggregate provided columns over each row.

    This transformer aggregates data within specified columns.

    Attributes:
    ----------
    columns : Union[str,list[str]]
        List of column names to apply the aggregation transformations to.

    aggregations : list[str]
        List of aggregation methods to apply.

    bool_columns : list of str
        Subset of `columns` that are boolean.

    built_from_json: bool
        indicates if transformer was reconstructed from json,
        which limits it's supported functionality to .transform

    polars_compatible: bool
        Indicates if transformer will work with polars frames

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Example:
    -------
    ```pycon
    >>> AggregateColumnsOverRowTransformer(
    ...     columns=["a", "b"],
    ...     aggregations=["min", "max"],
    ... )
    AggregateColumnsOverRowTransformer(aggregations=['min', 'max'], bool_columns=[],
                                       columns=['a', 'b'])

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    FITS = False

    jsonable = True

    @beartype
    def __init__(
        self,
        columns: str | ListOfStrs,
        aggregations: ListOfColumnsOverRowAggregations,
        bool_columns: ListOfStrs | None = None,
        **kwargs: bool,
    ) -> None:
        """Initialise class.

        Parameters
        ----------
        columns : str or list of str
            List of column names to apply the aggregation
            transformations to. Assumed to be numeric unless included in
            `bool_columns`.

        aggregations : list[str]
            List of aggregation methods to apply.

        bool_columns : list of str, optional
            Subset of `columns` that are boolean.

        kwargs: bool
            parameters for base class, e.g. verbose

        """
        super().__init__(
            columns=columns,
            aggregations=aggregations,
            **kwargs,
        )
        self.is_fitted_ = True  # Does not fit
        self.bool_columns = bool_columns if bool_columns is not None else []

    @block_from_json
    def to_json(self) -> dict[str, Any]:
        """Dump transformer to json dict.

        Returns:
        -------
        dict[str, Any]:
            jsonified transformer. Nested dict containing levels for attributes
            set at init and fit.


        Example:
        -------
        ```pycon
        >>> transformer = AggregateColumnsOverRowTransformer(
        ...     columns="a",
        ...     aggregations=["min", "max"],
        ... )
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
            'classname': 'AggregateColumnsOverRowTransformer',
            'init': {'columns': ['a'],
            'copy': False,
            'verbose': False,
            'return_native': True,
            'aggregations': ['min', 'max'],
            'bool_columns': []},
            'fit': {'is_fitted_': True}}

        ```

        """
        json_dict = super().to_json()
        json_dict["init"].update({"bool_columns": self.bool_columns})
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
        >>> transformer = AggregateColumnsOverRowTransformer(
        ...     columns=["a", "b"],
        ...     aggregations=["min", "max"],
        ... )

        >>> transformer.get_feature_names_out()
        ['a_b_min', 'a_b_max']

        ```

        """
        return ["_".join(self.columns) + "_" + agg for agg in self.aggregations]

    def get_features_out_lineage(self) -> dict[str, list[str]]:
        """Map output features to inputs which they depend on.

        Returns
        -------
        dict[str, list[str]]:
            dict mapping output features to input features which they depend on

        Examples
        --------
        ```pycon
        >>> transformer = AggregateColumnsOverRowTransformer(
        ...     columns=["a", "b"],
        ...     aggregations=["min", "max"],
        ... )

        >>> transformer.get_features_out_lineage()
        {'a_b_min': ['a', 'b'], 'a_b_max': ['a', 'b']}

        ```

        """
        return {
            "_".join(self.columns) + "_" + agg: list(self.columns)
            for agg in self.aggregations
        }

    def select(self, features: list[str]) -> Self:
        """Edit transformer to just create selected features.

        Parameters
        ----------
        features:
            list of features to select down to

        Returns
        -------
        self

        Examples
        --------
        ```pycon
        >>> transformer = AggregateColumnsOverRowTransformer(
        ...     columns=["a", "b"],
        ...     aggregations=["min", "max"],
        ... )
        >>> transformer
        AggregateColumnsOverRowTransformer(aggregations=['min', 'max'], bool_columns=[],
                                           columns=['a', 'b'])

        >>> transformer.select(["a_b_max"])
        AggregateColumnsOverRowTransformer(aggregations=['max'], bool_columns=[],
                                           columns=['a', 'b'])

        ```

        """
        lineage = self.get_features_out_lineage()

        # columns are combined into a single output per aggregation, so are kept
        # or dropped together
        self.aggregations = [
            agg
            for agg in self.aggregations
            if "_".join(self.columns) + "_" + agg in lineage
            and "_".join(self.columns) + "_" + agg in features
        ]
        if not self.aggregations:
            self.columns = []

        return self

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list[nw.Expr]: transform expressions for class

        """
        return aggregate_over_columns(
            columns=self.columns,
            aggregations=self.aggregations,
            bool_columns=self.bool_columns,
        )

    @beartype
    def transform(
        self,
        X: DataFrame,
    ) -> DataFrame:
        """Transform the dataframe by aggregating provided columns over each row.

        Parameters
        ----------
        X : DataFrame
            DataFrame to transform by aggregating provided columns over each row

        Returns
        -------
        DataFrame
            Transformed DataFrame with aggregated columns.

        Raises
        ------
        ValueError
            If bool_columns contains non-bool columns or if any bool
            columns aren't in bool_columns.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = AggregateColumnsOverRowTransformer(
        ...     columns=["a", "b"],
        ...     aggregations=["min", "max"],
        ... )

        >>> test_df = pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})

        >>> transformer.transform(test_df)
        shape: (2, 5)
        ┌─────┬─────┬─────┬─────────┬─────────┐
        │ a   ┆ b   ┆ c   ┆ a_b_min ┆ a_b_max │
        │ --- ┆ --- ┆ --- ┆ ---     ┆ ---     │
        │ i64 ┆ i64 ┆ i64 ┆ i64     ┆ i64     │
        ╞═════╪═════╪═════╪═════════╪═════════╡
        │ 1   ┆ 3   ┆ 5   ┆ 1       ┆ 3       │
        │ 2   ┆ 4   ┆ 6   ┆ 2       ┆ 4       │
        └─────┴─────┴─────┴─────────┴─────────┘

        ```

        """
        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(X, return_native_override=False)

        # Check bool columns are correct
        schema = X.collect_schema()
        declared = set(self.bool_columns)
        actual = {col for col in self.columns if schema[col] == nw.Boolean}

        missing = actual - declared  # bool columns not in bool_columns
        incorrect = declared - actual  # non-bool columns in bool_columns

        problems = []
        if missing:
            problems.append(f"add Boolean columns {sorted(missing)}")
        if incorrect:
            problems.append(
                f"remove non-Boolean or unselected columns {sorted(incorrect)}"
            )

        if problems:
            msg = f"{self.classname()}: invalid bool_columns; " + "; ".join(problems)
            raise ValueError(msg)

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*transform_exprs) if transform_exprs else X

        return _return_narwhals_or_native_dataframe(X, self.return_native)
