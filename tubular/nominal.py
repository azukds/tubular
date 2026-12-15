"""Contains transformers that apply encodings to nominal columns."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any, Literal

import narwhals as nw
from beartype import beartype
from typing_extensions import deprecated

from tubular._stats import (
    _get_mean_calculation_expressions,
    _get_median_calculation_expression,
)
from tubular._utils import (
    _collect_frame,
    _collect_series,
    _convert_dataframe_to_narwhals,
    _convert_series_to_narwhals,
    _is_null,
    _return_narwhals_or_native_dataframe,
    _sort_dict,
    _sort_nested_dict,
    block_from_json,
)
from tubular.base import BaseTransformer, register
from tubular.functions.nominal import (
    numerically_encode_columns,
    one_hot_encode_columns,
    rare_encode_categorical_or_enum_columns,
    rare_encode_str_columns,
)
from tubular.mapping import BaseMappingTransformer
from tubular.mixins import WeightColumnMixin
from tubular.types import (
    DataFrame,
    FloatBetweenZeroOne,
    LazyFrame,
    ListOfStrs,
    PositiveInt,
    Series,
)


@register
class BaseGroupRareLevelsTransformer(BaseTransformer, WeightColumnMixin):
    """Base class for transformers that group rare levels of nominal variables.

    Rare levels are defined by a cut off percentage, which can either be
    based on the number of rows or sum of weights. Any levels below this
    cut off value will be grouped into the rare level.

    Attributes
    ----------
    cut_off_percent : dict of {str: float}
        Cut off percentage (either in terms of number of rows or sum of
        weight) for a given nominal level to be considered rare per
        column.
    non_rare_levels : dict of {str: list}
        Created in fit. A dict of non-rare levels (i.e. levels with more
        than `cut_off_percent` weight or rows) per column that is used
        to identify rare levels in transform.
    rare_level_name : str or list of str, default="rare"
        Must be of the same type as `columns`. Label for the new nominal
        level that will be added to group together rare levels (as
        defined by `cut_off_percent`).
    record_rare_levels : bool, default=True
        Should the 'rare' levels that will be grouped together be
        recorded? If not they will be lost after the fit and the only
        information remaining will be the 'non'rare' levels.
    rare_levels_record : dict of {str: list}
        Only created (in fit) if `record_rare_levels` is True. This is
        dict containing a list of levels that were grouped into 'rare'
        for each column the transformer was applied to.
    weights_column : str or None, default=None
        Name of weights columns to use if `cut_off_percent` should be in
        terms of sum of weight not number of rows.
    unseen_levels_to_rare : bool, default=True
        If True, unseen levels in new data will be passed to rare, if
        set to false they will be left unchanged.
    training_data_levels : dict of {str: list} or None
        Dictionary containing the set of values present in the training
        data for each column in self.columns. It will only exist in if
        `unseen_levels_to_rare` is set to False.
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

    jsonable = True

    FITS = True

    # nw dtypes that subclasses can run on, to be set by subclasses
    allowed_types: tuple = ()

    # function used at transform
    transform_function: callable

    @beartype
    def __init__(  # noqa: PLR0917, PLR0913
        self,
        columns: str | ListOfStrs | None = None,
        cut_off_percent: FloatBetweenZeroOne | dict[str, FloatBetweenZeroOne] = 0.01,
        weights_column: str | None = None,
        rare_level_name: str | ListOfStrs = "rare",
        record_rare_levels: bool = True,
        unseen_levels_to_rare: bool = True,
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : str or list of str, optional
            Columns to transform, if the default of None is supplied all
            object and category columns in X are used.
        cut_off_percent : float or dict of {str: float}, default=0.01
            Cut off for the percent of rows or percent of weight for a
            level, levels below this value will be grouped.
            - If float, this cut_off_percent will apply to all
            `columns`.
            - If dict, expects a cut_off_percent per column in
            `columns`.
        weights_column : str, optional
            Name of weights column that should be used so
            `cut_off_percent` applies to sum of weights rather than
            number of rows.
        rare_level_name : str or list of str, default="rare"
            Must be of the same type as `columns`. Label for the new
            'rare' level.
        record_rare_levels : bool, default=True
            If True, an attribute called rare_levels_record will be
            added to the object. This will be a dict of key (column
            name) value (levels from column considered rare according to
            `cut_off_percent`) pairs.
            Care should be taken if working with nominal variables with
            many levels as this could potentially result in many being
            stored in this attribute.
        unseen_levels_to_rare : bool, default=True
            If True, unseen levels in new data will be passed to rare,
            if set to false they will be left unchanged.
        **kwargs
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        Raises
        ------
        ValueError
            If `cut_off_percent` is a dict and the keys don't match
            `columns`.

        """
        super().__init__(columns=columns, **kwargs)

        if isinstance(cut_off_percent, dict):
            # Check that columns in dict match provided columns
            dict_cols = set(cut_off_percent.keys())
            provided_cols = set(self.columns)
            missing = provided_cols - dict_cols
            incorrect = dict_cols - provided_cols

            problems = []
            if missing:
                problems.append(f"missing columns {sorted(missing)}")
            if incorrect:
                problems.append(f"remove unselected columns {sorted(incorrect)}")

            if problems:
                msg = f"{self.classname()}: invalid cut_off_percent; " + "; ".join(
                    problems
                )
                raise ValueError(msg)

            self.cut_off_percent = cut_off_percent
        else:
            self.cut_off_percent = dict.fromkeys(self.columns, cut_off_percent)

        self.weights_column = weights_column

        self.rare_level_name = rare_level_name

        self.record_rare_levels = record_rare_levels

        self.unseen_levels_to_rare = unseen_levels_to_rare

    @block_from_json
    def to_json(self) -> dict[str, dict[str, Any]]:
        """Dump transformer to json dict.

        Returns
        -------
        dict of {str: dict of {str: Any}}:
            Jsonified transformer. Nested dict containing levels for
            attributes set at init and fit.

        """
        self.check_is_fitted(["non_rare_levels"])
        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "cut_off_percent": self.cut_off_percent,
                "weights_column": self.weights_column,
                "rare_level_name": self.rare_level_name,
                "record_rare_levels": self.record_rare_levels,
                "unseen_levels_to_rare": self.unseen_levels_to_rare,
            },
        )
        json_dict["fit"]["non_rare_levels"] = _sort_dict(self.non_rare_levels)
        if not self.unseen_levels_to_rare:
            self.check_is_fitted(["training_data_levels"])
            json_dict["fit"]["training_data_levels"] = _sort_dict(
                self.training_data_levels
            )
        else:
            json_dict["fit"]["training_data_levels"] = None
        if self.record_rare_levels:
            self.check_is_fitted(["rare_levels_record"])
            json_dict["fit"]["rare_levels_record"] = _sort_dict(self.rare_levels_record)

        return json_dict

    # have removed beartype due to compatibility issue between nw.Schema/DType and beartype  # noqa: E501
    def _check_column_types(self, schema) -> None:  # noqa: ANN001
        """Check that transformer being called on only columns of allowed types.

        Parameters
        ----------
        schema : nw.Schema
            Schema of input data.

        Raises
        ------
        TypeError
            If columns are not of the types in self.allowed_types.

        """
        bad_types = {
            col: schema[col]
            for col in self.columns
            if not isinstance(schema[col], self.allowed_types)
        }

        if bad_types:
            allowed = "/".join(t.__name__ for t in self.allowed_types)
            msg = (
                f"{self.classname()}: transformer can only handle {allowed} type "
                f"columns but got columns with types {bad_types}"
            )
            raise TypeError(msg)

    @block_from_json
    @beartype
    def fit(
        self,
        X: DataFrame,
        y: Series | LazyFrame | None = None,
    ) -> BaseGroupRareLevelsTransformer:
        """Record non-rare levels for categorical variables.

        When transform is called, only levels records in non_rare_levels
        during fit will remain unchanged - all other levels will be
        grouped. If record_rare_levels is True then the rare levels will
        also be recorded.

        The label for the rare levels must be of the same type as the
        columns.

        Parameters
        ----------
        X : DataFrame
            Data to identify non-rare levels from.
        y : Series or LazyFrame, optional
            Optional argument only required for the transformer to work
            with sklearn pipelines.

        Returns
        -------
        BaseGroupRareLevelsTransformer
            Fitted class instance.

        """
        X = _convert_dataframe_to_narwhals(X)

        y = _convert_series_to_narwhals(y)

        super().fit(X, y)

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
        non_null_values = [~nw.col(col).is_null() for col in self.columns]
        X = X.filter(valid_weights_filter_expr, *non_null_values)

        schema = X.collect_schema()

        self._check_column_types(schema)

        self.non_rare_levels = {}
        self.rare_levels_record = {}
        present_levels = {}

        total_weight = _collect_frame(X.select(nw.col(weights_column).sum())).item()

        level_weights_expr = nw.col(weights_column) / total_weight

        if not self.unseen_levels_to_rare:
            self.training_data_levels = {}
        else:
            self.training_data_levels = None

        for c in self.columns:
            group = X.group_by(c).agg(nw.col(weights_column).sum())

            non_rare_levels_expr = (
                nw.when(level_weights_expr >= self.cut_off_percent[c])
                .then(nw.col(c))
                .otherwise(None)
                .alias(f"{c}_non_rare_levels")
            )

            results = group.select(non_rare_levels_expr, nw.col(c))

            results = _collect_frame(results).to_dict(as_series=True)

            self.non_rare_levels[c] = sorted(
                val
                for val in results[f"{c}_non_rare_levels"].unique().to_list()
                if not _is_null(val)
            )

            present_levels[c] = sorted(value for value in results[c].unique().to_list())

            if self.record_rare_levels:
                self.rare_levels_record[c] = sorted(
                    set(present_levels[c]).difference(self.non_rare_levels[c]),
                )

                self.rare_levels_record[c] = sorted(
                    self.rare_levels_record[c],
                    key=str,
                )

            if not self.unseen_levels_to_rare:
                self.training_data_levels[c] = present_levels[c]

        self.is_fitted_ = True

        return self

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return self.transform_function(
            cols=self.columns,
            non_rare_levels=self.non_rare_levels,
            unseen_levels_to_rare=self.unseen_levels_to_rare,
            training_data_levels=self.training_data_levels,
            rare_level_name=self.rare_level_name,
        )

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Group rare levels together into a new 'rare' level.

        Parameters
        ----------
        X : DataFrame
            Data with nominal variables to apply rare level grouping to.

        Returns
        -------
        X : DataFrame
            Transformed input `X` with rare levels grouped for into a
            new rare level.

        """
        X = BaseTransformer.transform(self, X, return_native_override=False)
        X = _convert_dataframe_to_narwhals(X)

        self._check_column_types(X.collect_schema())

        self.check_is_fitted(["non_rare_levels"])

        group_exprs = self.get_transform_exprs()

        X = X.with_columns(*group_exprs) if group_exprs else X

        return _return_narwhals_or_native_dataframe(X, self.return_native)


@register
class GroupRareStringLevelsTransformer(BaseGroupRareLevelsTransformer):
    """Group together rare levels of string columns into a new rare level.

    Rare levels are defined by a cut off percentage, which can either be
    based on the number of rows or sum of weights. Any levels below this
    cut off value will be grouped into the rare level.

    Attributes
    ----------
    cut_off_percent : dict of {str: float}
        Cut off percentage (either in terms of number of rows or sum of
        weight) for a given nominal level to be considered rare per
        column.
    non_rare_levels : dict of {str: list}
        Created in fit. A dict of non-rare levels (i.e. levels with more
        than `cut_off_percent` weight or rows) per column that is used
        to identify rare levels in transform.
    rare_level_name : str or list of str, default="rare"
        Must be of the same type as `columns`. Label for the new nominal
        level that will be added to group together rare levels (as
        defined by `cut_off_percent`).
    record_rare_levels : bool, default=True
        Should the 'rare' levels that will be grouped together be
        recorded? If not they will be lost after the fit and the only
        information remaining will be the 'non'rare' levels.
    rare_levels_record : dict of {str: list}
        Only created (in fit) if `record_rare_levels` is True. This is
        dict containing a list of levels that were grouped into 'rare'
        for each column the transformer was applied to.
    weights_column : str or None, default=None
        Name of weights columns to use if `cut_off_percent` should be in
        terms of sum of weight not number of rows.
    unseen_levels_to_rare : bool, default=True
        If True, unseen levels in new data will be passed to rare, if
        set to false they will be left unchanged.
    training_data_levels : dict of {str: list} or None
        Dictionary containing the set of values present in the training
        data for each column in self.columns. It will only exist in if
        `unseen_levels_to_rare` is set to False.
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
    >>> transformer = GroupRareStringLevelsTransformer(
    ...     columns="a",
    ...     cut_off_percent=0.4,
    ...     rare_level_name="rare_level",
    ... )
    >>> transformer
    GroupRareStringLevelsTransformer(columns=['a'], cut_off_percent={'a': 0.4},
                                     rare_level_name='rare_level')

    >>> test_df = pl.DataFrame(
    ...     {"a": ["x", "x", "y"], "b": ["w", "z", "z"]}
    ... )

    >>> _ = transformer.fit(test_df)

    >>> transformer.transform(test_df)
    shape: (3, 2)
    ┌────────────┬─────┐
    │ a          ┆ b   │
    │ ---        ┆ --- │
    │ str        ┆ str │
    ╞════════════╪═════╡
    │ x          ┆ w   │
    │ x          ┆ z   │
    │ rare_level ┆ z   │
    └────────────┴─────┘

    ```

    """

    allowed_types = (nw.String,)

    transform_function = staticmethod(rare_encode_str_columns)


@register
class GroupRareCategoricalLevelsTransformer(BaseGroupRareLevelsTransformer):
    """Group together rare levels of categorical (or enum) columns into new rare level.

    Output columns are cast to Categorical whether the input is
    categorical or enum.

    Rare levels are defined by a cut off percentage, which can either be
    based on the number of rows or sum of weights. Any levels below this
    cut off value will be grouped into the rare level.

    Attributes
    ----------
    cut_off_percent : dict of {str: float}
        Cut off percentage (either in terms of number of rows or sum of
        weight) for a given nominal level to be considered rare per
        column.
    non_rare_levels : dict of {str: list}
        Created in fit. A dict of non-rare levels (i.e. levels with more
        than `cut_off_percent` weight or rows) per column that is used
        to identify rare levels in transform.
    rare_level_name : str or list of str, default="rare"
        Must be of the same type as `columns`. Label for the new nominal
        level that will be added to group together rare levels (as
        defined by `cut_off_percent`).
    record_rare_levels : bool, default=True
        Should the 'rare' levels that will be grouped together be
        recorded? If not they will be lost after the fit and the only
        information remaining will be the 'non'rare' levels.
    rare_levels_record : dict of {str: list}
        Only created (in fit) if `record_rare_levels` is True. This is
        dict containing a list of levels that were grouped into 'rare'
        for each column the transformer was applied to.
    weights_column : str or None, default=None
        Name of weights columns to use if `cut_off_percent` should be in
        terms of sum of weight not number of rows.
    unseen_levels_to_rare : bool, default=True
        If True, unseen levels in new data will be passed to rare, if
        set to false they will be left unchanged.
    training_data_levels : dict of {str: list} or None
        Dictionary containing the set of values present in the training
        data for each column in self.columns. It will only exist in if
        `unseen_levels_to_rare` is set to False.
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
    >>> transformer = GroupRareCategoricalLevelsTransformer(
    ...     columns="a",
    ...     cut_off_percent=0.4,
    ...     rare_level_name="rare_level",
    ... )
    >>> transformer
    GroupRareCategoricalLevelsTransformer(columns=['a'], cut_off_percent={'a': 0.4},
                                          rare_level_name='rare_level')

    >>> test_df = pl.DataFrame(
    ...     {"a": ["x", "x", "y"], "b": ["w", "z", "z"]}
    ... )
    >>> test_df = test_df.with_columns(pl.col("a").cast(pl.Categorical))

    >>> _ = transformer.fit(test_df)

    >>> transformer.transform(test_df)
    shape: (3, 2)
    ┌────────────┬─────┐
    │ a          ┆ b   │
    │ ---        ┆ --- │
    │ cat        ┆ str │
    ╞════════════╪═════╡
    │ x          ┆ w   │
    │ x          ┆ z   │
    │ rare_level ┆ z   │
    └────────────┴─────┘

    ```

    """

    allowed_types = (nw.Categorical, nw.Enum)

    transform_function = staticmethod(rare_encode_categorical_or_enum_columns)


class BaseMeanResponseTransformer(
    BaseTransformer,
    WeightColumnMixin,
    ABC,
):
    """Abstract base class containing logic shared by the mean response encoders.

    Subclasses decide how the response is split into binary responses to encode
    against, by implementing:

    - _setup_fit_levels: set the level-specific attributes needed in fit
    - _get_response_exprs: expressions creating the binary response column(s)
    - get_feature_names_out

    Everything else (prior regularisation, unseen level handling, json, transform)
    is shared.

    Attributes
    ----------
    columns : list of str
        Categorical columns to encode in the input data.
    weights_column : str or None, default=None
        Weights column to use when calculating the mean response.

    prior : int, default = 0
        Regularisation parameter, can be thought of roughly as the
        size a category should be in order for its statistics to be
        considered reliable (hence default value of 0 means no
        regularisation).

    mappings : dict
        Created in fit. A nested Dict of
        {column names : column specific mapping dictionary} pairs.
        Column specific mapping dictionaries contain
        {initial value : mapped value} pairs.

    unseen_levels_encoding_dict: dict
        Dict containing the values (based on chosen unseen_level_handling)
        derived from the encoded columns to use when handling unseen levels
        in data passed to transform method. Note, this attr can be removed one
        the deprecated MeanResponseTransformer class is deleted.

    return_type: Literal['float32', 'float64']
        What type to cast return column as. Defaults to float32.

    built_from_json: bool
        indicates if transformer was reconstructed from json,
        which limits it's supported functionality to .transform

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

    jsonable = True

    lazyframe_compatible = True

    FITS = True

    # unseen level handling is only exposed by MeanResponseTransformer,
    # which overrides this at init
    # Note, this can be removed one the deprecated MeanResponseTransformer
    # class is deleted.
    unseen_level_handling = None

    @beartype
    def __init__(
        self,
        columns: str | list[str] | None = None,
        weights_column: str | None = None,
        prior: PositiveInt = 0,
        return_type: Literal["Float32", "Float64"] = "Float32",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : str or list of str, optional
            Columns to transform, if the default of None is supplied all
            object and category columns in X are used.
        weights_column : str, optional
            Weights column to use when calculating the mean response.

        prior : int, default = 0
            Regularisation parameter, can be thought of roughly as
            the size a category should be in order for its statistics
            to be considered reliable (hence default value of 0
            means no regularisation).

        return_type: Literal['float32', 'float64']
            What type to cast return column as, consider exploring float32
            to save memory. Defaults to float32.

        **kwargs
            Arbitrary bool keyword arguments passed onto
            BaseTransformer.init method.

        """
        self.weights_column = weights_column

        self.prior = prior
        self.return_type = return_type

        BaseTransformer.__init__(self, columns=columns, **kwargs)

    def _get_level_init_params(self) -> dict[str, Any]:  # noqa: PLR6301
        """Get level-specific init params to include in json dump.

        Returns
        -------
        dict[str, Any]: init params specific to subclass, empty by default

        """
        return {}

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
        >>> from pprint import pprint
        >>> import polars as pl

        >>> transformer = RegressionMeanResponseTransformer(columns=["a"])

        >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": [0, 1]})

        >>> _ = transformer.fit(test_df[["a"]], test_df["b"])

        >>> pprint(transformer.to_json())
        {'classname': 'RegressionMeanResponseTransformer',
         'fit': {'column_to_encoded_columns': {'a': ['a']},
                 'encoded_columns': ['a'],
                 'is_fitted_': True,
                 'mappings': {'a': {'x': 0.0, 'y': 1.0}},
                 'return_dtypes': {'a': 'Float32'}},
         'init': {'columns': ['a'],
                  'copy': False,
                  'prior': 0,
                  'return_native': True,
                  'return_type': 'Float32',
                  'verbose': False,
                  'weights_column': None},
         'tubular_version': ...}

        ```

        """
        self.check_is_fitted(
            [
                "mappings",
                "return_dtypes",
                "column_to_encoded_columns",
                "encoded_columns",
            ],
        )

        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "weights_column": self.weights_column,
                "prior": self.prior,
                **self._get_level_init_params(),
                "return_type": self.return_type,
            },
        )

        # make sure mappings dict is sorted for consistent repr
        mappings = _sort_nested_dict(self.mappings)

        json_dict["fit"].update(
            {
                "mappings": mappings,
                "return_dtypes": _sort_dict(self.return_dtypes),
                "column_to_encoded_columns": _sort_dict(self.column_to_encoded_columns),
                "encoded_columns": self.encoded_columns,
            },
        )

        # Note, this can be removed one the deprecated MeanResponseTransformer
        # class is deleted.
        if self.unseen_level_handling:
            self.check_is_fitted(["unseen_levels_encoding_dict"])
            json_dict["fit"]["unseen_levels_encoding_dict"] = _sort_dict(
                self.unseen_levels_encoding_dict
            )

        return json_dict

    @abstractmethod
    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list of str
            List of features modified/created by the transformer.

        """

    @abstractmethod
    def _setup_fit_levels(
        self,
        y_vals: list[int | float],
        response_column: str,
    ) -> None:
        """Set level-specific attrs needed for fit.

        Must set response_levels, column_to_encoded_columns,
        encoded_columns_to_response_columns and response_columns.

        Parameters
        ----------
        y_vals: list[Union[int, float]]
            y values present in data

        response_column: str
            name of response column

        """

    @abstractmethod
    def _get_response_exprs(self, response_column: str) -> dict[str, nw.Expr]:
        """Get expressions creating the binary response column(s).

        Parameters
        ----------
        response_column: str
            name of response column

        Returns
        -------
        dict[str, nw.Expr]: expressions keyed by name of the response columns created

        """

    @block_from_json
    def _prior_regularisation(
        self,
        global_means: dict[str, float],
        groups: dict[str, nw.DataFrame],
    ) -> dict[str, nw.Expr]:
        """Push encodings of infrequent categories towards the global mean.

        If prior is zero this will return target_means unaltered.

        The formula used is:

        (weight * value + prior * global_mean) / (weight + prior)

        Parameters
        ----------
        global_means : dict of {str: float}
            Dictionary of global means per binary target.
        groups : dict of {str: nw.DataFrame}
            Dict of grouped dataframes per input column.

        Returns
        -------
        prior_exprs : dict of {str: nw.Expr}
            Dictionary of format {col: prior expression for col}.

        This private method is not intended to be used outside
        of the fit process, so not including examples.

        """
        return_dtype = getattr(nw, self.return_type)
        exprs_dict = {}
        for encoded_column in self.encoded_columns:
            response_col = self.encoded_columns_to_response_columns[encoded_column]
            exprs_dict[f"{encoded_column}_mapped"] = (
                (
                    (
                        nw.col(f"{response_col}_weighted_sum")
                        + global_means[response_col] * nw.lit(self.prior)
                    )
                    / (nw.col("weight_sum") + nw.lit(self.prior))
                )
                .cast(return_dtype)
                .alias(encoded_column + "_mapped")
            )

        return {
            encoded_column: _collect_frame(
                groups[self.encoded_columns_to_columns[encoded_column]].select(
                    exprs_dict[encoded_column + "_mapped"],
                    nw.col(self.encoded_columns_to_columns[encoded_column]),
                )
            )
            for encoded_column in self.encoded_columns
        }

    def _check_for_failed_fit(self) -> None:
        """Check if fit failed to find needed attrs.

        Occurs if mapping values or unseen_level_handling_dict values
        are null unexpectedly.

        Raises
        ------
        ValueError
            If mapping values or unseen_level_handling_dict values have
            come out as None unexpectedly

        """
        failed_columns = []
        for col in self.encoded_columns:
            if any(_is_null(value) for value in self.mappings[col].values()):
                failed_columns.append(col)
                break

            if self.unseen_level_handling and _is_null(
                self.unseen_levels_encoding_dict[col]
            ):
                failed_columns.append(col)
                break

        if failed_columns:
            msg = (
                f"fit has failed for columns {failed_columns}, it is possible that all "
                "rows are invalid - check for null/negative weights, all null columns, "
                "or other invalid conditions listed in the docstring"
            )
            raise ValueError(msg)

    @block_from_json
    @beartype
    def fit(  # noqa: PLR0914
        self, X: DataFrame, y: Series | LazyFrame
    ) -> BaseMeanResponseTransformer:
        """Identify mapping of categorical levels to mean response values.

        If the user specified the weights_column arg in when
        initialising the transformer the weighted mean response will be
        calculated using that column.

        In the multi-level case this method learns which response levels
        are present and are to be encoded against.

        Parameters
        ----------
        X : DataFrame
            Data to with catgeorical variable columns to transform and
            also containing response_column column.
        y : Series or LazyFrame
            Response variable or target.

        Returns
        -------
        BaseMeanResponseTransformer: fitted class instance

        Raises
        ------
        ValueError
            If y contains null values.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = RegressionMeanResponseTransformer(
        ...     columns="a",
        ...     prior=1,
        ... )

        >>> test_df = pl.DataFrame(
        ...     {"a": ["x", "y"], "b": [1, 2], "target": [0, 1]}
        ... )

        >>> transformer.fit(test_df, test_df["target"])
        RegressionMeanResponseTransformer(columns=['a'], prior=1)

        ```

        """
        X = _convert_dataframe_to_narwhals(X)
        y = _convert_series_to_narwhals(y)
        # Collect lazy y to enable operations like .unique().to_list()
        y = _collect_series(y)

        BaseTransformer.fit(self, X, y)

        self.mappings = {}
        self.unseen_levels_encoding_dict = {}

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

        y_vals = y.unique().to_list()

        if (response_null_count := y.is_null().sum()) > 0:
            msg = f"{self.classname()}: y has {response_null_count} null values"
            raise ValueError(msg)

        X_y = self._combine_X_y(X, y, return_native_override=False)
        response_column = "_temporary_response"

        X_y = X_y.filter(valid_weights_filter_expr)

        self._setup_fit_levels(y_vals, response_column)

        self.encoded_columns_to_columns = {
            encoded_column: c
            for c in self.columns
            for encoded_column in self.column_to_encoded_columns[c]
        }

        self.encoded_columns = [
            encoded_column
            for c in self.columns
            for encoded_column in self.column_to_encoded_columns[c]
        ]
        self.encoded_columns.sort()

        # start by creating new columns as clones
        encoded_column_exprs = {
            encoded_column: nw.col(
                self.encoded_columns_to_columns[encoded_column],
            ).alias(encoded_column)
            for encoded_column in self.encoded_columns
        }

        # then setup binary response expressions for each level
        response_exprs = self._get_response_exprs(response_column)

        weighted_response_exprs = {
            "weighted_" + response_column: response_exprs[response_column]
            * nw.col(weights_column).alias("weighted_" + response_column)
            for response_column in self.response_columns
        }

        all_response_exprs = {}
        all_response_exprs.update(response_exprs)
        all_response_exprs.update(weighted_response_exprs)

        # materialise these for global mean
        # calculations to work with
        X_y = X_y.with_columns(**all_response_exprs)

        global_means = {}
        global_mean_exprs = _get_mean_calculation_expressions(
            self.response_columns,
            weights_column,
        )

        global_means = _collect_frame(X_y.select(**global_mean_exprs)).to_dict(
            as_series=False
        )
        global_means = {
            response_column: global_means[response_column][0]
            for response_column in self.response_columns
        }

        # now get the weighted response per group
        aggs = {
            c: [
                nw.col(weights_column).sum().alias("weight_sum"),
                *[
                    nw.col("weighted_" + binary_response_column)
                    .sum()
                    .alias(f"{binary_response_column}_weighted_sum")
                    for binary_response_column in self.response_columns
                ],
            ]
            for c in self.columns
        }

        groups = {c: X_y.group_by(c).agg(aggs[c]) for c in self.columns}

        # the previous two then make up the inputs for our encoding algorithm
        prior_encodings = self._prior_regularisation(
            global_means,
            groups,
        )

        results_dict = {
            c: prior_encodings[c].to_dict(as_series=False) for c in prior_encodings
        }

        self.mappings.update(
            {
                encoded_column: dict(
                    zip(
                        results_dict[encoded_column][
                            self.encoded_columns_to_columns[encoded_column]
                        ],
                        results_dict[encoded_column][encoded_column + "_mapped"],
                        strict=False,
                    ),
                )
                for encoded_column in self.encoded_columns
            },
        )

        # set this attr up for BaseMappingTransformerMixin
        # this is used to cast the narwhals mapping df, so uses narwhals types
        self.return_dtypes = dict.fromkeys(self.encoded_columns, self.return_type)

        # use BaseMappingTransformer init to process args
        # extract null_mappings from mappings etc
        base_mapping_transformer = BaseMappingTransformer(
            mappings=self.mappings,
            return_dtypes=self.return_dtypes,
        )

        self.mappings = base_mapping_transformer.mappings
        self.mappings_from_null = base_mapping_transformer.mappings_from_null
        self.return_dtypes = base_mapping_transformer.return_dtypes

        # Note, this can be removed one the deprecated MeanResponseTransformer
        # class is deleted.
        self._fit_unseen_level_handling_dict(X_y, encoded_column_exprs, weights_column)

        self._check_for_failed_fit()
        self.is_fitted_ = True

        return self

    # NOTE - this method has been kept to support the deprecated
    # MeanResponseTransformer class, but can be deleted when that
    # class is removed in a future version
    @beartype
    @block_from_json
    def _fit_unseen_level_handling_dict(
        self,
        X_y: DataFrame,
        encoded_column_exprs: dict[str, nw.Expr],
        weights_column: str,
    ) -> None:
        """Learn values for unseen levels to be mapped to.

        Potential cases depend on unseen_level_handling attr:
        - if int/float value has been provided, this will cast to the
        appropriate type and be directly used
        - if median/mean/min/max, the appropriate weighted statistic i
        calculated on the mapped data, and cast to the appropriate type

        Parameters
        ----------
        X_y : DataFrame
            Data to with categorical variable columns to transform and
            also containing response_column column.
        encoded_column_exprs : dict of {str: nw.Expr}
            dict of format str: expression for creating initial encoded
            columns. Needed for median unseen level option which
            requires intermediate materialisations.
        weights_column : str
            Name of weights column.

        This private method is not intended to be used outside
        of the fit process, so not including examples.

        """
        if isinstance(self.unseen_level_handling, (int, float)):
            self.unseen_levels_encoding_dict.update(
                dict.fromkeys(self.encoded_columns, self.unseen_level_handling)
            )

        elif isinstance(self.unseen_level_handling, str):
            unseen_level_exprs = {}

            mapping_expressions = {
                encoded_col: nw.col(col)
                .alias(encoded_col)
                .replace_strict(
                    self.mappings[encoded_col],
                    return_dtype=getattr(nw, self.return_dtypes[encoded_col]),
                )
                for col in self.columns
                for encoded_col in self.column_to_encoded_columns[col]
            }

            if self.unseen_level_handling in {"mean", "median"}:
                if self.unseen_level_handling == "mean":
                    # have to call this many times as  weights column varies with c
                    unseen_level_exprs.update(
                        _get_mean_calculation_expressions(
                            self.encoded_columns,
                            weights_column,
                            initial_columns_exprs=mapping_expressions,
                        ),
                    )

                # else, median
                else:
                    for c in self.encoded_columns:
                        null_filter_expr = ~nw.col(
                            self.encoded_columns_to_columns[c]
                        ).is_null()

                        X_temp = (
                            X_y.with_columns(**encoded_column_exprs)
                            .filter(null_filter_expr)
                            .sort(c)
                        )

                        median_expr = _get_median_calculation_expression(
                            values_column=self.encoded_columns_to_response_columns[c],
                            weights_column=weights_column,
                        )

                        self.unseen_levels_encoding_dict[c] = _collect_frame(
                            X_temp.select(median_expr)
                        ).item(0, 0)

            # else, min/max
            else:
                unseen_level_exprs.update(
                    {
                        c: getattr(mapping_expressions[c], self.unseen_level_handling)()
                        for c in self.encoded_columns
                    },
                )

            # median will already have fit as it requires sorting/materialising
            if self.unseen_level_handling != "median":
                unseen_level_results = _collect_frame(
                    X_y.select(**unseen_level_exprs)
                ).to_dict(
                    as_series=True,
                )

                self.unseen_levels_encoding_dict = {
                    c: unseen_level_results[c].item(0) for c in self.encoded_columns
                }

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return numerically_encode_columns(
            columns=self.columns,
            mappings=self.mappings,
            unseen_levels_encodings=self.unseen_levels_encoding_dict
            if self.unseen_level_handling
            else None,
            return_dtypes=self.return_dtypes,
            column_to_encoded_columns=self.column_to_encoded_columns,
            unseen_level_handling=self.unseen_level_handling,
        )

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Apply mean response encoding stored in the mappings attribute to columns.

        Parameters
        ----------
        X : DataFrame
            Data with nominal columns to transform.

        Returns
        -------
        X : DataFrame
            Transformed input `X` with levels mapped according to
            mappings dict.

        Examples
        --------
        ```pycon
        >>> import polars as pl
        >>> # example with no prior
        >>> transformer = RegressionMeanResponseTransformer(
        ...     columns="a",
        ...     prior=0,
        ... )

        >>> test_df = pl.DataFrame(
        ...     {"a": ["x", "y"], "b": [1, 2], "target": [0, 1]}
        ... )

        >>> _ = transformer.fit(test_df, test_df["target"])

        >>> transformer.transform(test_df)
        shape: (2, 3)
        ┌─────┬─────┬────────┐
        │ a   ┆ b   ┆ target │
        │ --- ┆ --- ┆ ---    │
        │ f32 ┆ i64 ┆ i64    │
        ╞═════╪═════╪════════╡
        │ 0.0 ┆ 1   ┆ 0      │
        │ 1.0 ┆ 2   ┆ 1      │
        └─────┴─────┴────────┘

        # example with prior
        >>> transformer = RegressionMeanResponseTransformer(
        ...     columns="a",
        ...     prior=1,
        ... )

        >>> test_df = pl.DataFrame(
        ...     {"a": ["x", "y"], "b": [1, 2], "target": [0, 1]}
        ... )

        >>> _ = transformer.fit(test_df, test_df["target"])

        >>> transformer.transform(test_df)
        shape: (2, 3)
        ┌──────┬─────┬────────┐
        │ a    ┆ b   ┆ target │
        │ ---  ┆ --- ┆ ---    │
        │ f32  ┆ i64 ┆ i64    │
        ╞══════╪═════╪════════╡
        │ 0.25 ┆ 1   ┆ 0      │
        │ 0.75 ┆ 2   ┆ 1      │
        └──────┴─────┴────────┘

        ```

        """
        self.check_is_fitted(
            [
                "mappings",
                "return_dtypes",
                "column_to_encoded_columns",
                "encoded_columns",
            ],
        )

        X = _convert_dataframe_to_narwhals(X)

        X = super().transform(
            X,
            return_native_override=False,
        )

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
class RegressionMeanResponseTransformer(BaseMeanResponseTransformer):
    """Convert categorical variables to numeric by mapping levels to mean response.

    Use this transformer for a continuous (regression) response OR a binary
    classification response (encoded as 0/1, where the mean response is the
    positive class rate). For a multiclass (n > 2 level) classification
    response use MultiClassMeanResponseTransformer.

    The categorical columns specified will have values replaced with the mean
    response for each category, so each input column is encoded in place to a
    single output column of the same name.

    If a categorical variable contains null values these will not be transformed.

    Attributes
    ----------
    columns : str or list
        Categorical columns to encode in the input data.

    weights_column : str or None
        Weights column to use when calculating the mean response.

    prior : int, default = 0
        Regularisation parameter, can be thought of roughly as the size a category
        should be in order for its statistics to be considered reliable
        (hence default value of 0 means no regularisation).

    mappings : dict
        Created in fit. A nested Dict of {column names : column specific mapping
        dictionary} pairs. Column specific mapping dictionaries contain
        {initial value : mapped value} pairs.

    return_type: Literal['float32', 'float64']
        What type to cast return column as. Defaults to float32.

    built_from_json: bool
        indicates if transformer was reconstructed from json, which limits it's
        supported functionality to .transform

    polars_compatible : bool
        class attribute, indicates whether transformer has been converted to
        polars/pandas agnostic narwhals framework

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Examples
    --------
    ```pycon
    >>> import polars as pl

    >>> transformer = RegressionMeanResponseTransformer(
    ...     columns="a",
    ...     prior=1,
    ... )
    >>> transformer
    RegressionMeanResponseTransformer(columns=['a'], prior=1)

    >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": [0, 1]})

    >>> _ = transformer.fit(test_df[["a"]], test_df["b"])

    >>> transformer.transform(test_df)
    shape: (2, 2)
    ┌──────┬─────┐
    │ a    ┆ b   │
    │ ---  ┆ --- │
    │ f32  ┆ i64 │
    ╞══════╪═════╡
    │ 0.25 ┆ 0   │
    │ 0.75 ┆ 1   │
    └──────┴─────┘

    ```

    """

    polars_compatible = True

    jsonable = True

    lazyframe_compatible = True

    FITS = True

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list[str]:
            list of features modified/created by the transformer

        Examples
        --------
        ```pycon
        >>> transformer = RegressionMeanResponseTransformer(columns="a")

        >>> transformer.get_feature_names_out()
        ['a']

        ```

        """
        return self.columns

    @block_from_json
    def _setup_fit_levels(
        self,
        y_vals: list[int | float],  # noqa: ARG002
        response_column: str,
    ) -> None:
        """Set attrs needed for fit, one encoded column per input column.

        Parameters
        ----------
        y_vals: list[Union[int, float]]
            y values present in data, unused here

        response_column: str
            name of response column

        # this private method is not intended to be used outside
        # of the fit process, so not including examples

        """
        # arbitrary len 1 iterable so logic can be shared with multi level
        self.response_levels = ["SINGLE_LEVEL"]

        self.column_to_encoded_columns = {c: [c] for c in self.columns}

        self.encoded_columns_to_response_columns = dict.fromkeys(
            self.columns,
            response_column,
        )

        self.response_columns = [response_column]

    def _get_response_exprs(self, response_column: str) -> dict[str, nw.Expr]:  # noqa: PLR6301
        """Get expression for response column, which is used as is.

        Parameters
        ----------
        response_column: str
            name of response column

        Returns
        -------
        dict[str, nw.Expr]: expressions keyed by name of the response columns created

        """
        return {response_column: nw.col(response_column)}


@register
class MultiClassMeanResponseTransformer(BaseMeanResponseTransformer):
    """Convert categorical variables to numeric by mapping levels to the mean response.

    Use this transformer for a multiclass classification response (n > 2 levels). For a
    continuous (regression) or binary classification response use
    RegressionMeanResponseTransformer.

    Up to n binary responses (one per response level) are created, which in turn are
    used to encode each categorical column specified. This will generate up to
    n * len(columns) new columns, with names of the form {column}_{response_level}. The
    original columns will be removed from the dataframe. Which response levels are
    encoded against is controlled using the 'level' parameter.

    If a categorical variable contains null values these will not be transformed.

    The same weights and prior are applied to each response level.

    Attributes
    ----------
    columns : str or list
        Categorical columns to encode in the input data.

    weights_column : str or None
        Weights column to use when calculating the mean response.

    prior : int, default = 0
        Regularisation parameter, can be thought of roughly as the size a category
        should be in order for its statistics to be considered reliable
        (hence default value of 0 means no regularisation).

    level : str, int, float or list
        Parameter to control encoding against a multi-level categorical response. If
        'all' all response levels will be encoded against and if it is a list of
        levels then only the levels specified will be encoded against.

    response_levels : list
        Created in fit. Generated from level, list of all the response levels to
        encode against.

    mappings : dict
        Created in fit. A nested Dict of {column names : column specific mapping
        dictionary} pairs. Column specific mapping dictionaries contain
        {initial value : mapped value} pairs.

    return_type: Literal['float32', 'float64']
        What type to cast return column as. Defaults to float32.

    built_from_json: bool
        indicates if transformer was reconstructed from json, which limits it's
        supported functionality to .transform

    polars_compatible : bool
        class attribute, indicates whether transformer has been converted to
        polars/pandas agnostic narwhals framework

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Examples
    --------
    ```pycon
    >>> import polars as pl

    >>> transformer = MultiClassMeanResponseTransformer(
    ...     columns="a",
    ...     level=["cat", "dog"],
    ... )
    >>> transformer
    MultiClassMeanResponseTransformer(columns=['a'], level=['cat', 'dog'])

    >>> transformer.get_feature_names_out()
    ['a_cat', 'a_dog']

    ```

    """

    polars_compatible = True

    jsonable = True

    lazyframe_compatible = True

    FITS = True

    @beartype
    def __init__(
        self,
        columns: str | list[str] | None = None,
        weights_column: str | None = None,
        prior: PositiveInt = 0,
        level: float | int | str | list = "all",
        return_type: Literal["Float32", "Float64"] = "Float32",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : None or str or list, default = None
            Columns to transform, if the default of None is supplied all object and
            category columns in X are used.

        weights_column : str or None
            Weights column to use when calculating the mean response.

        prior : int, default = 0
            Regularisation parameter, can be thought of roughly as the size a category
            should be in order for its statistics to be considered reliable
            (hence default value of 0 means no regularisation).

        level : str, int, float or list, default = 'all'
            Set to 'all' to encode against every response level or provide a (list of)
            response level(s) to encode against.

        return_type: Literal['float32', 'float64']
            What type to cast return column as, consider exploring float32 to save
            memory. Defaults to float32.

        **kwargs
            Arbitrary keyword arguments passed onto BaseTransformer.init method.

        """
        # if working with single level, put into list for easier handling
        if isinstance(level, (str, int, float)) and level != "all":
            level = [level]

        self.level = level

        super().__init__(
            columns=columns,
            weights_column=weights_column,
            prior=prior,
            return_type=return_type,
            **kwargs,
        )

    def _get_level_init_params(self) -> dict[str, Any]:
        """Get level-specific init params to include in json dump.

        Returns
        -------
        dict[str, Any]: init params specific to subclass

        """
        return {"level": self.level}

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list[str]:
            list of features modified/created by the transformer

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = MultiClassMeanResponseTransformer(
        ...     columns="a",
        ...     level=["x", "y"],
        ... )

        >>> transformer.get_feature_names_out()
        ['a_x', 'a_y']

        >>> transformer = MultiClassMeanResponseTransformer(
        ...     columns="a",
        ...     level="all",
        ... )

        >>> transformer.get_feature_names_out()
        Traceback (most recent call last):
        ...
        sklearn.exceptions.NotFittedError: ...

        >>> test_df = pl.DataFrame({"a": ["x", "y", "x"], "b": ["cat", "dog", "rat"]})

        >>> _ = transformer.fit(test_df, test_df["b"])

        >>> transformer.get_feature_names_out()
        ['a_cat', 'a_dog', 'a_rat']

        ```

        """
        # if level is specified as 'all', this function
        # depends on fit having been called
        if self.level == "all":
            self.check_is_fitted("encoded_columns")

            return self.encoded_columns

        return [
            column + "_" + str(level) for column in self.columns for level in self.level
        ]

    @block_from_json
    def _setup_fit_levels(
        self,
        y_vals: list[int | float],
        response_column: str,
    ) -> None:
        """Set attrs needed for fit.

        Parameters
        ----------
        y_vals: list[Union[int, float]]
            y values present in data

        response_column: str
            name of response column

        # this private method is not intended to be used outside
        # of the fit process, so not including examples

        Raises
        ------
        ValueError: if user provided levels are not present in y

        """
        self.response_levels = self.level

        if self.level == "all":
            self.response_levels = y_vals

        elif any(level not in y_vals for level in self.level):
            msg = (
                "Levels contains a level to encode against that is "
                "not present in the response."
            )
            raise ValueError(msg)

        self.column_to_encoded_columns = {
            c: [c + "_" + str(level) for level in self.response_levels]
            for c in self.columns
        }

        self.encoded_columns_to_response_columns = {
            c + "_" + str(level): response_column + "_" + str(level)
            for c in self.columns
            for level in self.response_levels
        }

        self.response_columns = [
            response_column + "_" + str(level) for level in self.response_levels
        ]

    def _get_response_exprs(self, response_column: str) -> dict[str, nw.Expr]:
        """Get binary expressions for each response level.

        Parameters
        ----------
        response_column: str
            name of response column

        Returns
        -------
        dict[str, nw.Expr]: expressions keyed by name of the response columns created

        """
        return {
            response_column + "_" + str(level): nw.col(response_column) == level
            for level in self.response_levels
        }


@register
class OneHotEncodingTransformer(
    BaseTransformer,
):
    """Transformer to convert categorical variables into dummy columns.

    Attributes
    ----------
    separator : str, default="_"
        Separator used in naming for dummy columns.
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

    >>> transformer = OneHotEncodingTransformer(
    ...     columns="a",
    ... )
    >>> transformer
    OneHotEncodingTransformer(columns=['a'])

    >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": ["w", "z"]})

    >>> _ = transformer.fit(test_df)

    >>> # transformer can also be dumped to json and reinitialised
    >>> json_dump = transformer.to_json()
    >>> json_dump  # doctest: +NORMALIZE_WHITESPACE
    {'tubular_version': ...,
     'classname': 'OneHotEncodingTransformer',
     'init': {'columns': ['a'],
              'copy': False,
              'verbose': False,
              'return_native': True,
              'wanted_values': None,
              'separator': '_'},
     'fit': {'is_fitted_': True,
             'categories_': {'a': ['x', 'y']},
            'new_feature_names_': {'a': ['a_x', 'a_y']}}}

    >>> OneHotEncodingTransformer.from_json(json_dump)
    OneHotEncodingTransformer(columns=['a'])

    ```

    """

    polars_compatible = True

    lazyframe_compatible = True

    jsonable = True

    FITS = True

    MAX_LEVELS = 100

    @beartype
    def __init__(
        self,
        columns: str | ListOfStrs | None = None,
        wanted_values: dict[str, ListOfStrs] | None = None,
        separator: str = "_",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : str or list of str, optional
            Names of columns to transform. If the default of None is
            supplied all object and category columns in X are used.
        wanted_values : dict of {str: list of str}, optional
            Optional parameter to select specific column levels to be
            transformed. If it is None, all levels in the categorical
            column will be encoded. It will take the format
            {col1: [level_1, level_2, ...]}.
        separator : str, default="_"
            Used to create dummy column names, the name will take
            the format [categorical feature][separator][category level].
        **kwargs
            Arbitrary bool keyword arguments passed onto sklearn
            OneHotEncoder.init method.

        Raises
        ------
        ValueError
            If keys of `wanted_values` are not in `columns`.

        """
        BaseTransformer.__init__(
            self,
            columns=columns,
            **kwargs,
        )

        if wanted_values and set(wanted_values.keys()) != set(self.columns):
            msg = (
                f"{self.classname()}: keys of wanted values should match provided "
                "columns"
            )
            raise ValueError(msg)

        self.wanted_values = wanted_values
        self.separator = separator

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
        >>> import polars as pl

        >>> transformer = OneHotEncodingTransformer(columns=["a"])

        >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": ["w", "z"]})

        >>> _ = transformer.fit(test_df)

        >>> # version will vary for local vs CI, so use ... as generic match
        >>> transformer.to_json()  # doctest: +NORMALIZE_WHITESPACE
        {'tubular_version': ...,
         'classname': 'OneHotEncodingTransformer',
         'init': {'columns': ['a'],
                  'copy': False,
                  'verbose': False,
                  'return_native': True,
                  'wanted_values': None,
                  'separator': '_'},
         'fit': {'is_fitted_': True,
                 'categories_': {'a': ['x', 'y']},
                 'new_feature_names_': {'a': ['a_x', 'a_y']}}}

        ```

        """
        self.check_is_fitted(["categories_", "new_feature_names_"])

        json_dict = super().to_json()

        json_dict["init"].update(
            {
                "wanted_values": self.wanted_values,
                "separator": self.separator,
            },
        )
        json_dict["fit"].update(
            {
                "categories_": _sort_dict(self.categories_),
                "new_feature_names_": _sort_dict(self.new_feature_names_),
            },
        )

        return json_dict

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list of str
            List of features modified/created by the transformer.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = OneHotEncodingTransformer(
        ...     columns="a",
        ...     wanted_values={"a": ["cat", "dog"]},
        ... )

        >>> transformer.get_feature_names_out()
        ['a_cat', 'a_dog']

        >>> transformer = OneHotEncodingTransformer(
        ...     columns="a",
        ... )

        >>> transformer.get_feature_names_out()
        Traceback (most recent call last):
        ...
        sklearn.exceptions.NotFittedError: ...

        >>> test_df = pl.DataFrame({"a": ["cat", "dog", "rat"]})

        >>> _ = transformer.fit(test_df)

        >>> transformer.get_feature_names_out()
        ['a_cat', 'a_dog', 'a_rat']

        ```

        """
        # if wanted values is not provided, this function
        # depends on fit having been called
        if not self.wanted_values:
            self.check_is_fitted("categories_")

            return [
                output_column
                for column in self.columns
                for output_column in self._get_feature_names(column)
            ]

        return [
            column + self.separator + str(level)
            for column in self.columns
            for level in self.wanted_values[column]
        ]

    @block_from_json
    @beartype
    def fit(
        self,
        X: DataFrame,
        y: Series | LazyFrame | None = None,
    ) -> OneHotEncodingTransformer:
        """Get list of levels for each column to be transformed.

        This defines which dummy columns will be created in transform.

        Parameters
        ----------
        X : DataFrame
            Data to identify levels from.
        y : Series or LazyFrame, optional
            Ignored. This parameter exists only for compatibility with
            sklearn.pipeline.Pipeline.

        Returns
        -------
        OneHotEncodingTransformer
            Fitted class instance.

        Raises
        ------
        ValueError
            If column has >100 levels.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = OneHotEncodingTransformer(
        ...     columns="a",
        ... )

        >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": [1, 2]})

        >>> transformer.fit(test_df)
        OneHotEncodingTransformer(columns=['a'])

        ```

        """
        X = _convert_dataframe_to_narwhals(X)
        y = _convert_series_to_narwhals(y)

        BaseTransformer.fit(self, X=X, y=y)

        self.categories_ = {}
        self.new_feature_names_ = {}

        results = X.select(nw.col(c) for c in self.columns)

        results = _collect_frame(results)

        results_dict = results.to_dict()

        # Check each field has less than 100 categories/levels
        for c in self.columns:
            results_list = results_dict[c].unique().to_list()
            non_null_results_list = [val for val in results_list if not _is_null(val)]
            if self.verbose and len(non_null_results_list) < len(results_list):
                msg = (
                    f"{self.classname()}: Column {c} contains null values which will "
                    "be ignored during fitting"
                )
                warnings.warn(msg, stacklevel=2)

            # if the user has provided a 'wanted_values' as a list of expected dummies,
            # then there is actually nothing we need to fit on data here
            self.categories_[c] = (
                sorted(category for category in non_null_results_list)
                if not self.wanted_values
                else self.wanted_values[c]
            )

            level_count = len(self.categories_[c])

            if level_count > self.MAX_LEVELS:
                msg = (
                    f"{self.classname()}: column %s has over {self.MAX_LEVELS} unique "
                    "values - consider another type of encoding"
                )
                raise ValueError(msg % c)

            self.new_feature_names_[c] = self._get_feature_names(column=c)
        self.is_fitted_ = True
        return self

    @beartype
    def _get_feature_names(
        self,
        column: str,
    ) -> list[str]:
        """Get list of features that will be output by transformer.

        Parameters
        ----------
        column : str
            Column to get dummy feature names for.

        Returns
        -------
        list of str
            List of output features.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = OneHotEncodingTransformer(
        ...     columns="a",
        ... )

        >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": [1, 2]})

        >>> _ = transformer.fit(test_df)

        >>> transformer._get_feature_names("a")
        ['a_x', 'a_y']

        ```

        """
        return [
            column + self.separator + str(level) for level in self.categories_[column]
        ]

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions.

        Returns
        -------
        list of nw.Expr
            Transform expressions for class.

        """
        return one_hot_encode_columns(
            columns=self.columns,
            categories=self.categories_,
            separator=self.separator,
        )

    @beartype
    def transform(
        self,
        X: DataFrame,
        return_native_override: bool | None = None,
    ) -> DataFrame:
        """Create new dummy columns from categorical fields.

        Parameters
        ----------
        X : DataFrame
            Data to apply one hot encoding to.
        return_native_override : bool, optional
            Controls whether transformer returns narwhals or native
            type.

        Returns
        -------
        X_transformed : DataFrame
            Transformed input `X` with dummy columns derived from
            categorical columns added.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = OneHotEncodingTransformer(
        ...     columns="a",
        ... )

        >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": [1, 2]})

        >>> _ = transformer.fit(test_df)

        >>> transformer.transform(test_df)
        shape: (2, 4)
        ┌─────┬─────┬───────┬───────┐
        │ a   ┆ b   ┆ a_x   ┆ a_y   │
        │ --- ┆ --- ┆ ---   ┆ ---   │
        │ str ┆ i64 ┆ bool  ┆ bool  │
        ╞═════╪═════╪═══════╪═══════╡
        │ x   ┆ 1   ┆ true  ┆ false │
        │ y   ┆ 2   ┆ false ┆ true  │
        └─────┴─────┴───────┴───────┘

        ```

        """
        return_native = self._process_return_native(return_native_override)

        # Check that transformer has been fit before calling transform
        self.check_is_fitted(["categories_", "new_feature_names_"])

        X = _convert_dataframe_to_narwhals(X)
        X = BaseTransformer.transform(self, X, return_native_override=False)

        transform_exprs = self.get_transform_exprs()

        X = X.with_columns(*transform_exprs) if transform_exprs else X

        return _return_narwhals_or_native_dataframe(X, return_native)


# DEPRECATED CLASSES


@deprecated(
    """This transformer has been deprecated and will be removed in a future release.
    Please use RegressionMeanResponseTransformer (regression or binary classification)
    or MultiClassMeanResponseTransformer (multiclass classification) instead.
    """,
)
@register
class MeanResponseTransformer(BaseMeanResponseTransformer):
    """Convert categorical variables to numeric by mapping to mean response for level.

    DEPRECATED: this class is retained for backwards compatibility only, and will be
    removed in a future release. Please use RegressionMeanResponseTransformer
    (continuous or binary classification response) or MultiClassMeanResponseTransformer
    (multiclass classification response) instead. Note that unseen_level_handling is
    only supported by this deprecated class.

    This class handles both the single response (regression/binary classification)
    and multiclass cases, selected by the 'level' parameter.

    For a continuous or binary response the categorical columns specified will have
    values replaced with the mean response for each category.

    For an n > 1 level categorical response, up to n binary responses can be created,
    which in turn can then be used to encode each categorical column specified. This
    will generate up to n * len(columns) new columns, of with names of the form
    {column}_{response_level}. The original columns will be removed from the dataframe.
    This functionality is controlled using the 'level' parameter. Note that the above
    only works for a n > 1 level categorical response. Do not use 'level' parameter for
    a n = 1 level numerical response. In this case, use the standard mean response
    transformer without the 'level' parameter.

    If a categorical variable contains null values these will not be transformed.

    The same weights and prior are applied to each response level in the multi-level
    case.

    Attributes
    ----------
    columns : str or list
        Categorical columns to encode in the input data.

    weights_column : str or None
        Weights column to use when calculating the mean response.

    prior : int, default = 0
        Regularisation parameter, can be thought of roughly as the size a category
        should be in order for its statistics to be considered reliable
        (hence default value of 0 means no regularisation).

    level : str, int, float, list or None, default = None
        Parameter to control encoding against a multi-level categorical response.
        If None the response will be treated as binary or continuous, if 'all' all
        response levels will be encoded against and if it is a list of levels then
        only the levels specified will be encoded against.

    response_levels : list
        Only created in the multi-level case. Generated from level, list of all
        the response levels to encode against.

    mappings : dict
        Created in fit. A nested Dict of {column names : column specific mapping
        dictionary} pairs. Column specific mapping dictionaries contain
        {initial value : mapped value} pairs.

    unseen_levels_encoding_dict: dict
        Dict containing the values (based on chosen unseen_level_handling)
        derived from the encoded columns to use when handling unseen levels
        in data passed to transform method.

    return_type: Literal['float32', 'float64']
        What type to cast return column as. Defaults to float32.

    built_from_json: bool
        indicates if transformer was reconstructed from json, which limits
        it's supported functionality to .transform

    polars_compatible : bool
        class attribute, indicates whether transformer has been converted
        to polars/pandas agnostic narwhals framework

    jsonable: bool
        class attribute, indicates if transformer supports to/from_json methods

    FITS: bool
        class attribute, indicates whether transform requires fit to be run first

    lazyframe_compatible: bool
        class attribute, indicates whether transformer works with lazyframes

    Examples
    --------
    ```pycon
    >>> from pprint import pprint
    >>> import polars as pl

    >>> transformer = MeanResponseTransformer(
    ...     columns="a",
    ...     prior=1,
    ...     unseen_level_handling="mean",
    ... )
    >>> transformer
    MeanResponseTransformer(columns=['a'], prior=1, unseen_level_handling='mean')

    >>> # once fit, transformer can also be dumped to json and reinitialised

    >>> test_df = pl.DataFrame({"a": ["x", "y"], "b": [0, 1]})

    >>> _ = transformer.fit(test_df[["a"]], test_df["b"])

    >>> json_dump = transformer.to_json()
    >>> pprint(json_dump)
    {'classname': 'MeanResponseTransformer',
     'fit': {'column_to_encoded_columns': {'a': ['a']},
             'encoded_columns': ['a'],
             'is_fitted_': True,
             'mappings': {'a': {'x': 0.25, 'y': 0.75}},
             'return_dtypes': {'a': 'Float32'},
             'unseen_levels_encoding_dict': {'a': 0.5}},
     'init': {'columns': ['a'],
              'copy': False,
              'level': None,
              'prior': 1,
              'return_native': True,
              'return_type': 'Float32',
              'unseen_level_handling': 'mean',
              'verbose': False,
              'weights_column': None},
     'tubular_version': ...}
    >>> MeanResponseTransformer.from_json(json_dump)
    MeanResponseTransformer(columns=['a'], prior=1, unseen_level_handling='mean')

    ```

    """

    polars_compatible = True

    jsonable = True

    lazyframe_compatible = True

    FITS = True

    deprecated = True

    @beartype
    def __init__(  # noqa: PLR0917, PLR0913
        self,
        columns: str | list[str] | None = None,
        weights_column: str | None = None,
        prior: PositiveInt = 0,
        level: float | int | str | list | None = None,
        unseen_level_handling: float
        | int
        | Literal["mean", "median", "min", "max"]
        | None = None,
        return_type: Literal["Float32", "Float64"] = "Float32",
        **kwargs: bool,
    ) -> None:
        """Initialise class instance.

        Parameters
        ----------
        columns : None or str or list, default = None
            Columns to transform, if the default of None is supplied all object
            and category columns in X are used.

        weights_column : str or None
            Weights column to use when calculating the mean response.

        prior : int, default = 0
            Regularisation parameter, can be thought of roughly as the size
            a category should be in order for its statistics to be considered
            reliable (hence default value of 0 means no regularisation).

        level : str, list or None, default = None
            Parameter to control encoding against a multi-level categorical
            response. For a continuous or binary response, leave this as None.
            In the multi-level case, set to 'all' to encode against every
            response level or provide a list of response levels to encode against.

        unseen_level_handling : str/int/float, default = None
            Parameter to control the logic for handling unseen levels
            of the categorical features to encode in data when using
            transform method. Default value of None will output error
            when attempting to use transform on data with unseen levels
            in categorical columns to encode. Set this parameter to one
            of the options above in order to encode unseen levels in each
            categorical column with the mean, median etc. of each column.
            One can also pass an arbitrary int/float value to use for
            encoding unseen levels.

        return_type: Literal['float32', 'float64']
            What type to cast return column as, consider exploring float32
            to save memory. Defaults to float32.

        **kwargs
            Arbitrary keyword arguments passed onto BaseTransformer.init method.

        """
        self.MULTI_LEVEL = False

        if level == "all" or (isinstance(level, list)):
            self.MULTI_LEVEL = True

        # if working with single level, put into list for easier handling
        elif isinstance(level, (str, int, float)):
            level = [level]
            self.MULTI_LEVEL = True

        self.level = level
        self.unseen_level_handling = unseen_level_handling

        super().__init__(
            columns=columns,
            weights_column=weights_column,
            prior=prior,
            return_type=return_type,
            **kwargs,
        )

    def _get_level_init_params(self) -> dict[str, Any]:
        """Get level-specific init params to include in json dump.

        Returns
        -------
        dict[str, Any]: init params specific to subclass

        """
        return {
            "level": self.level,
            "unseen_level_handling": self.unseen_level_handling,
        }

    def get_feature_names_out(self) -> list[str]:
        """List features modified/created by the transformer.

        Returns
        -------
        list[str]:
            list of features modified/created by the transformer

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = MeanResponseTransformer(
        ...     columns="a",
        ...     prior=1,
        ...     unseen_level_handling="mean",
        ... )

        >>> transformer.get_feature_names_out()
        ['a']

        >>> transformer = MeanResponseTransformer(
        ...     columns="a",
        ...     prior=1,
        ...     level=["x", "y"],
        ...     unseen_level_handling="mean",
        ... )

        >>> transformer.get_feature_names_out()
        ['a_x', 'a_y']

        >>> transformer = MeanResponseTransformer(
        ...     columns="a",
        ...     prior=1,
        ...     level="all",
        ...     unseen_level_handling="mean",
        ... )

        >>> transformer.get_feature_names_out()
        Traceback (most recent call last):
        ...
        sklearn.exceptions.NotFittedError: ...

        >>> test_df = pl.DataFrame({"a": ["x", "y", "x"], "b": ["cat", "dog", "rat"]})

        >>> _ = transformer.fit(test_df, test_df["b"])

        >>> transformer.get_feature_names_out()
        ['a_cat', 'a_dog', 'a_rat']

        ```

        """
        strategy = (
            MultiClassMeanResponseTransformer
            if self.MULTI_LEVEL
            else RegressionMeanResponseTransformer
        )
        return strategy.get_feature_names_out(self)

    def _setup_fit_levels(
        self,
        y_vals: list[int | float],
        response_column: str,
    ) -> None:
        """Set level-specific attrs needed for fit.

        Delegates to the relevant encoder.

        Parameters
        ----------
        y_vals: list[Union[int, float]]
            y values present in data

        response_column: str
            name of response column

        """
        strategy = (
            MultiClassMeanResponseTransformer
            if self.MULTI_LEVEL
            else RegressionMeanResponseTransformer
        )
        strategy._setup_fit_levels(self, y_vals, response_column)

    def _get_response_exprs(self, response_column: str) -> dict[str, nw.Expr]:
        """Get binary response expressions, delegating to the relevant level encoder.

        Parameters
        ----------
        response_column: str
            name of response column

        Returns
        -------
        dict[str, nw.Expr]: expressions keyed by name of the response columns created

        """
        strategy = (
            MultiClassMeanResponseTransformer
            if self.MULTI_LEVEL
            else RegressionMeanResponseTransformer
        )
        return strategy._get_response_exprs(self, response_column)


@deprecated(
    """This transformer has been deprecated and replaced with type specific transformer
    classes, please use GroupRareStringLevelsTransformer/GroupRareCategoricalLevelsTransformer
    from this file instead.
    """,  # noqa: E501
)
@register
class GroupRareLevelsTransformer(BaseGroupRareLevelsTransformer):
    """Group together rare levels of nominal variables into a new rare level.

    Rare levels are defined by a cut off percentage, which can either be based on the
    number of rows or sum of weights. Any levels below this cut off value will be
    grouped into the rare level.

    Attributes
    ----------
    cut_off_percent : dict of {str: float}
        Cut off percentage (either in terms of number of rows or sum of
        weight) for a given nominal level to be considered rare per
        column.

    non_rare_levels : dict
        Created in fit. A dict of non-rare levels (i.e. levels with more than cut_off_percent weight or rows)
        that is used to identify rare levels in transform.

    rare_level_name : any
        Must be of the same type as columns.
        Label for the new nominal level that will be added to group together rare levels (as
        defined by cut_off_percent).

    record_rare_levels : bool
        Should the 'rare' levels that will be grouped together be recorded? If not they will be lost
        after the fit and the only information remaining will be the 'non'rare' levels.

    rare_levels_record : dict
        Only created (in fit) if record_rare_levels is True. This is dict containing a list of
        levels that were grouped into 'rare' for each column the transformer was applied to.

    weights_column : str
        Name of weights columns to use if cut_off_percent should be in terms of sum of weight
        not number of rows.

    unseen_levels_to_rare : bool
        If True, unseen levels in new data will be passed to rare, if set to false they will be left unchanged.

    training_data_levels : dict[set]
        Dictionary containing the set of values present in the training data for each column in self.columns. It
        will only exist in if unseen_levels_to_rare is set to False.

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
    >>> GroupRareLevelsTransformer(
    ...     columns="a",
    ...     cut_off_percent=0.02,
    ...     rare_level_name="rare_level",
    ... )
    GroupRareLevelsTransformer(columns=['a'], cut_off_percent={'a': 0.02},
                               rare_level_name='rare_level')

    ```

    """  # noqa: E501

    # preserves legacy behaviour of accepting a mix of str-like column types
    allowed_types = (nw.String, nw.Categorical, nw.Enum)

    transform_function = None

    def get_transform_exprs(self) -> list[nw.Expr]:
        """Get transform expressions, not implemented for this class.

        Raises
        ------
        NotImplementedError: always, for this class

        """
        msg = f"{self.classname()}: get_transform_exprs is not implemented for this class, use a type specific subclass"  # noqa: E501
        raise NotImplementedError(msg)

    @beartype
    def transform(self, X: DataFrame) -> DataFrame:
        """Group rare levels together into a new 'rare' level.

        Parameters
        ----------
        X : DataFrame
            Data to with catgeorical variables to apply rare level grouping to.

        Returns
        -------
        X : DataFrame
            Transformed input X with rare levels grouped for into a new rare level.

        Examples
        --------
        ```pycon
        >>> import polars as pl

        >>> transformer = GroupRareLevelsTransformer(
        ...     columns="a",
        ...     cut_off_percent=0.5,
        ...     rare_level_name="rare_level",
        ... )

        >>> test_df = pl.DataFrame({"a": ["x", "x", "y"], "b": ["w", "z", "z"]})

        >>> _ = transformer.fit(test_df)

        >>> transformer.transform(test_df)
        shape: (3, 2)
        ┌────────────┬─────┐
        │ a          ┆ b   │
        │ ---        ┆ --- │
        │ str        ┆ str │
        ╞════════════╪═════╡
        │ x          ┆ w   │
        │ x          ┆ z   │
        │ rare_level ┆ z   │
        └────────────┴─────┘

        ```

        """
        X = BaseTransformer.transform(self, X, return_native_override=False)
        X = _convert_dataframe_to_narwhals(X)

        schema = X.collect_schema()

        self._check_column_types(schema)

        self.check_is_fitted(["non_rare_levels"])

        str_cols = [col for col in self.columns if isinstance(schema[col], nw.String)]
        cat_enum_cols = [
            col
            for col in self.columns
            if isinstance(schema[col], (nw.Categorical, nw.Enum))
        ]

        group_str_cols_expr = rare_encode_str_columns(
            cols=str_cols,
            non_rare_levels=self.non_rare_levels,
            unseen_levels_to_rare=self.unseen_levels_to_rare,
            training_data_levels=self.training_data_levels,
            rare_level_name=self.rare_level_name,
        )

        group_cat_enum_cols_expr = rare_encode_categorical_or_enum_columns(
            cols=cat_enum_cols,
            non_rare_levels=self.non_rare_levels,
            unseen_levels_to_rare=self.unseen_levels_to_rare,
            training_data_levels=self.training_data_levels,
            rare_level_name=self.rare_level_name,
        )

        group_exprs = [
            *group_cat_enum_cols_expr,
            *group_str_cols_expr,
        ]

        X = (
            X.with_columns(
                *group_exprs,
            )
            if group_exprs
            else X
        )

        return _return_narwhals_or_native_dataframe(X, self.return_native)
