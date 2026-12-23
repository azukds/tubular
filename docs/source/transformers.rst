Choosing a transformer
======================

Transformers are grouped into modules by the kind of task they perform. Click
through to the API reference for parameters and runnable examples.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Task
     - Transformers
   * - Imputing missing values
     - :class:`~tubular.imputers.MeanImputer`,
       :class:`~tubular.imputers.MedianImputer`,
       :class:`~tubular.imputers.ModeImputer`,
       :class:`~tubular.imputers.ArbitraryImputer`,
       :class:`~tubular.imputers.NumberImputer`,
       :class:`~tubular.imputers.StringImputer`,
       :class:`~tubular.imputers.CategoricalImputer`,
       :class:`~tubular.imputers.BooleanImputer`,
       :class:`~tubular.imputers.NullIndicator`
   * - Capping and outliers
     - :class:`~tubular.capping.CappingTransformer`,
       :class:`~tubular.capping.OutOfRangeNullTransformer`
   * - Categorical encoding
     - :class:`~tubular.nominal.OneHotEncodingTransformer`,
       :class:`~tubular.nominal.MeanResponseTransformer`,
       :class:`~tubular.nominal.GroupRareLevelsTransformer`,
       :class:`~tubular.nominal.GroupRareStringLevelsTransformer`,
       :class:`~tubular.nominal.GroupRareCategoricalLevelsTransformer`
   * - Mapping values
     - :class:`~tubular.mapping.MappingTransformer`,
       :class:`~tubular.mapping.MapBooleanColumnsTransformer`
   * - Dates and times
     - :class:`~tubular.dates.ToDatetimeTransformer`,
       :class:`~tubular.dates.DateDifferenceTransformer`,
       :class:`~tubular.dates.BetweenDatesTransformer`,
       :class:`~tubular.dates.DatetimeComponentExtractor`,
       :class:`~tubular.dates.DatetimeInfoExtractor`,
       :class:`~tubular.dates.DatetimeSinusoidCalculator`
   * - Numeric operations
     - :class:`~tubular.numeric.DifferenceTransformer`,
       :class:`~tubular.numeric.RatioTransformer`,
       :class:`~tubular.numeric.OneDKmeansTransformer`
   * - Strings
     - :class:`~tubular.strings.LowerCaseTransformer`,
       :class:`~tubular.strings.RemoveCharactersTransformer`,
       :class:`~tubular.strings.StringContainsTransformer`,
       :class:`~tubular.strings.ExtractStringComponentsTransformer`
   * - Comparisons and conditionals
     - :class:`~tubular.comparison.CompareTwoColumnsTransformer`,
       :class:`~tubular.comparison.WhenThenOtherwiseTransformer`
   * - Aggregations
     - :class:`~tubular.aggregations.AggregateColumnsOverRowTransformer`,
       :class:`~tubular.aggregations.AggregateRowsOverColumnTransformer`
   * - Column housekeeping
     - :class:`~tubular.misc.ColumnDtypeSetter`,
       :class:`~tubular.misc.RenameColumnsTransformer`,
       :class:`~tubular.misc.SetValueTransformer`
