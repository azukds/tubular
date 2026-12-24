"""Generic typehints used throughout package."""

from enum import Enum
from typing import Annotated

import narwhals as nw
import pandas as pd
import polars as pl
from beartype.vale import Is

DataFrame = pd.DataFrame | pl.DataFrame | pl.LazyFrame | nw.DataFrame | nw.LazyFrame

NarwhalsFrame = nw.DataFrame | nw.LazyFrame

Series = pd.Series | pl.Series | nw.Series

LazyFrame = pl.LazyFrame | nw.LazyFrame

NumericTypes = [
    nw.Int8,
    nw.Int16,
    nw.Int32,
    nw.Int64,
    nw.Float64,
    nw.Float32,
    nw.UInt8,
    nw.UInt16,
    nw.UInt32,
    nw.UInt64,
    nw.UInt128,
]

# needed as by default beartype will just randomly sample to type check elements
# and we want consistency
ListOfStrs = Annotated[
    list,
    Is[lambda list_arg: all(isinstance(l_value, str) for l_value in list_arg)],
]

NonEmptyListOfStrs = Annotated[list[str], Is[lambda list_arg: len(list_arg) > 0]]

# Note: the fixed length list types below also allow empty lists. This is so
# transformers whose outputs depend on all of their columns can be reduced to
# no columns by select (and rebuilt from json), at which point they do nothing.
ListOfOneStr = Annotated[
    list[str],
    Is[lambda list_arg: len(list_arg) in {0, 1}],  # 0 allowed, see note
]

ListOfTwoStrs = Annotated[
    list[str],
    Is[lambda list_arg: len(list_arg) in {0, 2}],
]

ListOfThreeStrs = Annotated[
    list[str],
    Is[lambda list_arg: len(list_arg) in {0, 3}],
]

ListOfMoreThanOneStrings = Annotated[
    list[str],
    Is[lambda list_arg: len(list_arg) > 1],
]

Number = int | float

PositiveNumber = Annotated[
    int | float,
    Is[lambda v: v > 0],
]

PositiveInt = Annotated[int, Is[lambda i: i >= 0]]

FloatBetweenZeroOne = Annotated[float, Is[lambda i: (i > 0) & (i < 1)]]

StrictlyPositiveInt = Annotated[int, Is[lambda i: i >= 1]]

GenericKwargs = Annotated[
    dict[str, int | float | str | list[int] | list[str] | list[float]],
    Is[lambda dict_arg: all(isinstance(key, str) for key in dict_arg)],
]


class TimeUnitsOptions(str, Enum):
    """Enumeration of time unit options."""

    DAYS = "D"
    HOURS = "h"
    MINUTES = "m"
    SECONDS = "s"


TimeUnitsOptionsStr = Annotated[
    str,
    Is[lambda s: s in TimeUnitsOptions._value2member_map_],
]


class FloatTypeOptions(Enum):
    """Options for float dtypes."""

    Float32 = "Float32"
    Float64 = "Float64"


FloatTypeAnnotated = Annotated[
    str,
    Is[lambda dtype: dtype in FloatTypeOptions._value2member_map_],
]

PANDAS_NULLABLE_TYPES = [
    pd.Int8Dtype,
    pd.Int16Dtype,
    pd.Int32Dtype,
    pd.Int64Dtype,
    pd.UInt8Dtype,
    pd.UInt16Dtype,
    pd.UInt32Dtype,
    pd.UInt64Dtype,
    pd.Float32Dtype,
    pd.Float64Dtype,
    pd.BooleanDtype,
    pd.StringDtype,
]
