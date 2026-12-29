import datetime as dt

import pandas as pd
import pytest
from beartype.roar import BeartypeCallHintParamViolation

from tests.base_tests import (
    ColumnStrListInitTests,
    EmptyColumnsFitTransformPassTests,
    GenericTransformTests,
    OtherBaseBehaviourTests,
)
from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    assert_frame_equal_dispatch,
    dataframe_init_dispatch,
)
from tubular.dates import ToDatetimeTransformer


class TestInit(
    ColumnStrListInitTests,
):
    """Generic tests for transformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseDatetimeTransformer"

    def test_time_format_type_error(self):
        """Test that an exception is raised for bad time_zone arg."""
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            ToDatetimeTransformer(column="a", time_format=1)

    def test_warning_for_none_time_format(self):
        "test appropriate warning raised when time_format not provided"

        with pytest.warns(
            UserWarning,
            match="time_format arg has not been provided, so datetime format will be inferred",
        ):
            ToDatetimeTransformer(columns=["a"])


class TestTransform(GenericTransformTests):
    """Tests for BaseDatetimeTransformer.transform."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseDatetimeTransformer"

    def expected_df_1(self, library="pandas"):
        """Expected output for test_expected_output."""

        df_dict = {
            "a": [
                # ignore the rule that insists on timezones for following,
                # as complicates tests and lack of tz is not meaningful here
                dt.datetime(1950, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(1960, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2000, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2001, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                None,
                dt.datetime(2010, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
            ],
            "b": [
                dt.datetime(2001, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                None,
                dt.datetime(2002, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2004, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                None,
                dt.datetime(2010, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
            ],
            "c": [
                dt.datetime(2025, 2, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(1996, 4, 3),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2023, 12, 3),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(1980, 8, 20),  # ruff: ignore[call-datetime-without-tzinfo]
                None,
                None,
            ],
            "d": [
                dt.datetime(2020, 5, 3),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(1990, 10, 2),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2004, 11, 5),  # ruff: ignore[call-datetime-without-tzinfo]
                None,
                None,
                dt.datetime(1997, 9, 5),  # ruff: ignore[call-datetime-without-tzinfo]
            ],
            "e": [
                dt.datetime(2020, 1, 1, 0, 0, 0),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2021, 2, 2, 1, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2022, 3, 3, 2, 2, 2),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2023, 4, 4, 3, 3, 3),  # ruff: ignore[call-datetime-without-tzinfo]
                dt.datetime(2024, 5, 5, 4, 4, 4),  # ruff: ignore[call-datetime-without-tzinfo]
                None,
            ],
        }

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        # prior to pandas 3, default time unit is ns
        # so edit df to match
        THREE = 3
        PANDAS_3_PLUS = int(pd.__version__.split(".")[0]) >= THREE
        if (library == "pandas") and (not PANDAS_3_PLUS):
            for col in df:
                df[col] = df[col].dt.as_unit("ns")

        return df

    def create_to_datetime_test_df(self, library="pandas"):
        """Create DataFrame to be used in the ToDatetimeTransformer tests."""

        df_dict = {
            "a": ["1950", "1960", "2000", "2001", None, "2010"],
            "b": ["2001", None, "2002", "2004", None, "2010"],
            "c": ["01/02/2025", "03/04/1996", "03/12/2023", "20/08/1980", None, None],
            "d": ["03/05/2020", "02/10/1990", "05/11/2004", None, None, "05/09/1997"],
            "e": [
                "01/01/2020 00:00:00",
                "02/02/2021 01:01:01",
                "03/03/2022 02:02:02",
                "04/04/2023 03:03:03",
                "05/05/2024 04:04:04",
                None,
            ],
        }

        return dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "library",
        ["pandas", "polars"],
    )
    @pytest.mark.parametrize(
        ("columns", "time_format"),
        [
            (["a", "b"], "%Y"),
            (["c", "d"], "%d/%m/%Y"),
            (["e"], None),
        ],
    )
    @pytest.mark.parametrize("from_json", [True, False])
    def test_expected_output_year_parsing(
        self, library, columns, time_format, from_json, lazy
    ):
        """Test input data is transformed as expected."""

        df = self.create_to_datetime_test_df(library=library)
        expected = self.expected_df_1(library=library)

        transformer = ToDatetimeTransformer(
            columns=columns,
            time_format=time_format,
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer = _handle_from_json(transformer, from_json)

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy))

        assert_frame_equal_dispatch(
            expected[columns],
            _collect_frame(df_transformed, lazy)[columns],
        )


class TestOtherBaseBehaviour(
    OtherBaseBehaviourTests,
    EmptyColumnsFitTransformPassTests,
):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ToDatetimeTransformer"
