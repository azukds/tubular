DataFrame backends
==================

tubular is written with `narwhals <https://narwhals-dev.github.io/narwhals/>`_,
so the same transformer works on `pandas <https://pandas.pydata.org/>`_ and
`polars <https://pola.rs/>`_ dataframes (or polars lazyframes), using the native API of whichever you
pass in.

.. code-block:: python

   import pandas as pd
   import polars as pl
   from tubular.imputers import MedianImputer

   imputer = MedianImputer(columns=["a"])

   pandas_df = pd.DataFrame({"a": [1.0, None, 3.0]})
   polars_df = pl.DataFrame({"a": [1.0, None, 3.0]})

   imputer.fit(pandas_df).transform(pandas_df)  # returns a pandas dataframe
   imputer.fit(polars_df).transform(polars_df)  # returns a polars dataframe
