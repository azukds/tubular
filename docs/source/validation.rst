Validation philosophy
=====================

tubular splits input checking into two kinds, based on what can be checked
without computing the data.

Schema checks happen at ingress
-------------------------------

Transformers check the *schema* of the data they are given when ``fit`` or
``transform`` is called, before doing any work. This covers things like:

- the columns a transformer was configured with are present in the data
- those columns have a suitable dtype (for example, numeric operations require
  numeric columns)

A schema is known up front, even for polars ``LazyFrame`` inputs, so these checks
are cheap and work the same for pandas, polars and lazy frames. Problems are
reported immediately with a message naming the transformer and columns, rather
than part way through a pipeline:

.. code-block:: python

   import polars as pl
   from tubular.numeric import DifferenceTransformer

   df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})

   try:
       DifferenceTransformer(columns=["a", "b"]).transform(df)
   except TypeError as error:
       print(error)  # the columns are not numeric

   try:
       DifferenceTransformer(columns=["a", "c"]).transform(df)
   except ValueError as error:
       print(error)  # column "c" is not in the data

Value level checks are left to the dataframe library
-----------------------------------------------------

Checks that depend on the *values* in the data, for example whether a divisor
contains zeros, are **not** done by tubular. They are left to the underlying
library (polars or pandas), which will raise, or return nulls or infinities,
according to its own rules.

The reason is that value level checks cannot be run on lazy frames without
computing them. Scanning the data up front would force an evaluation that
defeats the point of lazy execution, and would make behaviour differ between
eager and lazy inputs. Leaving these to the backend means a transformer behaves
the same however the data is held, and errors surface at the point the data is
computed.

In practice this means:

- if your data may contain values an operation cannot handle, validate or clean
  it before it reaches tubular (or add your own check to your pipeline), with the
  exception of values which would skew what is learned in ``fit``, see below
- how a transformer treats awkward values, such as division by zero, is
  described in its API documentation
- an error from polars or pandas is expected behaviour for such cases, rather
  than a gap in tubular's validation

Bad values during fit are filtered out lazily
---------------------------------------------

The one place tubular does act on values is ``fit``, where learned statistics
(means, medians, quantiles and so on) must not be skewed by rows that cannot
sensibly contribute. Rather than scanning the data and raising, fit builds
*expressions* describing the valid rows and filters with them. Because these are
just expressions in the query, they are evaluated lazily with everything else, so
the behaviour is identical for eager and lazy inputs and no extra pass over the
data is forced.

For example, when a ``weights_column`` is given, only rows whose weight is
strictly positive, non-null, not NaN and finite are used. Null values in the
column being summarised are likewise ignored:

.. code-block:: python

   import polars as pl
   from tubular.imputers import MeanImputer

   df = pl.DataFrame(
       {
           "a": [1.0, 3.0, 100.0, 200.0, None],
           "weight": [1.0, 1.0, 0.0, None, 1.0],
       }
   )

   # rows with weight 0 or null weight, and the null value of a, are dropped
   # from the calculation, so the mean is (1 + 3) / 2
   imputer = MeanImputer(columns=["a"], weights_column="weight")
   imputer.fit(df).impute_values_  # {'a': 2.0}

   # same result for a lazy frame
   imputer.fit(df.lazy()).impute_values_  # {'a': 2.0}

Note this filters rather than raises: rows are excluded from what is learned,
and the data passed to ``transform`` is not altered by it. Constructing the
``weights_column`` itself is still schema checked at ingress, as described above.
Set ``verbose=True`` on transformers that support it to be warned when weights
are being filtered.
