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

Bad values in transform are output as None
------------------------------------------

Rather than raising a value based error (e.g. dividing by 0) for a given row,
transformers build expressions which select these rows and assign them to
None. Cases which a transformer misses will go through the backend library's
handling, e.g. raising a polars error.

For example, ``RatioTransformer`` outputs null where the divisor is zero,
rather than raising or returning infinity:

.. code-block:: python

   import polars as pl
   from tubular.numeric import RatioTransformer

   df = pl.DataFrame({"a": [1.0, 4.0], "b": [2.0, 0.0]})

   RatioTransformer(columns=["a", "b"]).transform(df)
   # a_divided_by_b: [0.5, null]

The reason for this approach is that value level checks cannot be run on lazy
frames without computing them. Scanning the data up front would force an
evaluation that defeats the point of lazy execution, and would make behaviour
differ between eager and lazy inputs.

In practice this means:

- it may be wise to place imputer steps late in your pipeline, to pick up any
  nulls that appear from bad values in earlier steps
- how a transformer treats awkward values, such as division by zero, is
  described in its API documentation

Bad values during fit are filtered out lazily
---------------------------------------------

During fit, transformers build *expressions* describing the valid rows and
filter with them. Because these are just expressions in the query, they are
evaluated lazily with everything else, so the behaviour is identical for eager
and lazy inputs and no extra pass over the data is forced.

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
