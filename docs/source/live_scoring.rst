Live and single row scoring
===========================

``transform`` is designed for batch use: each call validates the input (see
:doc:`validation`), copies and checks the data, and then applies the step. For
scoring a single row, or a handful of rows, at request time in a live service,
that fixed overhead can dominate the actual work.

The suggested approach for latency-sensitive scoring is to skip ``transform``
altogether. Fit and (optionally) save your pipeline as usual, then at startup
extract the expressions each transformer would apply, and at request time apply
them directly with ``with_columns``.

.. code-block:: python

   import narwhals as nw
   import polars as pl
   from sklearn.pipeline import Pipeline
   from tubular.imputers import MedianImputer
   from tubular.numeric import DifferenceTransformer

   train_df = pl.DataFrame({"a": [1.0, None, 3.0], "b": [4.0, 5.0, 6.0]})

   pipeline = Pipeline(
       [
           ("impute", MedianImputer(columns=["a"])),
           ("difference", DifferenceTransformer(columns=["b", "a"])),
       ]
   ).fit(train_df)

   # once, at startup: one list of expressions per step, in pipeline order
   step_expressions = [step.get_transform_exprs() for _, step in pipeline.steps]


   def score(row: pl.DataFrame) -> pl.DataFrame:
       """Apply the fitted steps to incoming rows, with no validation."""
       df = nw.from_native(row)
       for expressions in step_expressions:
           df = df.with_columns(*expressions)
       return df.to_native()


   # per request
   score(pl.DataFrame({"a": [None], "b": [10.0]}))

**Be aware, no checks are run.** ``get_transform_exprs`` bypasses everything ``transform``
  does, including the schema checks. If a column is missing or has the wrong
  dtype you will get whatever error (or result) the dataframe library produces,
  so make sure the incoming data has the expected schema, for example by
  validating at your service boundary, or by comparing against the schema of
  your training data in tests. This is what makes it maximally fast.
