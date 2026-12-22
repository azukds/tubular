Pipelines and saving to JSON
============================

Fitting
-------

Call ``fit(X, y)`` to learn state from training data, then ``transform(X)`` on
any data with the same columns. ``y`` is only used by transformers that need a
response (for example :class:`~tubular.nominal.MeanResponseTransformer`); other
transformers accept and ignore it so they work inside a scikit-learn
:class:`~sklearn.pipeline.Pipeline`.

Saving and loading with JSON
----------------------------

Transformers and pipelines can be saved as plain JSON, rather than pickled:

.. code-block:: python

   import polars as pl
   from sklearn.pipeline import Pipeline
   from tubular.imputers import MeanImputer, MedianImputer
   from tubular.pipeline import dump_pipeline_to_json, load_pipeline_from_json

   df = pl.DataFrame({"a": [1, 5], "b": [10, None]})

   pipeline = Pipeline(
       [
           ("median", MedianImputer(columns=["b"])),
           ("mean", MeanImputer(columns=["b"])),
       ]
   ).fit(df)

   pipeline_json = dump_pipeline_to_json(pipeline)
   reloaded = load_pipeline_from_json(pipeline_json)
   reloaded.transform(df)

For a single transformer use ``to_json()`` and ``from_json()``.
