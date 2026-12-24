Filtering pipelines for features
================================

Feature selection is often done with a large pipeline that creates many
candidate features. Once you have decided which features you want, you rarely
want to run every step in production.
:func:`~tubular.pipeline.filter_pipeline_for_features` slims a fitted pipeline
down so it only produces the features you ask for, without rewriting it by hand.
This also lets you **save a slimmed down pipeline to JSON**: filter the fitted
pipeline, then dump the smaller pipeline to JSON for production (see
`Saving a slimmed down pipeline to JSON`_). Note this has to be done on the
fitted pipeline itself, not on one loaded back from JSON.

Basic usage
-----------

.. code-block:: python

   import polars as pl
   from sklearn.pipeline import Pipeline
   from tubular.imputers import MeanImputer
   from tubular.numeric import DifferenceTransformer, RatioTransformer
   from tubular.pipeline import filter_pipeline_for_features

   df = pl.DataFrame({"a": [1, 2, None], "b": [4, 5, 6]})

   pipeline = Pipeline(
       [
           ("difference", DifferenceTransformer(columns=["a", "b"])),
           ("ratio", RatioTransformer(columns=["a", "b"])),
           ("imputer", MeanImputer(columns=["a_minus_b", "a_divided_by_b"])),
       ]
   ).fit(df)

   filtered = filter_pipeline_for_features(pipeline, ["a", "a_minus_b"])
   # Pipeline(steps=[('difference', DifferenceTransformer(columns=['a', 'b'])),
   #                 ('imputer', MeanImputer(columns=['a_minus_b']))])

The ratio step is dropped entirely, because nothing requested depends on it,
and the imputer is trimmed to only handle ``a_minus_b``.

Saving a slimmed down pipeline to JSON
--------------------------------------

A common workflow is to fit a large feature selection pipeline, decide which
features you need, and then save only what is required for production. Because
:func:`~tubular.pipeline.filter_pipeline_for_features` returns an ordinary
pipeline, you can pass the result straight to
:func:`~tubular.pipeline.dump_pipeline_to_json`. The unneeded steps, and the
unneeded columns and learned state within the remaining steps, are not written
to the JSON at all. Filter the pipeline you fitted, before dumping it:

.. code-block:: python

   import polars as pl
   from sklearn.pipeline import Pipeline
   from tubular.imputers import MeanImputer
   from tubular.numeric import DifferenceTransformer, RatioTransformer
   from tubular.pipeline import (
       dump_pipeline_to_json,
       filter_pipeline_for_features,
       load_pipeline_from_json,
   )

   df = pl.DataFrame({"a": [1, 2, None], "b": [4, 5, 6]})

   pipeline = Pipeline(
       [
           ("difference", DifferenceTransformer(columns=["a", "b"])),
           ("ratio", RatioTransformer(columns=["a", "b"])),
           ("imputer", MeanImputer(columns=["a_minus_b", "a_divided_by_b"])),
       ]
   ).fit(df)

   full_json = dump_pipeline_to_json(pipeline)
   list(full_json)  # ['difference', 'ratio', 'imputer']

   slim_json = dump_pipeline_to_json(
       filter_pipeline_for_features(pipeline, ["a", "a_minus_b"])
   )
   list(slim_json)  # ['difference', 'imputer']

   # the slim JSON loads and transforms as normal
   load_pipeline_from_json(slim_json).transform(df)

How it works
------------

The pipeline is walked backwards. For each step:

1. The step's outputs that are still needed are found using
   ``get_features_out_lineage()``, which maps each output feature to the input
   columns it depends on.
2. If none of the step's outputs are needed, the step is dropped.
3. Otherwise the inputs behind those outputs are added to the set of needed
   columns (so earlier steps know to produce them), and the step is trimmed
   with ``select()`` to just the needed outputs.

The original pipeline is not modified; a deep copy is filtered and returned.

Things to be aware of
---------------------

- The pipeline should already be **fitted**. Filtering an unfitted pipeline is
  not currently supported.
- Requested features that no step produces are assumed to be raw input
  columns, and are passed through untouched. This means **a mistyped feature
  name will not raise an error**.
- Pipelines **loaded from JSON cannot be re-exported**. Filtering one works, and
  the result can be used to ``transform``, but ``dump_pipeline_to_json`` raises a
  ``RuntimeError`` because transformers rebuilt from JSON only support
  ``transform``. To slim down a saved pipeline, filter the original fitted
  pipeline and dump it again.
- Each step must be its own transformer instance. If two steps share one
  instance, filtering raises a ``ValueError``, since narrowing one step would
  silently change the other.
- Steps set to ``None`` or ``"passthrough"`` (as sklearn allows) do nothing, so
  are always dropped.
- If every requested feature is a raw input column, the returned pipeline is a
  no-op (a single step named ``"passthrough"``, which can still be dumped to JSON).

Supporting filtering in custom transformers
-------------------------------------------

Filtering relies on two methods on :class:`~tubular.base.BaseTransformer`:

``get_features_out_lineage()``
    Returns a ``dict`` mapping output features to the input features they depend
    on. The default assumes outputs have the same names as ``self.columns``;
    transformers that create new columns (for example ``DifferenceTransformer``
    producing ``a_minus_b``) override it.

``select(features)``
    Edits the transformer in place to only create the given output features.
    The default drops unneeded entries from ``self.columns``. Transformers with
    per-column learned state or per-column arguments should override it to
    prune those too.
