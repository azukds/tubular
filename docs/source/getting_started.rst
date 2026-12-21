Getting started
===============

Installation
------------

tubular requires Python 3.11 or later.

.. code-block:: bash

   pip install tubular

Your first transformer
----------------------

Every transformer follows the scikit-learn convention: ``fit`` learns anything
needed from the data (some transformers need no fitting), and ``transform``
applies the step.

.. code-block:: python

   import polars as pl
   from tubular.imputers import MedianImputer

   df = pl.DataFrame({"a": [1.0, None, 3.0], "b": [4.0, 5.0, None]})

   imputer = MedianImputer(columns=["a", "b"])
   imputer.fit(df)
   imputer.transform(df)

Transformers that do not learn anything from data, for example
:class:`~tubular.numeric.DifferenceTransformer`, can be used straight away:

.. code-block:: python

   import polars as pl
   from tubular.numeric import DifferenceTransformer

   transformer = DifferenceTransformer(columns=["a", "b"])
   transformer.transform(pl.DataFrame({"a": [5, 7, 9], "b": [1, 2, 3]}))

Using several steps together
----------------------------

Transformers are scikit-learn compatible, so they can be chained in a
:class:`sklearn.pipeline.Pipeline`:

.. code-block:: python

   import polars as pl
   from sklearn.pipeline import Pipeline
   from tubular.imputers import MedianImputer
   from tubular.nominal import OneHotEncodingTransformer

   df = pl.DataFrame({"a": [1.0, None, 3.0], "b": ["x", "y", "x"]})

   pipeline = Pipeline(
       [
           ("impute", MedianImputer(columns=["a"])),
           ("encode", OneHotEncodingTransformer(columns=["b"])),
       ]
   )
   pipeline.fit_transform(df)

Where next?
-----------

- :doc:`transformers` helps you find the right transformer for a task.
- :doc:`backends` explains how pandas and polars inputs are handled.
- :doc:`pipelines` covers fitting, pipelines and saving to JSON.
- :doc:`tubular` is the full API reference.
