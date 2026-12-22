.. tubular documentation master file, created by
   sphinx-quickstart on Mon Apr  7 13:47:38 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to tubular's documentation!
===================================

tubular implements feature engineering and pre-processing steps for tabular
data, as scikit-learn compatible transformers that work on both pandas and
polars dataframes.

.. toctree::
   :maxdepth: 1
   :caption: User guide

   Getting started <getting_started>
   Choosing a transformer <transformers>
   DataFrame backends <backends>
   Pipelines and saving to JSON <pipelines>
   Validation philosophy <validation>
   Live and single row scoring <live_scoring>

.. toctree::
   :maxdepth: 2
   :caption: Reference

   API Documentation <tubular>
   Live scoring <live_scoring>

.. toctree::
   :maxdepth: 1
   :caption: Project

   Changelog <changelog>
   Contributing <contributing>
   Testing approach <testing>
   Code of Conduct <code-of-conduct>


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
