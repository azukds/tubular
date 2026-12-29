Changelog
=========

Notes on Versioning Approach
----------------------------

This changelog follows the great advice from https://keepachangelog.com/.

Each section will have a title of the format ``X.Y.Z (YYYY-MM-DD)`` giving the version of the package and the date of release of that version. Unreleased changes i.e. those that have been merged into `main` (e.g. with a .dev suffix) but which are not yet in a new release (on pypi) are added to the changelog but with the title ``X.Y.Z (unreleased)``. Unreleased sections can be combined when they are released and the date of release added to the title.

Prior to version 2.*, tubular versioning practices were not consistent. Going forwards, we would like developers to stick to semantic versioning rules, described below.

Semantic versioning follows a pattern of MAJOR.MINOR.PATCH where each part represents a specific type of change:

- MAJOR: Incremented for incompatible API changes.

- MINOR: Incremented for added functionality in a backward-compatible manner.

- PATCH: Incremented for backward-compatible bug fixes.

This structure allows developers and users to understand the potential impact of updating to a new version at a glance.

We use the tags:
- feat: new or improved functionality
- bug: fix to existing functionality
- chore: minor improvements to repo health

Each individual change should have a link to the pull request after the description of the change.

8.0.0 (unreleased)
-------------------
Changed
^^^^^^^
- chore: overhauled docs: added getting started, transformer guide, backends and pipelines pages, fixed docstring rendering (~1250 sphinx warnings to 0), docs now install from the ``docs`` dependency group in ``pyproject.toml`` (replacing ``docs/requirements.txt``) and are built with warnings as errors in CI, and the README/docs python examples are now run as tests
- feat: added MapBooleanColumnsTransformer with tests
- bugfix: partial mappings from boolean->string has inconsistency issues for single rows,
  so this has been banned
- feat: added MapStringColumnsTransformer with tests
- bugfix: dataframe_init_dispatch had type issue with falsey values, e.g. [False, None]->string type instead of bool
- bugfix: mapping has issues for cases like {"a": None, None:True}, as the "a" mapping happens first and then gets fill_null'd to True. Updated to ban this case, and added init test for this.
- feat: added benchmark speed tests for GroupRareStringLevelsTransformer and GroupRareCategoricalLevelsTransformer (`#830 <https://github.com/azukds/tubular/pull/830>`_)
- bugfix: Banned mapping from pandas string type to boolean columns, as it has issues preserving nullability.
- chore: added AI contribution policy to contributing.rst
- feat: various recommended security changes
- chore: raised minimum supported sklearn version, due to CVE
- chore: dependabot updates to CI package versions
- feat: added .select and .get_features_out_lineage methods to aid in filtering pipelines `#574 <https://github.com/azukds/tubular/issues/574>`_
- bugfix: due to typo ToDatetimeTransformer was not running OtherBaseBehaviour tests, fixed this
- bugfix: CompareTwoColumnsTransformer.get_feature_names_out now returns the column it creates (e.g. ['a>b']), rather than the input columns (`#836 <https://github.com/azukds/tubular/pull/836>`_)
- feat: BaseGenericDateTransformer and BaseDatetimeTransformer now raise a TypeError for get_feature_names_out (previously returned the input columns), get_features_out_lineage and select, as these methods only make sense for child classes (`#836 <https://github.com/azukds/tubular/pull/836>`_)
- feat: MeanResponseTransformer.get_feature_names_out now requires the transformer to be fitted whenever ``level`` is set (previously worked unfitted for a list of levels). For level='all', names are now ordered by column then level (previously sorted across all names), and fit now sorts the response levels so this is deterministic (`#836 <https://github.com/azukds/tubular/pull/836>`_)
- feat: CompareTwoColumnsTransformer, DifferenceTransformer, RatioTransformer, DateDifferenceTransformer, BetweenDatesTransformer and OneDKmeansTransformer now accept empty columns (previously an init error) and do nothing, so that select can remove all of their features (`#836 <https://github.com/azukds/tubular/pull/836>`_)
- feat: OneDKmeansTransformer.transform now raises a NotFittedError if not fitted (previously an AttributeError) (`#836 <https://github.com/azukds/tubular/pull/836>`_)
- bugfix: NullIndicator.get_feature_names_out now returns the columns it creates (e.g. ['a_nulls']), rather than the input columns (`#836 <https://github.com/azukds/tubular/pull/836>`_)
- chore: removed the README feature table, as every transformer now supports all features, along with its generator script, pre-commit hook, CI job and dependency group. Added a test that all registered transformers support all features instead
- chore: remove new_column_name arg from remaining transformers (BetweenDatesTransformer, DateDifferenceTransformer, OneDKmeansTransformer)
- chore: enabled E501 (line too long) lint for mapping.py (`#842 <https://github.com/azukds/tubular/pull/842>`_)
- feat: removed ``verbose`` from transformers and ``to_json``. ``BaseTransformer`` prints now use ``logging``, and warnings it gated are always raised (the invalid weights warning only when ``weights_column`` is given) (`#844 <https://github.com/azukds/tubular/pull/844>`_)
- chore: raised the CI benchmark fail limit from 5% to 10%, to reduce noisy failures (`#846 <https://github.com/azukds/tubular/issues/846>`_)
- chore: dependabot updates to python dependencies (ruff 0.17.8, auto-walrus 0.4.1, pytest-cov and others), with lint fixes for newly stable ruff rules: ``noqa`` -> ``ruff: ignore``, rule names rather than codes in ruff config, and ``import datetime as dt`` in tests (`#851 <https://github.com/azukds/tubular/pull/851>`_)
- chore: fixed ``assert ~any(...)`` warning checks in the mapping function tests, which could never fail (`#849 <https://github.com/azukds/tubular/pull/849>`_)
- chore: replaced ``get_all_classes`` in the test conftest with ``CLASS_REGISTRY`` (`#850 <https://github.com/azukds/tubular/pull/850>`_)

7.2.0 (10/12/2026)
-------------------
Changed
^^^^^^^
- feat: CompareTwoColumnsTransformer now supports string column comparisons
- bugfix: preserve numeric mapping keys across JSON round trips `#757 <https://github.com/azukds/tubular/issues/757>`_
- feat: added benchmark speed tests for the dates file (`#825 <https://github.com/azukds/tubular/pull/825>`_)
- chore: enable e501 ruff rule for capping.py
- chore: enable e501 ruff rule for imputers.py

7.1.0 (04/12/2026)
-------------------
Changed
^^^^^^^
- feat: added extra ruff checks for PRs in CI
- feat: allow dictionary of cut-off percent values per column in GroupRareStringLevelsTransformer and GroupRareCategoricalLevelsTransformer

7.0.0 (03/12/2026)
-------------------
Changed
^^^^^^^
- fix: cast weights to float64 and break ties deterministically in weighted quantile calculations so ``CappingTransformer`` produces consistent results across pandas, polars, and row orderings (`#816 <https://github.com/azukds/tubular/pull/816>`_)
- feat: split GroupRareLevelsTransformer into type specific GroupRareStringLevelsTransformer and GroupRareCategoricalLevelsTransformer, built on new BaseGroupRareLevelsTransformer with `get_transform_exprs` methods
- chore: deprecated GroupRareLevelsTransformer
- bugfix: updated GroupRareLevelsTransformer/GroupRareCategoricalLevelsTransformer to return categorical type columns, as returning Enums was broken for unseen levels, and these are hard to handle in the new function based setup.
- feat: added benchmark speed tests for the imputers file
- feat: added benchmark speed tests for the aggregations file
- feat: added benchmark speed tests for the capping file
- fix: get_transform_exprs now always returns a list of expressions (CompareTwoColumnsTransformer, DateDifferenceTransformer, BetweenDatesTransformer, DifferenceTransformer, RatioTransformer)
- feat: added benchmark speed tests for the comparison file
- feat: added benchmark speed tests for the numeric file
- chore: enabled e501 ruff rule for mixins.py and _utils.py
- chore: enabled e501 ruff rule for dates.py
- feat: added benchmark speed tests for the misc file
- feat: added benchmark speed tests for the nominal file
- feat: added benchmark speed tests for the strings file (`#814 <https://github.com/azukds/tubular/pull/814>`_)
- chore: deprecated OneDKmeansTransformer
- chore: enabled e501 ruff rule for nominal.py

6.2.0 (27/11/2026)
-------------------
Changed
^^^^^^^
- bug: match fitted mean response mappings to the configured output precision (`#805 <https://github.com/azukds/tubular/pull/805>`_)
- feat: setup codecov in CI and readme
- feat: added blocking CI check for changelog edits on PRs
- chore: enabled E501 ruff rule on numeric.py and strings.py
- chore: deprecated DatetimeInfoExtractor
- feat: allow bool columns in aggregation transformers

6.1.0 (23/11/2026)
-------------------
Changed
^^^^^^^
- chore: tidied up github actions workflow
- feat: added github actions step to check that uv.lock is in sync with repo
- feat: turned off pandas<3 version cap
- chore: removed test-aide from the env

6.0.0 (20/11/2026)
-------------------
Changed
^^^^^^^
- chore: switched codespaces and github actions to use pyproject.toml for env, removed req.text file
- feat: added min/max version testing in github actions
- chore: removed cap on polars version

5.0.0 (19/11/2026)
-------------------
Changed
^^^^^^^
- feat: removed the period component in the output column names for DatetimeSinusoidCalculator

4.1.1 (10/11/2026)
-------------------
Changed
^^^^^^^
- chore: updated black on dependabot recommendation
- bugfix: remove beartype from GroupRareLevelsTransformer._check_str_like_columns due to compatibility issue `#772 <https://github.com/azukds/tubular/issues/772>`_

4.1.0 (23/09/2026)
-------------------
Changed
^^^^^^^
- bugfix: allow np ints in mean response encoder

4.0.1 (14/08/2026)
-------------------
Changed
^^^^^^^
- bugfix: registered new imputer classes

4.0.0 (14/08/2026)
-------------------
Changed
^^^^^^^
- feat: added get_transform_exprs methods to NullIndicator transformer `#750 <https://github.com/azukds/tubular/issues/750>`_
- feat: added get_transform_exprs methods to BaseImputer `#751 <https://github.com/azukds/tubular/issues/751>`_
- chore: refactored OtherBaseBehaviour test classes to make easier to maintain
- feat: added tests for NumberImputer and made public `#752 <https://github.com/azukds/tubular/issues/752>`_
- feat: added tests for StringImputer and made public `#752 <https://github.com/azukds/tubular/issues/752>`_
- feat: added CategoricalImputer with tests and made public `#752 <https://github.com/azukds/tubular/issues/752>`_
- feat: added private class _EnumImputer, utilised by ArbitraryImputer `#752 <https://github.com/azukds/tubular/issues/752>`_
- chore: deprecated ArbitraryImputer
- feat: added tests for BooleanImputer and made public `#752 <https://github.com/azukds/tubular/issues/752>`_
- chore: refactored GroupRareLevelsTransformer to pave way for splitting into type based classes with `get_transform_exprs` methods.
- bugfix: MappingTransformer issues with all null mappings, or columns with null/nan values
  being mapped to string type.
- chore: refactored MappingTransformer to pave way for splitting into type based classes with
  `get_transform_exprs` methods.
- chore: deleted long term deprecated classes

3.9.0 (17/07/2026)
------------------

Changed
^^^^^^^
- chore: removed drop_original functionality `#557 <https://github.com/azukds/tubular/issues/557>`_
- bugfix: sort dict attributes to ensure consistent json expressions
- chore: added TRY ruleset to ruff config `#510 <https://github.com/azukds/tubular/issues/510>`_
- bugfix: added register decorator to DatetimeComponentExtractor

3.8.4 (25/06/2026)
------------------

Changed
^^^^^^^
- bugfix: fixed error for ArbitraryImputer with Enum dtypes

3.8.3 (24/06/2026)
------------------

Changed
^^^^^^^
- bugfix: ColumnDtypeSetter error for casting strings with null values

3.8.2 (19/06/2026)
------------------

Changed
^^^^^^^
- bugfix: loosen typehint on MRE numerically_encode_columns function

3.8.1 (19/06/2026)
------------------

Changed
^^^^^^^
- bugfix: fix to_json method for MeanResponseTransformer where there are null levels present

3.8.0 (18/06/2026)
------------------

Changed
^^^^^^^
- added get_transform_exprs methods to capping, aggregations, comparison, dates, misc, numeric transformers and OneHotEncodingTransformer

3.7.1 (02/06/2024)
------------------

Changed
^^^^^^^
- bugfix: fix for StringContainsTransformer with regex-like values

3.7.0 (29/05/2026)
------------------

Changed
^^^^^^^
- chore: added register decorator to transformers in comparison file

3.6.0 (26/05/2026)
------------------

Changed
^^^^^^^
- chore: updated polars pins, MappingTransformer broken for <1.21.0
- added StringContainsTransformer to flag if columns contain reference values

3.5.0 (21/05/2026)
------------------

Changed
^^^^^^^
- bugfix: updated pipeline step name handling in pipeline json dumping/loading to pass when step_name!=transformer_name

3.4.0 (13/05/2026)
------------------

Changed
^^^^^^^
- added LowerCaseTransformer and RemoveCharactersTransformer to string module
- added functions module for stateless transforms
- removed narwhals private import from nominal module `#725 <https://github.com/azukds/tubular/issues/725>`_
- added get_transform_exprs methods to capping transformers
- setup get_transform_exprs methods for aggregations/comparison/dates/misc/numeric, and OneHotEncoder/MeanResponseTransformer
- bug: fixed MeanResponseTransformer.fit to accept both lazy X and lazy y `#731 <https://github.com/azukds/tubular/pull/731>`_
- feat: added ExtractStringComponentsTransformer for e.g. pulling out email domains

3.3.0 (30/04/2026)
------------------

Changed
^^^^^^^
- feat: added `check_is_fitted` to all transformers `#494 <https://github.com/azukds/tubular/issues/494>`_
- chore: added python 3.14 on automated testing `#494 <https://github.com/azukds/tubular/issues/494>`_
- converted MeanResponseTransformer to work with lazyframes `#533 <https://github.com/azukds/tubular/issues/533>`_
- updated pytest version on dependabot recommendation

3.2.0 (14/04/2026)
------------------

Changed
^^^^^^^
- refactored ArbitraryImputer into separate type specific subclasses `#527 <https://github.com/azukds/tubular/issues/527>`_
- feat: made GroupRareLevelsTransformer lazyframe compatible `#531 <https://github.com/azukds/tubular/issues/531>`_
- feat: edited dummy unit weight handling to be more lazy friendly
- feat: updated CappingTransformers to work with lazyframes `#704 <https://github.com/azukds/tubular/issues/704>`_
- feat: updated ModeImputer to work with lazyframes `#530 <https://github.com/azukds/tubular/issues/530>`_
- feat: updated MedianImputer to work with lazyframes `#530 <https://github.com/azukds/tubular/issues/530>`_
- feat: converted MeanImputer to work with lazyframes `#530 <https://github.com/azukds/tubular/issues/530>`_
- chore: updated pre commit black version
- chore: updated pygments version on dependabot recommendation
- feat: turned on lazyframe_compatible for BetweenDatesTransformer, and setup lazy tests `#536 <https://github.com/azukds/tubular/issues/536>`_

3.1.0 (20/03/2026)
------------------

Changed
^^^^^^^
- feat: allow suitable transformers to pass with empty columns `#478 <https://github.com/azukds/tubular/issues/478>`_

3.0.0 (19/03/2026)
------------------

Changed
^^^^^^^
- feat: made OneHotEncoder lazyframe compatible `#532 <https://github.com/azukds/tubular/issues/532>`_
- chore: small refactor of BaseCappingTransformer to remove prepare_quantiles method for readability
- chore: bump minimum python to 310, upgrade black for security fix (need for py310 forced a major version upgrade)

2.8.0 (23/02/2026)
------------------

Changed
^^^^^^^
- feat: turned on docstring lints for nominal file
- chore: restricted pandas versions to < 3
- feat: converted WeightsColumnMixin to be lazyframe compatible (new behaviour filters bad weight rows instead of erroring) `#528 <https://github.com/azukds/tubular/issues/528>`_
- feat: converted OrdinalEncoderTransformer fit method to narwhals to enable the changes to WeightsColumnMixin
- feat: added new `check_for_failed_fit` method to relevant fitting transformers. This will be helpful as we move to more of a filtering bad rows rather than erroring approach.
- feat: turned on lazyframe_compatible for DatetimeSinusoidCalculator, and setup lazy tests `#537 <https://github.com/azukds/tubular/issues/537>`_
- feat: added RenameColumnsTransformer `#633 <https://github.com/azukds/tubular/issues/633>`_
- feat: converted ColumnDtypeSetter to narwhals/lazyframe/json

2.7.0 (20/01/2026)
------------------

Changed
^^^^^^^
- feat: turned on lazyframe_compatible for MappingTransformer and base classes, and setup lazy tests for these `#529 <https://github.com/azukds/tubular/issues/529>`_
- added `to_json` method for BaseAggregationTransformer and AggregateColumnsOverRowTransformer `#610 <https://github.com/azukds/tubular/issues/610>`_
- feat: first pass refactor of MeanResponseTransformer `#149 <https://github.com/azukds/tubular/issues/149>`_
- turned on PT ruff ruleset `#114 <https://github.com/azukds/tubular/issues/114>`_
- feat: added two new transformers called WhenThenOtherwiseTransformer and CompareTwoColumnsTransformer
- added `to_json` method for AggregateRowsOverColumnTransformer `#611 <https://github.com/azukds/tubular/issues/611>`_

2.6.0 (19/12/2025)
------------------

Changed
^^^^^^^
- feat: added lazyframe testing for SetValueTransformer, BaseMappingTransformer, NullIndicator, BaseImputer, ArbitraryImputer, ToDatetimeTransformer, DatetimeInfoExtractor, DateDifferenceTransformer, BaseGenericDateTransformer, BaseDatetimeTransformer, AggregateColumnsOverRowTransformer, AggregateRowsOverColumnTransformer, BaseAggregationTransformer, BaseNumericTransformer, DifferenceTransformer, RatioTransformer, DatetimeComponentExtractor `#586 <https://github.com/azukds/tubular/issues/586>`_
- bugfix - tests with staticmethod decorator were not being detected for earlier python versions, have removed this from test files
- feat: add module for serializing and deserializing pipelines `#588 <https://github.com/azukds/tubular/issues/588>`_
- bug: fix issue with ``rare_levels_record_`` attr in to_json method of GroupRareLevelsTransformer

2.5.0 (16/12/2025)
------------------

Changed
^^^^^^^
- turned on beartype for WeightsColumnMixin and associated transformers `#561 <https://github.com/azukds/tubular/issues/561>`_
- feat: added `to_json` method to BaseCappingTransformer to enable dumping transformer state, including init attributes (`capping_values`, `quantiles`, `weights_column`) and fitted attributes (`quantile_capping_values`, `_replacement_values`) `#540 <https://github.com/azukds/tubular/pull/594>`_
- feat: added tests for BaseCappingTransformer to verify correct behaviour when using transformers rebuilt from JSON `#540 <https://github.com/azukds/tubular/pull/594>`_
- chore: set `jsonable` class attribute to True for BaseCappingTransformer  `#540 <https://github.com/azukds/tubular/pull/594>`_
- feat: switched pre-commit for `prek <https://github.com/j178/prek>`_ `#634 <https://github.com/azukds/tubular/issues/634>`_
- feat: added `to_json` method for DatetimeInfoExtractor `#555 <https://github.com/azukds/tubular/issues/555>`_
- bugfix: fixed unhandled error for nulls on GroupRareLevelsTransformer.fit
- feat: added `to_json` method for OneHotEncodingTransformer `#550 <https://github.com/azukds/tubular/issues/550>`_
- turned on ruff PLR rule `#509 <https://github.com/azukds/tubular/issues/509>`_
- feat: added auto generated feature table to readme, to track transform support for e.g. polars/lazyframes/json `#595 <https://github.com/azukds/tubular/issues/595>`_
- feat: added FEATURE_REGISTRY dict maintained by BaseTransformer, which records per-transformer functionality info
- feat: added `deprecated` class attr to deprecated classes, useful to filter them out of e.g. feature table
- feat: added `blacken-docs <https://github.com/adamchainz/blacken-docs>`_ to CI to format code in docstrings/files `#524 <https://github.com/azukds/tubular/issues/524>`_
- feat: turned on jsonable for OutOfRangeNullTransformer `#638 <https://github.com/azukds/tubular/issues/638>`_
- feat: turned on jsonable for  CappingTransformer `#637 <https://github.com/azukds/tubular/issues/637>`_.
- feat: added `to_json` method for ToDatetimeTransformer `#553 <https://github.com/azukds/tubular/issues/553>`_
- feat: added 'to_json' method for OneDKmeansTransformer `#551 <https://github.com/azukds/tubular/issues/551>`_
- bugfix: Fixed issue with OneHotEncodingTransformer when used with wanted_values and unseen levels at transform time

2.4.0 (01/12/2025)
------------------

Changed
^^^^^^^
- turned on DOC lints for remaining classes `#547 <https://github.com/azukds/tubular/issues/547>`_
- turned on D lints for remaining classes `#115 <https://github.com/azukds/tubular/issues/115>`_
- copied optimisations/improvements from #484 into MedianImputer
- feat: added `to_json` method for MeanResponseTransformer `#549 <https://github.com/azukds/tubular/issues/549>`_
- feat: added `to_json` method for `DatetimeSinusoidCalculator` `#556 <https://github.com/azukds/tubular/issues/556>`_
- feat: added `to_json` method for `BetweenDatesTransformer` `#554 <https://github.com/azukds/tubular/issues/554>`_
- feat: added a new transformer called DatetimeComponentExtractor
- bugfix: MappingTransformer was hitting a recursion error for many mappings, adjusted logic to avoid this
- feat: add a decorator to register transformer classes by name `#588 <https://github.com/azukds/tubular/issues/588>`_

2.3.0 (18/11/2025)
------------------

Changed
^^^^^^^

- feat: converted BaseTransformer to support lazyframes, and added lazyframe testing `#535 <https://github.com/azukds/tubular/issues/535>`_
- feat: added lazyframe testing for BaseTransformer
- feat: introduced `lazyframe_compatible` class attr to all transformers
- feat: as part of lazyframe work, transformers no longer error for emptyframes (they just return emptyframes)
- bugfix: MeanResponseTransformer approach was hitting a recursion depth limit error for many levels, have switched to more resilient (and generally better) approach
- chore: add beartype decorator to transformers NullIndicator and SetValueTransformer - #563 <https://github.com/azukds/tubular/issues/563>
- feat: optimisation changes to BaseCappingTransformer `#484 <https://github.com/azukds/tubular/issues/484>`

2.2.0 (11/11/2025)
------------------

Changed
^^^^^^^

- chore: cleanup of ruff rules `#590 <https://github.com/azukds/tubular/issues/590>`_
- feat: added `to_json` method for `SetValueTransformer` `#542 <https://github.com/azukds/tubular/issues/542>`_
- feat: added 'to_json' method for GroupRareLevelsTransformer '#548 <https://github.com/azukds/tubular/issues/548>'
- removed SeparatorColumnMixin `#562 <https://github.com/azukds/tubular/issues/562>`_
- added a new transformer called DatetimeComponentExtractor

2.1.0 (30/10/25)
------------------

Changed
^^^^^^^

- feat: optimisation changes to fit methods in imputers file
- feat: optimisation changes to transform method of NullIndicator
- feat: created _stats and _checks files to store reusable calculation or data validating functions
- feat: converted DropOriginalMixin and associated transformers to beartype
- feat: removed NewColumnNameMixin and converted associated transformers/tests to beartype
- feat: removed TwoColumnMixin and BaseDateTwoColumnTransformer and replaced with beartype
- feat: added `get_feature_names_out` method to all transformers, which gives back list of modified/created features. This follows the sklearn API.
- feat: added `to_json` method for BaseGenericDateTransformer `#540 <https://github.com/azukds/tubular/issues/540>`_
- feat: added `to_json` method for DateDifferenceTransformer `#552 <https://github.com/azukds/tubular/issues/552>`_
- feat: added `to_json` method for BaseMappingTransformer, MappingTransformer `#541 <https://github.com/azukds/tubular/issues/541>`_

2.0.0 (16/10/2025)
------------------

Changed
^^^^^^^

- chore: refactored unit weight handling into method of WeightColumnMixin, tightened up handling
- feat: added AggregateColumnsOverRowTransformer `#385 <https://github.com/azukds/tubular/issues/385>`_
- chore: renamed AggregateRowOverColumnsTransformer to AggregateRowsOverColumnTransformer
- feat: optimisation changes to GroupRareLevelsTransformer fit method
- feat: optimisation changes to DatetimeSinusoidCalculator, added 'return_native_override' argument to DatetimeSinusoidCalculator, reduced with_columns being called many times. `#465 <https://github.com/azukds/tubular/issues/465>`_
- chore: turned on doctest
- chore: deprecated DataFrameMethodTransformer
- chore: added doctest examples for BaseTransformer
- chore: deleted stale example notebooks for BaseTransformer (replaced by doctest) and DataFrameMethodTransformer (deprecated)
- bugfix: updated minimum narwhals version to 1.42.1 in toml, to avoid import issues for IntoDtype
- chore: deprecated transformers that are not being converted to narwhals, and moved to bottom of their files. `#433 <https://github.com/azukds/tubular/issues/433>`_
- chore: edited package init to only advertise non-deprecated transformers (and not base classes)
- chore: added doctests for capping file and deleted stale example notebooks `#501 <https://github.com/azukds/tubular/issues/501>`_
- chore: added doctests for aggregations file `#500 <https://github.com/azukds/tubular/issues/500>`_
- chore: doctests for misc module, deleted old/stale example notebooks `#505  <https://github.com/azukds/tubular/issues/505>`_
- chore: doctests for mapping module, deleted old/stale example notebooks `#504 <https://github.com/azukds/tubular/issues/504>`_
- chore: doctests for numeric module `#507 <https://github.com/azukds/tubular/issues/507>`_
- feat: added to/from json functionality for BaseTransformer and imputers file.
- feat: introduced `jsonable` class attribute across package to control whether json tests run for given class
- feat: introduced _version class attribute that stores package version
- feat: introduced block_from_json decorator to block non-transform related methods for transformers which have been rebuilt from json
- chore: doctests for dates module `#502 <https://github.com/azukds/tubular/issues/502>`_
- chore: doctests for nominal module `#506 <https://github.com/azukds/tubular/issues/506>`_
- chore: doctests for imputers module `#503 <https://github.com/azukds/tubular/issues/503>`_

1.4.8 (03/09/25)
----------------

Changed
^^^^^^^

- feat: optimisation changes to OneHotEncodingTransformer
- feat: optimisation changes to DatetimeSinusoidCalculator, added 'return_native_override' argument to DatetimeSinusoidCalculator, reduced with_columns being called many times. `#465 <https://github.com/azukds/tubular/issues/465>`_
- feat: optimisation changes to AggregateRowsOverColumnTransformer, BaseAggregationTransformer

1.4.7 (21/08/25)
----------------

Changed
^^^^^^^

- feat: narwhalified DatetimeInfoExtractor `#378 <https://github.com/azukds/tubular/issues/378>`_
- feat: optimisations for MeanResponseTransformer, further optimisations for  MappingTransformer `#451 <https://github.com/azukds/tubular/issues/451>`_

1.4.6 (19/08/2025)
------------------

Changed
^^^^^^^

- feat: optimisations for MappingTransformer and BaseMappingTransformerMixin

1.4.5 (19/08/2025)
------------------

Changed
^^^^^^^
- bugfix: updated env to make package importable, added basic test for this
- feat: added BaseAggregationTransformer and AggregateRowOverColumnsTransformer classes in new aggregations module
- narwhalified DatetimeSinusoidCalculator '#425 <https://github.com/azukds/tubular/issues/425>_'
- Added deprecated warning for DateDiffLeapYearTransformer `#244 <https://github.com/azukds/tubular/issues/244>`_
- Added new units 'week', 'fornight', 'lunar_month', 'common_year' and 'custom_days' to DateDifferenceTransformer. The time component will be truncated for these units and for unit 'D'.
- feat: optimisation changes to BaseTransformer and imputers file. Edited to reduce number of copies and type changes from to/from_native calls, and select/with_columns being called many times. `#444 <https://github.com/azukds/tubular/issues/444>`_
- feat: added 'return_native' argument to BaseTransformer to control whether native or narwhals types are returned, and limit type changes. Idea is for this to be rolled out across transformers.
- feat: made creation of copies in BaseTransformer optional, and default to False.
- feat: optimisations to BaseDatetimeTransformer, BaseDateTransformer, DateDifferenceTransformer, DropOriginalMixin, CheckNumericMixin
- feat: optimisation changes to BaseNominalTransformer, reduced select being called many times, added 'return_native_override' argument. `#450 <https://github.com/azukds/tubular/issues/450>`_`
- chore: import narwhals.typing.DType for Github in order to uncap narwhals `#455 <https://github.com/azukds/tubular/issues/455>`
- feat: optimisation changes for GroupRareLevelsTransformer `#446 <https://github.com/azukds/tubular/issues/446>`_
- feat: optimisations to BaseDatetimeTransformer, BaseDateTransformer, DateDifferenceTransformer, DropOriginalMixin
- feat: optimisation changes to BaseNominalTransformer, reduced select being called many times, added 'return_native_override' argument.
- feat: optimisation changes to WeightColumnMixin, combined all weight checks into a single .select call and used narhwals is_nan
- feat: optimisation changes to BaseCappingTransformer, added 'return_native_override' argument to BaseCappingTransformer and BaseNumericTransformer.
- bugfix: make datetime transformers perform checks on only relevant columns

1.4.4 (24/06/2025)
------------------

Changed
^^^^^^^
- narwhalified ToDatetimeTransformer. Also made some usability improvements, e.g. to accept multiple columns `#379 <https://github.com/azukds/tubular/issues/379>`_
- fixed bug with MappingTransformer, BaseMappingTransformerMixin where nullable boolean mappings were being converted to non-nullable booleans
- Working on above, found additional bug with mapping null values.
  Considered removing this functionality, but it is actually needed for
  inverse pipelines. Changed this part of logic to work more like an imputer.

1.4.3 (02/06/2025)
------------------

Changed
^^^^^^^
- narwhalified ArbitraryImputer `#315 <https://github.com/azukds/tubular/issues/315>`_
- narwhalified BetweenDatesTransformer `#377 <https://github.com/azukds/tubular/issues/377>`_
- feat: narwhalified MeanResponseTransformer `373 <https://github.com/azukds/tubular/issues/373>`_
- narhwalify SetValueTransformer `#398 <https://github.com/azukds/tubular/issues/398>`_
- narwhalified DateDifferenceTransformer. `#376 <https://github.com/azukds/tubular/issues/376>`_
- narwhalified DateDiffLeapYearTransformer.
- narwhalified MappingTransformer `#374 <https://github.com/azukds/tubular/issues/374>`_
- added OneDKmeansTransformer. `#406 <https://github.com/azukds/tubular/issues/406>`_
- beartype typechecking for BaseTransformer init method `#417 <https://github.com/azukds/tubular/issues/417>`_
- narwhalified ToDatetimeTransformer. Also made some usability improvements, e.g. to accept multiple columns `#379 <https://github.com/azukds/tubular/issues/379>`_

1.4.2 (18/03/2025)
------------------

Changed
^^^^^^^

- converted OneHotEncodingTransformer to narwhals `#355 <https://github.com/azukds/tubular/issues/355>`_
- updated WeightsColumnMixin to use new narwhals 'is_finite' method
- narwhalified ModeImputer `#321 <https://github.com/azukds/tubular/issues/321>`_
- fixed issues with all null and nullable-bool column handling in dataframe_init_dispatch
- added NaN error handling to WeightColumnMixin
- narwhalified BaseNumericTransformer `#358 <https://github.com/azukds/tubular/issues/358>`_
- narwhalified BaseCappingTransformer `#357 <https://github.com/azukds/tubular/issues/357>`_
- narwhalified CappingTransformer `#361 <https://github.com/azukds/tubular/issues/361>`_
- narwhalified OutOfRangeNullTransformer `#362 <https://github.com/azukds/tubular/issues/362>`_
- narwhalified MeanImputer `#344 https://github.com/azukds/tubular/issues/344_`
- narwhalified BaseGenericDateTransformer. As part of this updated test data handling of date columns
  across repo `#365 <https://github.com/azukds/tubular/issues/365>`_
- narwhalified BaseNumericTransformer `#358 https://github.com/azukds/tubular/issues/358`
- narwhalified DropOriginalMixin `#352 <https://github.com/azukds/tubular/issues/352>`_
- narwhalified BaseMappingTransformer `#367 <https://github.com/azukds/tubular/issues/367>`_
- narwhalified BaseMappingTransformerMixin. As part of this made mapping transformers more type-conscious, they now rely on an input 'return_dtypes' dict arg.`#369 <https://github.com/azukds/tubular/issues/369>`_
- As part of #369, updated OrdinalEncoderTransformer to output Int8 type
- As part of #369, updated NominalToIntegerTransformer to output Int8 type. Removed inverse_mapping functionality, as this is more complicated when transform is opinionated on types.
- narwhalified GroupRareLevelsTransformer. As part of this, had to make transformer more opinionated and refuse columns with nulls (raises an error directing to imputers.) `#372 <https://github.com/azukds/tubular/issues/372>`_
- narwhalified BaseDatetimeTransformer `#375 <https://github.com/azukds/tubular/issues/375>`
- Optional wanted_levels feature has been integrated into the OneHotEncodingTransformer which allows users to specify which levels in a column they wish to encode. `#384 <https://github.com/azukds/tubular/issues/384>`_
- Created unit tests to check if the values provided for wanted_values are as expected and if the output is as expected.
- fix: issue with falsey values not imputing for ArbitraryImputer `#391 <https://github.com/azukds/tubular/issues/391>`_

1.4.1 (02/12/2024)
------------------

Changed
^^^^^^^

- Refactored BaseImputer to utilise narwhals `#314 <https://github.com/azukds/tubular/issues/314>`_
- Converted test dfs to flexible pandas/polars setup
- Converted BaseNominalTransformer to utilise narwhals `#334 <https://github.com/azukds/tubular/issues/334>`_
- narwhalified CheckNumericMixin `#336 <https://github.com/azukds/tubular/issues/336>`_
- Changed behaviour of NearestMeanResponseImputer so that if there are no nulls at fit,
  it warns and has no effect at transform, as opposed to erroring. The error was problematic for e.g.
  lightweight test runs where nulls are less likely to be present.

1.4.0 (2024-10-15)
------------------

Changed
^^^^^^^

- Modified OneHotEncodingTransformer, made an instance of OneHotEncoder and assign it to attribute _encoder `#308 <https://github.com/azukds/tubular/pull/309>`
- Refactored BaseDateTransformer, BaseDateTwoColumnTransformer and associated testing  `#273 <https://github.com/azukds/tubular/pull/273>`_
- BaseTwoColumnTransformer removed in favour of mixin classes TwoColumnMixin and NewColumnNameMixin to handle validation of two columns and new_column_name arguments `#273 <https://github.com/azukds/tubular/pull/273>`_
- Refactored tests for InteractionTransformer  `#283 <https://github.com/azukds/tubular/pull/283>`_
- Refactored tests for StringConcatenator and SeriesStrMethodTransformer, added separator mixin class. `#286 <https://github.com/azukds/tubular/pull/286>`_
- Refactored MeanResponseTransformer tests in new format `#262 <https://github.com/azukds/tubular/pull/262>`_
- refactored build tools and package config into pyproject.toml `#271 <https://github.com/azukds/tubular/pull/271>`_
- set up automatic versioning using setuptools-scm `#271 <https://github.com/azukds/tubular/pull/271>`_
- Refactored TwoColumnOperatorTransformer tests in new format `#274 <https://github.com/azukds/tubular/issues/274>`_
- Refactored PCATransformer tests in new format `#277 <https://github.com/azukds/tubular/issues/277>`_
- Refactored tests for NullIndicator `#301 <https://github.com/azukds/tubular/issues/301>`_
- Refactored BetweenDatesTransformer tests in new format `#294 <https://github.com/azukds/tubular/issues/294>`_
- As part of above, edited dates file transformers to use BaseDropOriginalMixin in transform
- Refactored DateDifferenceTransformer tests in new format. Had to turn off autodefine new_column_name functionality to match generic test expectations. Suggest we look to turn back on in the future. `#296 https://github.com/azukds/tubular/issues/296`
- Refactored DateDiffLeapYearTransformer tests in new format. As part of this had to remove the autodefined new_column_name, as this conflicts with the generic testing. Suggest we look to turn back on in future. `#295 https://github.com/azukds/tubular/issues/295`
- Edited base testing setup for dates file, created new BaseDatetimeTransformer class
- Refactored DatetimeInfoExtractor tests in new format `#297 <https://github.com/azukds/tubular/issues/297>`_
- Refactored DatetimeSinusoidCalculator tests in new format. `#310 <https://github.com/azukds/tubular/issues/310>`_
- fixed a bug in CappingTransformer which was preventing use of .get_params method `#311 <https://github.com/azukds/tubular/issues/311>`_
- Setup requirements for narwhals, remove python3.8 from our build pipelines as incompatible with polars
- Narwhal-ified BaseTransformer `#313 <https://github.com/azukds/tubular/issues/313>`_
- Refactored ToDatetimeTransformer tests in new format `#300 <https://github.com/azukds/tubular/issues/300>`_
- Refactors tests for SeriesDtMethodTransformer in new format. Changed column arg to columns to fit generic format. `#299 <https://github.com/azukds/tubular/issues/299>`_
- Refactored OrdinalEncoderTransformer tests in new format `#330 <https://github.com/azukds/tubular/issues/330>`_
- Narwhal-ified NullIndicator `#319 <https://github.com/azukds/tubular/issues/319>`_
- Narwhal-ified NearestMeanResponseImputer `#320 <https://github.com/azukds/tubular/issues/320>`_
- Narwhal-ified MedianImputer `#317 <https://github.com/azukds/tubular/issues/317>`_


1.3.1 (2024-07-18)
------------------
Changed
^^^^^^^

- Refactored NominalToIntegerTransformer tests in new format `#261 <https://github.com/azukds/tubular/pull/261>`_
- Refactored GroupRareLevelsTransformer tests in new format `#259 <https://github.com/azukds/tubular/pull/259>`_
- DatetimeInfoExtractor.mappings_provided changed from a dict.keys() object to list so transformer is serialisable. `#258 <https://github.com/azukds/tubular/pull/258>`_
- Created BaseNumericTransformer class to support test refactor of numeric file `#266 <https://github.com/azukds/tubular/pull/266>`_
- Updated testing approach for LogTransformer `#268 <https://github.com/azukds/tubular/pull/268>`_
- Refactored ScalingTransformer tests in new format `#284 <https://github.com/azukds/tubular/pull/284>`_


1.3.0 (2024-06-13)
------------------
Added
^^^^^
- Inheritable tests for generic base behaviours for base transformer in `base_tests.py`, with fixtures to allow for this in `conftest.py`
- Split existing input check into two better defined checks for TwoColumnOperatorTransformer `#183 <https://github.com/azukds/tubular/pull/183>`_
- Created unit tests for checking column type and size `#183 <https://github.com/azukds/tubular/pull/183>`_
- Automated weights column checks through a mixin class and captured common weight tests in generic test classes for weighted transformers

Changed
^^^^^^^
- Standardised naming of weight arg across transformers
- Update DataFrameMethodTransformer tests to have inheritable init class that can be used by other test files.
- Moved BaseTransformer, DataFrameMethodTransformer, BaseMappingTransformer, BaseMappingTransformerMixin, CrossColumnMappingTransformer and Mapping Transformer over to the new testing framework.
- Refactored MappingTransformer by removing redundant init method.
- Refactored tests for ColumnDtypeSetter, and renamed (from SetColumnDtype)
- Refactored tests for SetValueTransformer
- Refactored ArbitraryImputer by removing redundant fillna call in transform method. This should increase tubular's efficiency and maintainability.
- Fixed bugs in MedianImputer and ModeImputer where they would error for all null columns.
- Refactored ArbitraryImputer and BaseImputer tests in new format.
- Refactored MedianImputer tests in new format.
- Replaced occurrences of pd.Dataframe.drop() with del statement to speed up tubular. Note that no additional unit testing has been done for copy=False as this release is scheduled to remove copy.
- Created BaseCrossColumnNumericTransformer class. Refactored CrossColumnAddTransformer and CrossColumnMultiplyTransformer to use this class. Moved tests for these objects to new approach.
- Created BaseCrossColumnMappingTransformer class and integrated into CrossColumnMappingTransformer tests
- Refactored BaseNominalTransformer tests in new format & moved its logic to the transform method.
- Refactored ModeImputer tests in new format.
- Added generic init tests to base tests for transformers that take two columns as an input.
- Refactored EqualityChecker tests in new format.
- Bugfix to MeanResponseTransformer to ignore unobserved categorical levels
- Refactored dates.py to prepare for testing refactor. Edited BaseDateTransformer (and created BaseDateTwoColumnTransformer) to follow standard format, implementing validations at init/fit/transform. To reduce complexity of file, made transformers more opinionated to insist on specific and consistent column dtypes.  `#246 <https://github.com/azukds/tubular/pull/246>`_
- Added test_BaseTwoColumnTransformer base class for columns that require a list of two columns for input
- Added BaseDropOriginalMixin to mixin transformers to handle validation and method of dropping original features, also added appropriate test classes.
- Refactored MeanImputer tests in new format `#250 <https://github.com/azukds/tubular/pull/250>`_
- Refactored DatetimeInfoExtractor to condense and improve readability
- added minimal_dataframe_lookup fixture to conftest, and edited generic tests to use this
- Alphabetised the minimal attribute dictionary for readability.
- Refactored OHE transformer tests to align with new testing framework.
- Moved fixtures relating only to a single test out of conftest and into testing script where utilised.
- !!!Introduced dependency on Sklearn's OneHotEncoder by adding test to check OHE transformer (which we are calling from within our OHE wrapper) is fit before transform
- Refactored NearestMeanResponseImputer in line with new testing framework.


Removed
^^^^^^^
- Functionality for BaseTransformer (and thus all transformers) to take `None` as an option for columns. This behaviour was inconsistently implemented across transformers. Rather than extending to all we decided to remove this functionality. This required updating a lot of test files.
- The `columns_set_or_check()` method from BaseTransformer. With the above change it was no longer necessary. Subsequent updates to nominal transformers and their tests were required.
- Set pd copy_on_write to True (will become default in pandas 3.0) which allowed the functionality of the copy method of the transformers to be dropped `#197 <https://github.com/azukds/tubular/pull/197>`_

1.2.2 (2024-02-20)
------------------
Added
^^^^^
- Created unit test for checking if log1p is working and well conditioned for small x `#178 <https://github.com/azukds/tubular/pull/178>`_

Changed
^^^^^^^
- Changed LogTransformer to use log1p(x) instead of log(x+1) `#178 <https://github.com/azukds/tubular/pull/178>`_
- Changed unit tests using log(x+1) to log1p(x) `#178 <https://github.com/azukds/tubular/pull/178>`_

1.2.1 (2024-02-08)
------------------
Added
^^^^^
- Updated GroupRareLevelsTransformer so that when working with category dtypes it forgets categories encoded as rare (this is wanted behaviour as these categories are no longer present in the data) `#177 <https://github.com/azukds/tubular/pull/177>`_

1.2.0 (2024-02-06)
------------------
Added
^^^^^
- Update OneHotEncodingTransformer to default to returning int8 columns `#175 <https://github.com/azukds/tubular/pull/175>`_
- Updated NullIndicator to return int8 columns `#173 <https://github.com/azukds/tubular/pull/173>`_
- Updated MeanResponseTransformer to coerce return to float (useful behaviour for category type features) `#174 <https://github.com/azukds/tubular/pull/174>`_

1.1.1 (2024-01-18)
------------------

Added
^^^^^
- added type hints `#128 <https://github.com/azukds/tubular/pull/128>`_
- added some error handling to transform method of nominal transformers  `#162 <https://github.com/azukds/tubular/pull/162>`_
- added new release pipeline `#161 <https://github.com/azukds/tubular/pull/161>`_

1.1.0 (2023-12-19)
------------------

Added
^^^^^
- added flake8_bugbear (B) to ruff rules `#131 <https://github.com/azukds/tubular/pull/131>`_
- added flake8_datetimez (DTZ) to ruff rules `#132 <https://github.com/azukds/tubular/pull/132>`_
- added option to avoid passing unseen levels to rare in GroupRareLevelsTransformer `#141 <https://github.com/azukds/tubular/pull/141>`_

Changed
^^^^^^^
- minor changes to comply with flake8_bugbear (B) ruff rules `#131 <https://github.com/azukds/tubular/pull/131>`_
- minor changes to comply with flake8_datetimez (DTZ) ruff rules `#132 <https://github.com/azukds/tubular/pull/132>`_
- BaseMappingTransformerMixin changed to use Dataframe.replace rather than looping over columns `#135 <https://github.com/azukds/tubular/pull/135>`_
- MeanResponseTransformer.map_imputer_values() added to decouple from BaseMappingTransformerMixin `#135 <https://github.com/azukds/tubular/pull/135>`_
- BaseDateTransformer added to standardise datetime data handling `#148 <https://github.com/azukds/tubular/pull/148>`_

Removed
^^^^^^^
- removed some unnecessary implementation tests `#130 <https://github.com/azukds/tubular/pull/130>`_
- ReturnKeyDict class removed `#135 <https://github.com/azukds/tubular/pull/135>`_




1.0.0 (2023-07-24)
------------------

Changed
^^^^^^^
- now compatible with pandas>=2.0.0 `#123 <https://github.com/azukds/tubular/pull/123>`_
- DateDifferenceTransformer no longer supports 'Y' or  'M' units `#123 <https://github.com/azukds/tubular/pull/123>`_


0.3.8 (2023-07-10)
------------------

Changed
^^^^^^^
- replaced flake8 with ruff linting.  For a list of rules implemented, code changes made for compliance and further rule sets planned for future see PR  `#92 <https://github.com/azukds/tubular/pull/92>`_

0.3.7 (2023-07-05)
------------------

Changed
^^^^^^^
- minor change to `GroupRareLevelsTransformer` `test_super_transform_called` test to align with other cases `#90 <https://github.com/azukds/tubular/pull/90>`_
- removed pin of scikit-learn version to <1.20 `#90 <https://github.com/azukds/tubular/pull/90>`_
- update `black` version in pre-commit-config `#90 <https://github.com/azukds/tubular/pull/90>`_

0.3.6 (2023-05-24)
------------------

Added
^^^^^
- added support for vscode dev container with python 3.8, requirements-dev.txt, pylance/gitlens extensions and precommit all preinstalled `#83 <https://github.com/azukds/tubular/pull/83>`_

Changed
^^^^^^^
- added sklearn < 1.2 dependency `#86 <https://github.com/azukds/tubular/pull/86>`_

0.3.5 (2023-04-26)
------------------

Added
^^^^^
- added support for handling unseen levels in MeanResponseTransformer `#80 <https://github.com/azukds/tubular/pull/80>`_

Changed
^^^^^^^
- added pandas < 2.0.0 dependency `#81 <https://github.com/azukds/tubular/pull/81>`_

Deprecated
^^^^^^^^^^
- DateDifferenceTransformer M and Y units are incpompatible with pandas 2.0.0 and will be removed or changed in a future version `#81 <https://github.com/azukds/tubular/pull/81>`_

0.3.4 (2023-03-14)
------------------

Added
^^^^^
- added support for passing multiple columns and periods/units parameters to DatetimeSinusoidCalculator `#74 <https://github.com/azukds/tubular/pull/74>`_
- added support for handling a multi level response to MeanResponseTransformer `#67 <https://github.com/azukds/tubular/pull/67>`_

Changed
^^^^^^^
- changed ArbitraryImputer to preserve the dtype of columns (previously would upcast dtypes like int8 or float32) `#76 <https://github.com/azukds/tubular/pull/76>`_

Fixed
^^^^^

- fixed issue with OneHotencodingTransformer use of deprecated sklearn.OneHotEencoder.get_feature_names method `#66 <https://github.com/azukds/tubular/pull/66>`_

0.3.3 (2023-01-19)
------------------

Added
^^^^^
- added support for prior mean encoding (regularised encodings) `#46 <https://github.com/azukds/tubular/pull/46>`_

- added support for weights to mean, median and mode imputers `#47 <https://github.com/azukds/tubular/pull/47>`_

- added classname() method to BaseTransformer and prefixed all errors with classname call for easier debugging `#48 <https://github.com/azukds/tubular/pull/48>`_

- added DatetimeInfoExtractor transformer in ``tubular/dates.py`` associated tests with ``tests/dates/test_DatetimeInfoExtractor.py`` and examples with ``examples/dates/DatetimeInfoExtractor.ipynb`` `#49 <https://github.com/azukds/tubular/pull/49>`_

- added DatetimeSinusoidCalculator in ``tubular/dates.py`` associated tests with ``tests/dates/test_DatetimeSinusoidCalculator.py`` and examples with ``examples/dates/DatetimeSinusoidCalculator.ipynb`` `#50 <https://github.com/azukds/tubular/pull/50>`_

- added TwoColumnOperatorTransformer in ``tubular/numeric.py`` associated tests with ``tests/numeric/test_TwoColumnOperatorTransformer.py`` and examples with ``examples/dates/TwoColumnOperatorTransformer.ipynb`` `#51 <https://github.com/azukds/tubular/pull/51>`_

- added StringConcatenator in ``tubular/strings.py`` associated tests with ``tests/strings/test_StringConcatenator.py`` and examples with ``examples/strings/StringConcatenator.ipynb`` `#52 <https://github.com/azukds/tubular/pull/52>`_

- added SetColumnDtype in ``tubular/misc.py`` associated tests with ``tests/misc/test_StringConcatenator.py`` and examples with ``examples/strings/StringConcatenator.ipynb`` `#53 <https://github.com/azukds/tubular/pull/53>`_

- added warning to MappingTransformer in ``tubular/mapping.py`` for unexpected changes in dtype  `#54 <https://github.com/azukds/tubular/pull/54>`_

- added new module ``tubular/comparison.py`` containing EqualityChecker.  Also added associated tests with ``tests/comparison/test_EqualityChecker.py`` and examples with ``examples/comparison/EqualityChecker.ipynb`` `#55 <https://github.com/azukds/tubular/pull/55>`_

- added PCATransformer in ``tubular/numeric.py`` associated tests with ``tests/misc/test_PCATransformer.py`` and examples with ``examples/numeric/PCATransformer.ipynb`` `#57 <https://github.com/azukds/tubular/pull/57>`_

Fixed
^^^^^
- updated black version to 22.3.0 and flake8 version to 5.0.4 to fix compatibility issues `#45 <https://github.com/azukds/tubular/pull/45>`_

- removed kwargs argument from BaseTransformer in ``tubular/base.py`` to avoid silent erroring if incorrect arguments passed to transformers. Fixed a few tests which were revealed to have incorrect arguments passed by change `#56 <https://github.com/azukds/tubular/pull/56>`_


0.3.2 (2022-01-13)
------------------

Added
^^^^^
- Added InteractionTransformer in ``tubular/numeric.py`` , associated tests with ``tests/numeric/test_InteractionTransformer.py`` file and examples with ``examples/numeric/InteractionTransformer.ipynb`` file.`#38 <https://github.com/azukds/tubular/pull/38>`_


0.3.1 (2021-11-09)
------------------

Added
^^^^^
- Added ``tests/test_transformers.py`` file with test to be applied all transformers `#30 <https://github.com/azukds/tubular/pull/30>`_

Changed
^^^^^^^
- Set min ``pandas`` version to 1.0.0 in ``requirements.txt``, ``requirements-dev.txt``, and ``docs/requirements.txt`` `#31 <https://github.com/azukds/tubular/pull/31>`_
- Changed ``y`` argument in fit to only accept ``pd.Series`` objects `#26 <https://github.com/azukds/tubular/pull/26>`_
- Added new ``_combine_X_y`` method to ``BaseTransformer`` which cbinds X and y `#26 <https://github.com/azukds/tubular/pull/26>`_
- Updated ``MeanResponseTransformer`` to use ``y`` arg in ``fit`` and remove setting ``response_column`` in init `#26 <https://github.com/azukds/tubular/pull/26>`_
- Updated ``OrdinalEncoderTransformer`` to use ``y`` arg in ``fit`` and remove setting ``response_column`` in init `#26 <https://github.com/azukds/tubular/pull/26>`_
- Updated ``NearestMeanResponseImputer`` to use ``y`` arg in ``fit`` and remove setting ``response_column`` in init `#26 <https://github.com/azukds/tubular/pull/26>`_
- Updated version of ``black`` used in the ``pre-commit-config`` to ``21.9b0`` `#25 <https://github.com/azukds/tubular/pull/25>`_
- Modified ``DataFrameMethodTransformer`` to add the possibility of drop original columns `#24 <https://github.com/azukds/tubular/pull/24>`_

Fixed
^^^^^
- Added attributes to date and numeric transformers to allow transformer to be printed `#30 <https://github.com/azukds/tubular/pull/30>`_
- Removed copy of mappings in ``MappingTransformer`` to allow transformer to work with sklearn.base.clone `#30 <https://github.com/azukds/tubular/pull/30>`_
- Changed data values used in some tests for ``MeanResponseTransformer`` so the test no longer depends on pandas <1.3.0 or >=1.3.0, required due to `change <https://pandas.pydata.org/docs/whatsnew/v1.3.0.html#float-result-for-groupby-mean-groupby-median-and-groupby-var>`_ `#25 <https://github.com/azukds/tubular/pull/25>`_  in pandas behaviour with groupby mean
- ``BaseTransformer`` now correctly raises ``TypeError`` exceptions instead of ``ValueError`` when input values are the wrong type `#26 <https://github.com/azukds/tubular/pull/26>`_
- Updated version of ``black`` used in the ``pre-commit-config`` to ``21.9b0`` `#25 <https://github.com/azukds/tubular/pull/25>`_

Removed
^^^^^^^
- Removed ``pytest`` and ``pytest-mock`` from ``requirements.txt`` `#31 <https://github.com/azukds/tubular/pull/31>`_

0.3.0 (2021-11-03)
------------------

Added
^^^^^
- Added ``scaler_kwargs`` as an empty attribute to the ``ScalingTransformer`` class to avoid an ``AttributeError`` raised by ``sklearn`` `#21 <https://github.com/azukds/tubular/pull/21>`_
- Added ``test-aide`` package to ``requirements-dev.txt`` `#21 <https://github.com/azukds/tubular/pull/21>`_
- Added logo for the package `#22 <https://github.com/azukds/tubular/pull/22>`_
- Added ``pre-commit`` to the project to manage pre-commit hooks `#22 <https://github.com/azukds/tubular/pull/22>`_
- Added `quick-start guide <https://tubular.readthedocs.io/en/latest/quick-start.html>`_ to docs `#22 <https://github.com/azukds/tubular/pull/22>`_
- Added `code of conduct <https://tubular.readthedocs.io/en/latest/code-of-conduct.html>`_ for the project `#22 <https://github.com/azukds/tubular/pull/22>`_

Changed
^^^^^^^
- Moved ``testing/test_data.py`` to ``tests`` folder `#21 <https://github.com/azukds/tubular/pull/21>`_
- Updated example notebooks to use California housing dataset from sklearn instead of Boston house prices dataset `#21 <https://github.com/azukds/tubular/pull/21>`_
- Changed ``changelog`` to be ``rst`` format and a changelog page added to docs `#22 <https://github.com/azukds/tubular/pull/22>`_
- Changed the default branch in the repository from ``master`` to ``main``

Removed
^^^^^^^
- Removed `testing` module and updated tests to use helpers from `test-aide` package `#21 <https://github.com/azukds/tubular/pull/21>`_

0.2.15 (2021-10-06)
-------------------

Added
^^^^^
- Add github action to run pytest, flake8, black and bandit `#10 <https://github.com/azukds/tubular/pull/10>`_

Changed
^^^^^^^
- Modified ``GroupRareLevelsTransformer`` to remove the constraint type of ``rare_level_name`` being string, instead it must be the same type as the columns selected `#13 <https://github.com/azukds/tubular/pull/13>`_
- Fix failing ``NullIndicator.transform`` tests `#14 <https://github.com/azukds/tubular/pull/14>`_

Removed
^^^^^^^
- Update ``NearestMeanResponseImputer`` to remove fallback to median imputation when no nulls present in a column `#10 <https://github.com/azukds/tubular/pull/10>`_

0.2.14 (2021-04-23)
-------------------

Added
^^^^^
- Open source release of the package on Github
