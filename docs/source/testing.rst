Testing approach
================

We have designed our tests to have a high degree of reusability across classes/usages, but a downside of this is that they can be a bit overwhelming for a newcomer! This page explains the setup.

Most transformers share a lot of behaviour: they accept ``columns`` in the same ways, they can be cloned, fitted, transformed, dumped to json and so on, on pandas and polars, eager and lazy. Rather than rewriting these tests for every transformer, we write them once as *parent test classes* and each transformer's test file *inherits* them. The pieces are:

1. Fixtures that look transformers up by name
---------------------------------------------

These live in ``tests/conftest.py``.

- ``uninitialized_transformers``: dict of ``{name: class}`` for every ``BaseTransformer`` subclass in tubular. These are found automatically by walking the package, so a new transformer is picked up without being registered here.
- ``minimal_attribute_dict``: dict of ``{name: init kwargs}`` giving the minimum arguments needed to create each transformer. **New transformers must be added here.**
- ``initialized_transformers``: dict of ``{name: instance}``, built from the two above.
- ``minimal_dataframe_lookup``: dict of ``{name: dataframe}`` giving a minimal dataframe the transformer can run on. It chooses a default by module (e.g. a datetime frame for ``tubular.dates``), so only needs editing for new modules, or for a transformer which breaks its module's pattern. It is parametrized with ``"pandas"`` / ``"polars"`` using ``indirect=True``.

2. Parent test classes
----------------------

These live in ``tests/base_tests.py``, plus module level files such as ``tests/numeric/test_BaseNumericTransformer.py``.

- They are written generically, using ``self.transformer_name`` to look up the transformer and dataframe under test from the fixtures above.
- Their names deliberately do *not* start with ``Test``, so pytest does not collect and run them on their own. They only run when inherited.
- ``base_tests.py`` has one parent class per area, e.g. ``GenericInitTests`` (with variants for different ``columns`` structures such as ``ColumnStrListInitTests`` and ``TwoColumnListInitTests``), ``GenericFitTests``, ``GenericTransformTests`` and ``OtherBaseBehaviourTests`` (columns check, feature names, json round trip). There are also smaller ones for shared mixins, such as the weights column tests.
- Inheritance can be layered. For example ``BaseNumericTransformerTransformTests`` inherits ``GenericTransformTests`` and adds the behaviour shared by all numeric transformers, then each numeric transformer inherits that.

3. Child test classes
---------------------

There is one file per transformer, ``tests/<module>/test_<Transformer>.py``.

- They inherit the appropriate parents and set ``transformer_name`` in ``setup_class``, which pytest calls once per class before its tests run.
- They then add any tests that are specific to that transformer.

4. Parametrization over scenarios
---------------------------------

Parent tests are also run over scenarios using ``pytest.mark.parametrize``:

- polars / pandas
- lazy / eager
- transformer created ``from_json`` / not

Not every transformer supports every scenario, so parent tests start by calling ``tests.utils._check_if_skip_test``, which returns early (passes) when the combination is not valid, using the transformer's class attributes (``polars_compatible``, ``lazyframe_compatible``, ``jsonable``). The other helpers in ``tests/utils.py`` do the scenario set up and tear down: ``_handle_from_json`` round trips the transformer through json, ``_convert_to_lazy`` converts a polars frame to lazy, and ``_collect_frame`` collects it again. When the scenario is not active they do nothing, so the test body stays the same.

As an example, a parent test class could look like::

    # parent class avoids pytest 'Tests...' naming,
    # so that tests are only run when inherited
    class GenericTransformTests:

        # test for both from json/not
        @pytest.mark.parametrize("from_json", [True, False])
        # test for both lazy/not
        @pytest.mark.parametrize("lazy", [True, False])
        # test for both pandas/polars
        @pytest.mark.parametrize(
            "minimal_dataframe_lookup",
            ["pandas", "polars"],
            indirect=True,
        )
        def test_something(
            self,
            initialized_transformers,  # transformers created with minimal args
            minimal_dataframe_lookup,  # dataframes each transformer can run on
            from_json,
            lazy,
        ):
            # self.transformer_name is set by the child class
            transformer = initialized_transformers[self.transformer_name]
            df = minimal_dataframe_lookup[self.transformer_name]

            # return test as pass if it is not valid to run (e.g. polars test
            # on non-polars transformer)
            if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
                return

            transformer = transformer.fit(df, df["a"])

            # dumps transformer to json and loads it back if from_json is True,
            # otherwise does nothing
            transformer = _handle_from_json(transformer, from_json)

            # _convert_to_lazy and _collect_frame convert to/from lazy when
            # lazy is True, otherwise they do nothing
            output = transformer.transform(_convert_to_lazy(df, lazy))
            output = _collect_frame(output, lazy)

            ...  # test something about output


    # child class inherits and runs the tests, and child-specific tests
    # can be added here if needed
    class TestTransform(GenericTransformTests):

        @classmethod
        def setup_class(cls):
            cls.transformer_name = "FakeTransformer"

Adding tests for a new transformer
----------------------------------

#. Add the transformer to ``minimal_attribute_dict`` in ``tests/conftest.py``, and to ``minimal_dataframe_lookup`` if the default dataframe for its module will not work.
#. Create ``tests/<module>/test_<Transformer>.py`` with ``TestInit``, ``TestFit`` and ``TestTransform`` classes (as in the existing files), inheriting the closest matching parents, and setting ``transformer_name`` in ``setup_class``.
#. Run the tests. If a generic test does not apply, or the transformer behaves differently, override that test in the child class and note why in its docstring, rather than loosening the parent test.
#. Put any behaviour shared by several transformers in a parent class instead of repeating it in each child.
