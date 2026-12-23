Contributing
============

Thanks for your interest in contributing to this package! No contribution is too small! We're hoping it can be made even better through community contributions.

Requests and feedback
---------------------

For any bugs, issues or feature requests please open an `issue <https://github.com/azukds/tubular/issues>`_ on the project.

Requirements for contributions
------------------------------

We have some general requirements for all contributions then specific requirements when adding completely new transformers to the package. This is to ensure consistency with the existing codebase.

Set up development environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
For External contributors, first create your own fork of this repo.

Then clone the fork (or this repository if internal);

   .. code::

     git clone https://github.com/azukds/tubular.git
     cd tubular

Then install tubular and dependencies for development;

   .. code::

     uv sync --group dev
     source .venv/bin/python

We use `prek <https://github.com/j178/prek>`_ for this project which is configured to check that code passes several lints:
- `ruff <https://beta.ruff.rs/docs/>`_ - For a list of ruff rules followed by this project check pyproject.toml.
- `codespell <https://github.com/codespell-project/codespell>`_
- `typos <https://github.com/crate-ci/typos>`_
- `auto-walrus <https://github.com/MarcoGorelli/auto-walrus/>`_

To configure ``prek`` for your local repository run the following;

   .. code::

     prek install

If working in a codespace the dev requirements and prek will be installed automatically in the dev container.

If you are building the documentation locally you will need the ``docs`` dependency group defined in ``pyproject.toml``, e.g. ``pip install --group docs`` (or ``uv sync --group docs``).

General
^^^^^^^

- Please try and keep each pull request to one change or feature only
- Make sure to update the `changelog <https://github.com/azukds/tubular/blob/main/CHANGELOG.rst>`_ with details of your change

AI-assisted contributions
^^^^^^^^^^^^^^^^^^^^^^^^^

AI-assisted contributions are welcome, but must meet certain standards. PRs that don't meet the below may be closed without detailed review.

- **Discuss first.** Comment on the relevant issue and get agreement on the approach before opening a PR.
- **Avoid excessively verbose AI text.** AI text reminds me of the quote "I'm sorry I wrote such a long letter, but I didn't have time to write a short one". Take the time to be concise/to the point. This applies to PR descriptions/comments, code docstrings/comments, and anywhere else AI is producing text.
- **Review it yourself first.** Read and understand every line before requesting review. Remove odd design choices, dead code, redundant comments, and unnecessary or low-value tests. Current AI has a tendency to bloat repos, help mitigate this!
- **Keep changes minimal and focused.** Touch only the lines needed to solve the issue, and match existing code style and conventions.
- **Be able to explain your changes.** If a maintainer asks why something was done, you should be able to answer without going back to an AI tool.

Code formatting
^^^^^^^^^^^^^^^

We use `ruff <https://beta.ruff.rs/docs/>`_ to format our code.

As mentioned above we use ``prek`` which streamlines checking that code has been formatted correctly.

CI
^^

Make sure that pull requests pass our `CI <https://github.com/azukds/tubular/actions>`_. It includes checks that;

- code is formatted with `black <https://black.readthedocs.io/en/stable/>`_
- `flake8 <https://flake8.pycqa.org/en/latest/>`_ passes
- the tests for the project pass, with a minimum of 80% branch coverage
- `bandit <https://bandit.readthedocs.io/en/latest/>`_ passes

Tests
^^^^^

We use `pytest <https://docs.pytest.org/en/stable/>`_ as our testing framework.

We have designed our tests to have a high degree of reusability across classes/usages, by writing shared tests once as parent test classes which each transformer's test file inherits, and running them over pandas/polars, lazy/eager and from_json scenarios. This can be a bit overwhelming for a newcomer, so see the `testing approach page in the docs <https://tubular.readthedocs.io/en/latest/testing.html>`_ for a full explanation, including a checklist for adding tests for a new transformer.

All existing tests must pass and new functionality must be tested.

We organise our tests with one script per transformer then group together tests for a particular method into a test class.

Docstrings
^^^^^^^^^^

We follow the `numpy <https://numpydoc.readthedocs.io/en/latest/format.html>`_ docstring style guide.

Docstrings need to be updated for the relevant changes and docstrings need to be added for new transformers.

New transformers
^^^^^^^^^^^^^^^^

Transformers in the package are designed to work with `pandas <https://pandas.pydata.org/>`_ `DataFrame <https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.html>`_ objects.

To be consistent with `scikit-learn <https://scikit-learn.org/stable/data_transforms.html>`_, all transformers must implement at least a  ``transform(X)`` method which applies the data transformation.

If information must be learnt from the data before applying the transform then a ``fit(X, y=None)`` method is required. ``X`` is the input `DataFrame <https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.html>`_ and ``y`` is the response, which may not be required.

Optionally a ``reverse_transform(X)`` method may be appropriate too if there is a way to apply the inverse of the ``transform`` method.

List of contributors
--------------------

For the full list of contributors see the `contributors page <https://github.com/azukds/tubular/graphs/contributors>`_.

Prior to the open source release of the package there have been contributions from many individuals in the LV= GI (before becoming part of Allianz Personal) Data Science team:

- Richard Angell
- Ned Webster
- Dapeng Wang
- David Silverstone
- Shreena Patel
- Angelos Charitidis
- David Hopkinson
- Liam Holmes
- Sandeep Karkhanis
- KarHor Yap
- Alistair Rogers
- Maria Navarro
- Marek Allen
- James Payne
