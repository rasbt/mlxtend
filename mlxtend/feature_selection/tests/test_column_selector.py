# Sebastian Raschka 2014-2026
# mlxtend Machine Learning Library Extensions
#
# Object for selecting a dataset column in scikit-learn pipelines.
# Author: Sebastian Raschka <sebastianraschka.com>
#
# License: BSD 3 clause

import numpy as np
import pandas as pd
import pytest
from packaging.version import Version
from scipy.sparse import csr_matrix, issparse
from sklearn import __version__ as sklearn_version
from sklearn import datasets
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from mlxtend.feature_selection import ColumnSelector


@pytest.mark.parametrize("sparse", [False, True])
def test_column_selector_support_and_inverse(sparse):
    X = np.arange(12).reshape(3, 4)
    selector = ColumnSelector(cols=(-1, 0, -1))
    with pytest.raises(NotFittedError):
        selector.get_support()
    pipe = make_pipeline(selector)
    Xt = pipe.fit_transform(csr_matrix(X) if sparse else X)
    np.testing.assert_array_equal(selector.get_support(), [True, False, False, True])
    np.testing.assert_array_equal(selector.get_support(indices=True), [0, 3])
    np.testing.assert_array_equal(pipe.get_feature_names_out(), ["x3", "x0", "x3"])
    restored = pipe.inverse_transform(Xt)
    assert issparse(restored) == sparse
    np.testing.assert_array_equal(
        restored.toarray() if sparse else restored, X * [1, 0, 0, 1]
    )


def test_column_selector_support_with_names_and_refit():
    X = pd.DataFrame(np.arange(9).reshape(3, 3), columns=["a", "b", "c"])
    selector = ColumnSelector(cols=("c", "a"))
    Xt = selector.fit_transform(X)
    np.testing.assert_array_equal(Xt, X[["c", "a"]])
    np.testing.assert_array_equal(selector.get_feature_names_out(), ["c", "a"])
    np.testing.assert_array_equal(selector.get_support(), [True, False, True])
    selector.set_params(cols=None)
    np.testing.assert_array_equal(selector.fit_transform(X.iloc[:, :2]), X.iloc[:, :2])
    np.testing.assert_array_equal(selector.get_support(), [True, True])
    selector.set_params(cols=-1, drop_axis=True)
    column = selector.fit_transform(X.to_numpy())
    np.testing.assert_array_equal(selector.get_feature_names_out(), ["x2"])
    np.testing.assert_array_equal(selector.inverse_transform(column), X * [0, 0, 1])


@pytest.mark.parametrize("cols", [[0], None])
def test_fitted_positional_selector_checks_dataframe_order(cols):
    X = pd.DataFrame({"a": [1, 2], "b": [10, 20]})
    reordered = X[["b", "a"]]
    selector = ColumnSelector(cols=cols).set_output(transform="pandas").fit(X)
    with pytest.raises(ValueError, match="same order"):
        selector.transform(reordered)

    expected = reordered if cols is None else reordered[["b"]]
    pd.testing.assert_frame_equal(selector.fit_transform(reordered), expected)
    np.testing.assert_array_equal(ColumnSelector(cols).transform(reordered), expected)


def test_fitted_named_selector_accepts_reordered_dataframe():
    X = pd.DataFrame({"a": [1, 2], "b": [10, 20]})
    selector = ColumnSelector(cols=["a"]).set_output(transform="pandas").fit(X)
    pd.testing.assert_frame_equal(selector.transform(X[["b", "a"]]), X[["a"]])


def test_support_restricts_dict_vectorizer_vocabulary():
    samples = [{"a": 1, "b": 2}, {"b": 3, "c": 4}]
    vectorizer = DictVectorizer()
    X = vectorizer.fit_transform(samples)
    selector = ColumnSelector(cols=[0, 2]).fit(X)
    vectorizer.restrict(selector.get_support())
    np.testing.assert_array_equal(vectorizer.get_feature_names_out(), ["a", "c"])
    np.testing.assert_array_equal(
        vectorizer.transform(samples).toarray(), selector.transform(X).toarray()
    )


def test_ColumnSelector():
    X1_in = np.ones((4, 8))
    X1_out = ColumnSelector(cols=(1, 3)).transform(X1_in)
    assert X1_out.shape == (4, 2)


def test_ColumnSelector_drop_axis():
    X1_in = np.ones((4, 8))
    X1_out = ColumnSelector(cols=1, drop_axis=True).transform(X1_in)
    assert X1_out.shape == (4,)

    X1_out = ColumnSelector(cols=(1,), drop_axis=True).transform(X1_in)
    assert X1_out.shape == (4,)

    X1_out = ColumnSelector(cols=1).transform(X1_in)
    assert X1_out.shape == (4, 1)

    X1_out = ColumnSelector(cols=(1,)).transform(X1_in)
    assert X1_out.shape == (4, 1)


def test_ColumnSelector_in_gridsearch():
    iris = datasets.load_iris()
    X, y = iris.data, iris.target
    pipe = make_pipeline(ColumnSelector(), LogisticRegression(solver="lbfgs"))
    grid = {
        "columnselector__cols": [[1, 2], [1, 2, 3], 0, [1]],
        "logisticregression__C": [0.1, 1.0, 10.0],
    }

    if Version(sklearn_version) < Version("0.24.1"):
        gsearch1 = GridSearchCV(
            estimator=pipe, param_grid=grid, iid=False, cv=5, n_jobs=1, refit=False
        )
    else:
        gsearch1 = GridSearchCV(
            estimator=pipe, param_grid=grid, cv=5, n_jobs=1, refit=False
        )

    gsearch1.fit(X, y)
    assert gsearch1.best_params_["columnselector__cols"] == [1, 2, 3]


def test_ColumnSelector_with_dataframe():
    iris = datasets.load_iris()
    df_in = pd.DataFrame(iris.data, columns=iris.feature_names)
    df_out = ColumnSelector(cols=("sepal length (cm)", "sepal width (cm)")).transform(
        df_in
    )
    assert df_out.shape == (150, 2)


def test_ColumnSelector_with_dataframe_and_int_columns():
    iris = datasets.load_iris()
    df_in = pd.DataFrame(iris.data, columns=iris.feature_names)
    df_out_str = ColumnSelector(
        cols=("petal length (cm)", "petal width (cm)")
    ).transform(df_in)
    df_out_int = ColumnSelector(cols=(2, 3)).transform(df_in)

    np.testing.assert_array_equal(df_out_str[:, 0], df_out_int[:, 0])
    np.testing.assert_array_equal(df_out_str[:, 1], df_out_int[:, 1])


def test_ColumnSelector_with_dataframe_drop_axis():
    iris = datasets.load_iris()
    df_in = pd.DataFrame(iris.data, columns=iris.feature_names)
    X1_out = ColumnSelector(cols=("petal length (cm)",), drop_axis=True).transform(
        df_in
    )
    assert X1_out.shape == (150,)

    X1_out = ColumnSelector(cols=("petal length (cm)",), drop_axis=True).transform(
        df_in
    )
    assert X1_out.shape == (150,)

    X1_out = ColumnSelector(cols="petal length (cm)").transform(df_in)
    assert X1_out.shape == (150, 1)

    X1_out = ColumnSelector(cols=("petal length (cm)",)).transform(df_in)
    assert X1_out.shape == (150, 1)


def test_ColumnSelector_with_dataframe_in_gridsearch():
    iris = datasets.load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    pipe = make_pipeline(ColumnSelector(), LogisticRegression())
    grid = {
        "columnselector__cols": [
            ["petal length (cm)", "petal width (cm)"],
            ["sepal length (cm)", "sepal width (cm)", "petal width (cm)"],
        ],
    }

    gsearch1 = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        cv=5,
        n_jobs=1,
        scoring="accuracy",
        refit=False,
    )

    gsearch1.fit(X, y)
    assert gsearch1.best_params_["columnselector__cols"] == [
        "petal length (cm)",
        "petal width (cm)",
    ]
