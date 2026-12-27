# Sebastian Raschka 2014-2026
# mlxtend Machine Learning Library Extensions
#
# Object for selecting a dataset column in scikit-learn pipelines.
# Author: Sebastian Raschka <sebastianraschka.com>
#
# License: BSD 3 clause


import numpy as np
from scipy.sparse import csc_matrix, issparse
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import (
    _check_feature_names_in,
    check_array,
    check_is_fitted,
)

from .utilities import _set_input_features


class ColumnSelector(SelectorMixin, BaseEstimator):
    """Object for selecting specific columns from a data set.

    Parameters
    ----------
    cols : array-like (default: None)
        A list specifying the feature indices to be selected. For example,
        [1, 4, 5] to select the 2nd, 5th, and 6th feature columns, and
        ['A','C','D'] to select the name of feature columns A, C and D.
        If None, returns all columns in the array. After fitting on a
        DataFrame with string column names, positional selection (including
        None) requires subsequent DataFrames to have the same column names
        in the same order. Selection by name accepts reordered columns.

    drop_axis : bool (default=False)
        Drops last axis if True and the only one column is selected. This
        is useful, e.g., when the ColumnSelector is used for selecting
        only one column and the resulting array should be fed to e.g.,
        a scikit-learn column selector. E.g., instead of returning an
        array with shape (n_samples, 1), drop_axis=True will return an
        aray with shape (n_samples,).

    Examples
    -----------
    For usage examples, please see
    https://rasbt.github.io/mlxtend/user_guide/feature_selection/ColumnSelector/

    """

    def __init__(self, cols=None, drop_axis=False):
        self.cols = cols
        self.drop_axis = drop_axis

    def fit_transform(self, X, y=None):
        """Return a slice of the input array.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape = [n_samples, n_features]
            Training vectors, where n_samples is the number of samples and
            n_features is the number of features.
        y : array-like, shape = [n_samples] (default: None)

        Returns
        ---------
        X_slice : shape = [n_samples, k_features]
            Subset of the feature space where k_features <= n_features

        """
        return self.fit(X, y).transform(X)

    def transform(self, X, y=None):
        """Return a slice of the input array.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape = [n_samples, n_features]
            Training vectors, where n_samples is the number of samples and
            n_features is the number of features.
        y : array-like, shape = [n_samples] (default: None)

        Returns
        ---------
        X_slice : shape = [n_samples, k_features]
            Subset of the feature space where k_features <= n_features

        """

        indices = self._column_indices(
            X, expected_names=getattr(self, "feature_names_in_", None)
        )
        t = X.iloc[:, indices].values if hasattr(X, "iloc") else X[:, indices]
        if self.drop_axis and t.shape[1] == 1:
            return t.toarray().ravel() if issparse(t) else t.reshape(-1)
        return t

    def _column_indices(self, X, *, expected_names=None):
        cols = list(self.cols) if isinstance(self.cols, tuple) else self.cols
        if cols is not None and hasattr(X, "iloc"):
            if np.isscalar(cols):
                cols = [cols]
            types = {type(i) for i in cols}
            if len(types) > 1:
                raise ValueError(
                    "Elements in `cols` should be all of the same data type."
                )
            if len(cols) and isinstance(cols[0], str):
                positions, missing = X.columns.get_indexer_non_unique(cols)
                if missing.size:
                    raise KeyError(np.asarray(cols)[missing].tolist())
                return positions
            if len(cols) and not isinstance(cols[0], (int, np.integer)):
                raise ValueError("Elements in `cols` should be either `int` or `str`.")

        if (
            expected_names is not None
            and hasattr(X, "columns")
            and not np.array_equal(X.columns, expected_names)
        ):
            raise ValueError(
                "Positional selection requires the same feature names "
                "in the same order as during fit."
            )
        indices = np.arange(X.shape[1])
        return indices if cols is None else np.atleast_1d(indices[cols])

    def fit(self, X, y=None):
        """Record the selected columns of the input.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape = [n_samples, n_features]
            Training vectors, where n_samples is the number of samples and
            n_features is the number of features.
        y : array-like, shape = [n_samples] (default: None)

        Returns
        ---------
        self

        """
        self._selected_indices_ = self._column_indices(X)
        _set_input_features(self, X)
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "_selected_indices_")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self._selected_indices_] = True
        return mask

    def get_feature_names_out(self, input_features=None):
        """Return the selected feature names in transform order."""
        check_is_fitted(self, "_selected_indices_")
        names = _check_feature_names_in(self, input_features)
        return names[self._selected_indices_]

    def inverse_transform(self, X):
        """Restore the original column order and fill omitted columns with zeros."""
        check_is_fitted(self, "_selected_indices_")
        X = check_array(
            X,
            accept_sparse="csr",
            dtype=None,
            ensure_2d=False,
            ensure_all_finite=False,
            ensure_min_features=0,
        )
        if X.ndim == 1 and self.drop_axis:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[1] != self._selected_indices_.size:
            raise ValueError("X has a different shape than during fitting.")
        columns, first = np.unique(self._selected_indices_, return_index=True)
        shape = (X.shape[0], self.n_features_in_)
        if issparse(X):
            selected = X[:, first].tocoo()
            return csc_matrix(
                (selected.data, (selected.row, columns[selected.col])), shape=shape
            )
        restored = np.zeros(shape, dtype=X.dtype)
        restored[:, columns] = X[:, first]
        return restored
