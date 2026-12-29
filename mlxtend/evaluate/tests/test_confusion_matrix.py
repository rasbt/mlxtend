# Sebastian Raschka 2014-2026
# mlxtend Machine Learning Library Extensions
# Author: Sebastian Raschka <sebastianraschka.com>
#
# License: BSD 3 clause

import numpy as np
from numpy.testing import assert_array_equal

from mlxtend.evaluate import confusion_matrix


def test_multiclass():
    y_targ = [1, 1, 1, 0, 0, 2, 0, 3]
    y_pred = [1, 0, 1, 0, 0, 2, 1, 3]
    x = np.array([[2, 1, 0, 0], [1, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    y = confusion_matrix(y_targ, y_pred, binary=False, positive_label=1)
    assert_array_equal(x, y)


def test_binary():
    y_targ = [1, 1, 1, 0, 0, 2, 0, 3]
    y_pred = [1, 0, 1, 0, 0, 2, 1, 3]
    x = np.array([[4, 1], [1, 2]])
    y = confusion_matrix(y_targ, y_pred, binary=True, positive_label=1)
    assert_array_equal(x, y)


def test_repeated_pairs_and_prediction_only_class():
    y_target = ["red", "red", "blue", "red"]
    y_predicted = ["blue", "blue", "blue", "green"]
    # Rows and columns are sorted by label: blue, green, red.
    assert_array_equal(
        confusion_matrix(y_target, y_predicted),
        [[1, 0, 0], [0, 0, 0], [2, 1, 0]],
    )


def test_single_class_column_vectors():
    labels = np.array([[5], [5], [5]])
    assert_array_equal(confusion_matrix(labels, labels), [[0, 0], [0, 3]])
