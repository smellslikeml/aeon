"""Tests for the TimeMILClassifier and TimeMILNetwork."""

import numpy as np
import pytest

from aeon.classification.deep_learning import TimeMILClassifier
from aeon.networks import TimeMILNetwork
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_network_build_and_forward():
    """Test build_network output shape and a forward pass on (B, T, C) input."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)

    network = TimeMILNetwork(m_dim=16)
    input_layer, output_layer = network.build_network((50, 3))
    model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)

    X = np.random.RandomState(42).random_sample((10, 50, 3))
    out = model.predict(X, verbose=0)

    # the network output is the head hidden representation (B, m_dim)
    assert out.shape == (10, 16)


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_short_series_and_landmark_padding_paths():
    """Test the short-series (T < 21) and Nystrom front-pad code paths.

    T = 12 triggers the InceptionTime input pad to 21; the resulting token
    count 22 (21 + CLS) is not a multiple of the 8 landmarks, triggering the
    Nystrom front padding.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)

    network = TimeMILNetwork(m_dim=16)
    input_layer, output_layer = network.build_network((12, 2))
    model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)

    X = np.random.RandomState(42).random_sample((4, 12, 2))
    out = model.predict(X, verbose=0)

    assert out.shape == (4, 16)


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_training_reduces_loss():
    """Test that one training step setup reduces loss on tiny synthetic data."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)

    network = TimeMILNetwork(m_dim=16, use_warmup=True)
    input_layer, output_layer = network.build_network((21, 2))
    output_layer = tf.keras.layers.Dense(2, activation="softmax")(output_layer)
    model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
    model.compile(loss="categorical_crossentropy", optimizer=tf.keras.optimizers.Adam())

    rng = np.random.RandomState(42)
    X = rng.random_sample((20, 21, 2))
    # well-separated classes: channel 0 shifted by the label
    y = (X[:, 0, 0] > 0.5).astype(int)
    X[y == 1, :, 0] += 2.0
    y_onehot = tf.keras.utils.to_categorical(y, num_classes=2)

    initial_loss = model.train_on_batch(X, y_onehot)
    final_loss = model.train_on_batch(X, y_onehot)

    assert final_loss < initial_loss


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_univariate_and_multivariate_fit_predict_score():
    """Test TimeMILClassifier fit/predict/score on univariate and multivariate data.

    The univariate case uses 12 timepoints, exercising the short-series pad
    path through the full aeon classifier interface.
    """
    for n_channels in (1, 3):
        X, y = make_example_3d_numpy(
            n_cases=10, n_channels=n_channels, n_timepoints=12, return_y=True
        )

        model = TimeMILClassifier(m_dim=16, n_epochs=1, batch_size=4, random_state=42)
        model.fit(X, y)

        preds = model.predict(X)
        assert isinstance(preds, np.ndarray)
        assert len(preds) == len(y)

        score = model.score(X, y)
        assert isinstance(score, float)
