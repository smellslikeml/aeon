"""TimeMIL classifier."""

from __future__ import annotations

__maintainer__ = ["remyx-ai"]
__all__ = ["TimeMILClassifier"]

from aeon.classification.deep_learning._deep_classifier import DeepClassifier
from aeon.networks import TimeMILNetwork


class TimeMILClassifier(DeepClassifier):
    """Time-aware Multiple Instance Learning (TimeMIL) classifier.

    Implementation of TimeMIL [1] for aeon's TensorFlow stack. Each time
    point is treated as an instance of a bag (the series): InceptionTime
    features are passed through a learnable Mexican-hat wavelet positional
    encoding and two Nystrom-attention transformer layers, and the series is
    classified from the CLS token only. See
    :class:`~aeon.networks.TimeMILNetwork` for the network structure and the
    shape composition of each stage.

    Parameters
    ----------
    m_dim : int, default = 128
        Feature dimension of the tokens; must be divisible by 4 and by
        ``num_heads`` (default 8). Sets the extractor branch width
        (``m_dim // 4``) and the attention landmark count (``m_dim // 2``).
    dropout : float, default = 0.2
        Dropout rate in the attention output projection and the head.
    use_warmup : bool, default = True
        Whether to blend the CLS token with the global token during
        training (reference behaviour, constants 0.1 / 0.99). The blend is
        disabled at inference.
    num_heads : int, default = 8
        Number of attention heads.
    pinv_iterations : int, default = 6
        Iterations of the Moore-Penrose pseudo-inverse approximation in the
        Nystrom attention.
    residual_conv_kernel : int, default = 33
        Kernel size of the depthwise conv applied to attention values.
    wavelet_kernel_size : int, default = 19
        Fixed size of the Mexican-hat wavelet kernels.
    min_series_length : int, default = 21
        Series shorter than this are padded on the time axis before the
        extractor.
    batch_size : int, default = 64
        The number of samples per gradient update.
    use_mini_batch_size : bool, default = False
        Condition on using the mini batch size formula Wang et al.
    n_epochs : int, default = 100
        The number of epochs to train the model.
    callbacks : keras callback or list of callbacks, default = None
        The default list of callbacks are set to ModelCheckpoint and
        ReduceLROnPlateau.
    file_path : str, default = "./"
        file_path when saving model_Checkpoint callback.
    save_best_model : bool, default = False
        Whether or not to save the best model, if the
        modelcheckpoint callback is used by default,
        this condition, if True, will prevent the
        automatic deletion of the best saved model from
        file and the user can choose the file name
    save_last_model : bool, default = False
        Whether or not to save the last model, last
        epoch trained, using the base class method
        save_last_model_to_file
    save_init_model : bool, default = False
        Whether to save the initialization of the model.
    best_file_name : str, default = "best_model"
        The name of the file of the best model, if
        save_best_model is set to False, this parameter
        is discarded
    last_file_name : str, default = "last_model"
        The name of the file of the last model, if
        save_last_model is set to False, this parameter
        is discarded
    init_file_name : str, default = "init_model"
        The name of the file of the init model, if save_init_model is set to
        False, this parameter is discarded.
    random_state : int, RandomState instance or None, default=None
        If `int`, random_state is the seed used by the random number
        generator; If `RandomState` instance, random_state is the random
        number generator; If `None`, the random number generator is the
        `RandomState` instance used by `np.random`.
        Seeded random number generation can only be guaranteed on CPU
        processing, GPU processing will be non-deterministic.
    verbose : boolean, default = False
        whether to output extra information
    optimizer : keras.optimizer, default = None
        The keras optimizer used for training. Defaults to Adam.
    loss : str, default = "categorical_crossentropy"
        The name of the keras training loss.
    metrics : str or list[str], default="accuracy"
        The evaluation metrics to use during training.

    Notes
    -----
    Adapted from the reference implementation from Wu et al.
    https://github.com/xiwenc1/TimeMIL

    References
    ----------
    ..[1] Wu et al. TimeMIL: Advancing Multivariate Time Series
    Classification via a Time-aware Multiple Instance Learning, ICML 2024
    https://arxiv.org/abs/2405.03140

    Examples
    --------
    >>> from aeon.classification.deep_learning import TimeMILClassifier
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> timemil = TimeMILClassifier(n_epochs=20, batch_size=4)  # doctest: +SKIP
    >>> timemil.fit(X_train, y_train)  # doctest: +SKIP
    TimeMILClassifier(...)
    """

    _tags = {
        "python_dependencies": "tensorflow",
        "capability:multivariate": True,
        "non_deterministic": True,
        "cant_pickle": True,
        "algorithm_type": "deeplearning",
    }

    def __init__(
        self,
        m_dim: int = 128,
        dropout: float = 0.2,
        use_warmup: bool = True,
        num_heads: int = 8,
        pinv_iterations: int = 6,
        residual_conv_kernel: int = 33,
        wavelet_kernel_size: int = 19,
        min_series_length: int = 21,
        file_path: str = "./",
        save_last_model: bool = False,
        save_best_model: bool = False,
        save_init_model: bool = False,
        best_file_name: str = "best_model",
        last_file_name: str = "last_model",
        init_file_name: str = "init_model",
        batch_size: int = 64,
        use_mini_batch_size: bool = False,
        n_epochs: int = 100,
        callbacks=None,
        random_state=None,
        verbose: bool = False,
        loss: str = "categorical_crossentropy",
        metrics: str | list[str] = "accuracy",
        optimizer=None,
    ):
        self.m_dim = m_dim
        self.dropout = dropout
        self.use_warmup = use_warmup
        self.num_heads = num_heads
        self.pinv_iterations = pinv_iterations
        self.residual_conv_kernel = residual_conv_kernel
        self.wavelet_kernel_size = wavelet_kernel_size
        self.min_series_length = min_series_length

        network = TimeMILNetwork(
            m_dim=m_dim,
            dropout=dropout,
            use_warmup=use_warmup,
            num_heads=num_heads,
            pinv_iterations=pinv_iterations,
            residual_conv_kernel=residual_conv_kernel,
            wavelet_kernel_size=wavelet_kernel_size,
            min_series_length=min_series_length,
        )

        super().__init__(
            network=network,
            n_epochs=n_epochs,
            batch_size=batch_size,
            loss=loss,
            optimizer=optimizer,
            metrics=metrics,
            callbacks=callbacks,
            use_mini_batch_size=use_mini_batch_size,
            file_path=file_path,
            save_best_model=save_best_model,
            save_last_model=save_last_model,
            save_init_model=save_init_model,
            best_file_name=best_file_name,
            last_file_name=last_file_name,
            init_file_name=init_file_name,
            random_state=random_state,
            verbose=verbose,
        )

    def _get_default_callbacks(self):
        import tensorflow as tf

        return [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss", factor=0.5, patience=50, min_lr=0.0001
            ),
        ]

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        return [
            {
                "m_dim": 16,
                "n_epochs": 1,
                "batch_size": 4,
                "random_state": 42,
            }
        ]
