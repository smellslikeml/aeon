"""TimeMIL network."""

__maintainer__ = ["remyx-ai"]
__all__ = ["TimeMILNetwork"]

import numpy as np

from aeon.networks.base import BaseDeepLearningNetwork

# Normalisation constant of the Mexican hat (Ricker) wavelet: 2 / (sqrt(3) * pi^1/4)
_MEXICAN_HAT_C = 2.0 / (np.sqrt(3.0) * np.pi**0.25)

_custom_layers = None


def _get_custom_layers():
    """Build the custom keras layers used by the TimeMIL network.

    The classes are defined inside this factory so that the module stays
    importable without TensorFlow installed (soft dependency), matching the
    convention of the other aeon network modules. The result is cached.
    """
    global _custom_layers
    if _custom_layers is not None:
        return _custom_layers

    import tensorflow as tf

    class PadToMinTime(tf.keras.layers.Layer):
        """Symmetrically pad the time axis by a fixed amount.

        Used when a series is shorter than the smallest InceptionTime kernel
        (``min_series_length``): the time axis is grown to the minimum
        length, with the padding split evenly left/right.

        Input  : (B, T, C)
        Output : (B, T + pad_amount, C)
        """

        def __init__(self, pad_amount, **kwargs):
            super().__init__(**kwargs)
            self.pad_amount = pad_amount

        def call(self, x):
            left = self.pad_amount // 2
            # the reference manual_pad pads with ZEROS (its replicate lines
            # are commented out), split left/right
            return tf.pad(x, [[0, 0], [left, self.pad_amount - left], [0, 0]])

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[1] + self.pad_amount, input_shape[2])

        def get_config(self):
            config = super().get_config()
            config.update({"pad_amount": self.pad_amount})
            return config

    class ReplicatePad(tf.keras.layers.Layer):
        """Edge-replicate the time axis by fixed (left, right) amounts.

        Reproduces torch's ``padding_mode='replicate'`` for 1D edge padding
        (TF 'SYMMETRIC' mode). Used before 'valid' convolutions to emulate
        torch 'same'-padded replicate convolutions inside functional graphs.

        Input  : (B, T, C)
        Output : (B, T + left + right, C)
        """

        def __init__(self, left, right, **kwargs):
            super().__init__(**kwargs)
            self.left = left
            self.right = right

        def call(self, x):
            # true edge replication (torch 'replicate'): repeat the border
            # values, NOT TF 'SYMMETRIC' (which mirrors the sequence and
            # differs from replicate for pad widths > 1)
            head = tf.repeat(x[:, :1, :], self.left, axis=1)
            tail = tf.repeat(x[:, -1:, :], self.right, axis=1)
            return tf.concat([head, x, tail], axis=1)

        def compute_output_shape(self, input_shape):
            width = self.left + self.right
            return (input_shape[0], input_shape[1] + width, input_shape[2])

        def get_config(self):
            config = super().get_config()
            config.update({"left": self.left, "right": self.right})
            return config

    class ClsToken(tf.keras.layers.Layer):
        """Prepend a learnable classification token to every sample.

        Input  : (B, N, m)
        Output : (B, N + 1, m), the CLS token at position 0.
        """

        def __init__(self, dim, **kwargs):
            super().__init__(**kwargs)
            self.dim = dim

        def build(self, input_shape):
            self.cls_token = self.add_weight(
                name="cls_token",
                shape=(1, 1, self.dim),
                initializer=tf.random_normal_initializer(stddev=1.0),
                trainable=True,
            )
            super().build(input_shape)

        def call(self, x):
            batch = tf.shape(x)[0]
            return tf.concat([tf.tile(self.cls_token, [batch, 1, 1]), x], axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[1] + 1, input_shape[2])

        def get_config(self):
            config = super().get_config()
            config.update({"dim": self.dim})
            return config

    class TakeClsToken(tf.keras.layers.Layer):
        """Select the CLS token: (B, N, m) -> (B, m)."""

        def call(self, x):
            return x[:, 0]

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    class WarmupBlend(tf.keras.layers.Layer):
        """Blend the CLS token with the global token during training only.

        The reference implementation mixes with the constants 0.1 / 0.99,
        which do NOT sum to 1. They are kept verbatim on purpose; at
        inference time the CLS token passes through unchanged.

        Input  : ([B, m], [B, 1, m])
        Output : (B, m)
        """

        def call(self, inputs, training=None):
            cls_token, global_token = inputs
            # (B, m) + (B, 1, m) would broadcast to (B, B, m): align the CLS
            # token on the token axis explicitly, then squeeze back to (B, m)
            blended = 0.1 * cls_token[:, None] + 0.99 * global_token
            blended = tf.squeeze(blended, axis=1)
            if training is None:
                return cls_token
            if tf.is_tensor(training):
                return tf.cond(
                    tf.cast(training, tf.bool), lambda: blended, lambda: cls_token
                )
            return blended if training else cls_token

        def compute_output_shape(self, input_shape):
            return input_shape[0]

    class WaveletPositionalEncoding(tf.keras.layers.Layer):
        """Learnable Mexican-hat wavelet positional encoding (reference WPE).

        Three learnable wavelet parameter sets (per-channel scale ``s`` and
        shift ``t``) build three 1D Mexican-hat kernels of fixed size. Each
        kernel depthwise-convolves the feature tokens along the time axis,
        the three responses are summed, projected through a linear layer and
        added to the tokens (Eqs. 10-11 of the reference paper). The CLS
        token at position 0 is carried through unchanged.

        Input  : (B, N, m) with the CLS token at position 0
        Output : (B, N, m)

        Scale parameters are stored as offsets and applied as
        ``s = 1 + param`` so every scale is positive at initialisation
        (set 1: ``param ~ N(0, 1)``, sets 2 and 3: ``param = 0``, i.e.
        ``s = 1``). Scales are not clamped afterwards, matching the
        reference behaviour.
        """

        def __init__(self, dim, kernel_size=19, **kwargs):
            super().__init__(**kwargs)
            self.dim = dim
            self.kernel_size = kernel_size
            # kernel positions: linspace(-(K-1)//2, (K-1)//2, K)
            self._positions = np.linspace(
                -((kernel_size - 1) // 2), (kernel_size - 1) // 2, kernel_size
            ).astype("float32")

        def build(self, input_shape):
            self._wavelet_params = []
            for i in range(3):
                initializer = (
                    tf.random_normal_initializer(stddev=1.0) if i == 0 else "zeros"
                )
                self._wavelet_params.append(
                    self.add_weight(
                        name=f"wavelet_{i}",
                        shape=(1, 1, 2 * self.dim),
                        initializer=initializer,
                        trainable=True,
                    )
                )
            self.projection = tf.keras.layers.Dense(
                self.dim, kernel_initializer=tf.keras.initializers.GlorotNormal()
            )
            # build the sub-layer here so its weights exist for serialisation
            self.projection.build(input_shape)
            super().build(input_shape)

        def _wavelet_kernel(self, param):
            """Build the (K, 1, m, 1) depthwise filter of one wavelet set."""
            scale = 1.0 + param[:, :, : self.dim]  # (1, 1, m), positive at init
            shift = param[:, :, self.dim :]  # (1, 1, m)
            x = self._positions[:, None, None] - shift  # (K, 1, 1, m)
            u = (x / scale) ** 2
            wavelet = (
                _MEXICAN_HAT_C * (1.0 - u) * tf.exp(-u / 2.0) / tf.sqrt(tf.abs(scale))
            )
            return tf.reshape(wavelet, (self.kernel_size, 1, self.dim, 1))

        def call(self, x):
            tokens = x[:, 1:]  # (B, N - 1, m), CLS kept separate
            tokens_4d = tf.expand_dims(tokens, axis=2)  # (B, N - 1, 1, m)
            # the reference wavelet conv is F.conv1d(padding='same'), which
            # zero-pads (unlike the inception nn.Conv1d modules, which use
            # padding_mode='replicate')
            response = 0.0
            for param in self._wavelet_params:
                kernel = self._wavelet_kernel(param)  # (K, 1, m, 1)
                response += tf.nn.depthwise_conv2d(
                    tokens_4d, kernel, strides=[1, 1, 1, 1], padding="SAME"
                )
            response = tf.squeeze(response, axis=2)  # (B, N - 1, m)
            return tf.concat([x[:, :1], tokens + self.projection(response)], axis=1)

        def compute_output_shape(self, input_shape):
            return input_shape

        def get_config(self):
            config = super().get_config()
            config.update({"dim": self.dim, "kernel_size": self.kernel_size})
            return config

    class NystromAttention(tf.keras.layers.Layer):
        """Nystrom-attention layer (reference ``nystrom_attention.py``).

        Parameters
        ----------
        dim : int
            Token feature dimension ``m`` (must equal ``heads * dim_head``).
        dim_head : int
            Per-head dimension.
        heads : int
            Number of attention heads.
        num_landmarks : int
            Number of Nystrom landmark points ``L``.
        pinv_iterations : int
            Number of Moore-Penrose pseudo-inverse power iterations.
        conv_kernel : int
            Kernel size of the per-head depthwise conv applied to the
            values (the kernel is shared across the head's ``dim_head``
            dims).
        dropout : float
            Dropout rate applied after the output projection.

        Input  : (B, N, m)
        Output : (B, N, m)

        Shapes inside ``call`` when ``N % L != 0``: the sequence is
        zero-padded at the FRONT to ``N_pad = N + (L - N % L)``, split into
        ``L`` landmark groups of length ``l = N_pad / L``; the output is
        sliced back to the last ``N`` positions.
        """

        def __init__(
            self,
            dim,
            dim_head,
            heads,
            num_landmarks,
            pinv_iterations=6,
            conv_kernel=33,
            dropout=0.2,
            **kwargs,
        ):
            super().__init__(**kwargs)
            if dim != heads * dim_head:
                raise ValueError(
                    f"dim ({dim}) must equal heads * dim_head "
                    f"({heads} * {dim_head} = {heads * dim_head})"
                )
            self.dim = dim
            self.dim_head = dim_head
            self.heads = heads
            self.num_landmarks = num_landmarks
            self.pinv_iterations = pinv_iterations
            self.conv_kernel = conv_kernel
            self.dropout_rate = dropout
            self.scale = dim_head**-0.5

        def build(self, input_shape):
            inner = self.heads * self.dim_head
            glorot = tf.keras.initializers.GlorotNormal()
            self.qkv = tf.keras.layers.Dense(
                3 * inner, use_bias=False, kernel_initializer=glorot
            )
            self.to_out = tf.keras.layers.Dense(self.dim, kernel_initializer=glorot)
            self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
            # Per-head values-conv kernel of shape (conv_kernel, heads),
            # shared across each head's dim_head channels at call time.
            self.conv_weight = self.add_weight(
                name="values_conv_kernel",
                shape=(self.conv_kernel, self.heads),
                initializer=tf.keras.initializers.RandomUniform(
                    minval=-1.0 / np.sqrt(self.conv_kernel),
                    maxval=1.0 / np.sqrt(self.conv_kernel),
                ),
                trainable=True,
            )
            # build the sub-layers here so their weights exist for
            # serialisation
            self.qkv.build(input_shape)
            self.to_out.build(input_shape)
            super().build(input_shape)

        def _moore_penrose_iterative_pinv(self, attn2):
            """Compute the iterative Moore-Penrose pseudo-inverse of attn2.

            The normalisation uses GLOBAL scalars (max row-sum x max col-sum
            over the whole tensor), exactly like the torch reference — not
            per-batch/head maxima, which converge differently through the
            power iteration.
            """
            eye = tf.eye(self.num_landmarks, dtype=attn2.dtype)
            abs_x = tf.abs(attn2)
            col = tf.reduce_sum(abs_x, axis=-1)
            row = tf.reduce_sum(abs_x, axis=-2)
            denom = tf.reduce_max(col) * tf.reduce_max(row)
            z = tf.transpose(attn2, perm=(0, 1, 3, 2)) / denom
            for _ in range(self.pinv_iterations):
                xz = tf.matmul(attn2, z)
                z = 0.25 * tf.matmul(
                    z,
                    13.0 * eye
                    - tf.matmul(xz, 15.0 * eye - tf.matmul(xz, 7.0 * eye - xz)),
                )
            return z

        def call(self, x, training=None):
            batch = tf.shape(x)[0]
            n = tf.shape(x)[1]
            m = self.num_landmarks
            h = self.heads
            d = self.dim_head

            # 1. front-pad N to a multiple of the landmark count
            pad = (m - n % m) % m
            x_padded = tf.pad(x, [[0, 0], [pad, 0], [0, 0]])
            n_pad = n + pad
            l_groups = n_pad // m

            # 2. qkv projection, split and reshape to (B, h, N_pad, d)
            qkv = self.qkv(x_padded)
            q, k, v = tf.split(qkv, 3, axis=-1)
            q = (
                tf.transpose(tf.reshape(q, (batch, n_pad, h, d)), (0, 2, 1, 3))
                * self.scale
            )
            k = tf.transpose(tf.reshape(k, (batch, n_pad, h, d)), (0, 2, 1, 3))
            v = tf.transpose(tf.reshape(v, (batch, n_pad, h, d)), (0, 2, 1, 3))

            # 3. landmark means: (B, h, L, l, d) -> (B, h, L, d)
            k_grouped = tf.reshape(k, (batch, h, m, l_groups, d))
            q_grouped = tf.reshape(q, (batch, h, m, l_groups, d))
            q_landmarks = tf.reduce_sum(q_grouped, axis=3) / tf.cast(l_groups, q.dtype)
            k_landmarks = tf.reduce_sum(k_grouped, axis=3) / tf.cast(l_groups, q.dtype)

            # 4. three softmaxed similarity matrices (reference: sim1 =
            # q·k_landmarksᵀ, sim2 = q_landmarks·k_landmarksᵀ, sim3 =
            # q_landmarks·kᵀ — sim3 uses the QUERIES' landmarks)
            attn1 = tf.nn.softmax(tf.matmul(q, k_landmarks, transpose_b=True), axis=-1)
            attn2 = tf.nn.softmax(
                tf.matmul(q_landmarks, k_landmarks, transpose_b=True), axis=-1
            )
            attn3 = tf.nn.softmax(tf.matmul(q_landmarks, k, transpose_b=True), axis=-1)

            # 5-6. Nystrom approximation: (attn1 @ inv(attn2)) @ (attn3 @ v)
            attn2_inv = self._moore_penrose_iterative_pinv(attn2)
            out = tf.matmul(tf.matmul(attn1, attn2_inv), tf.matmul(attn3, v))

            # 7. values residual: per-head depthwise conv of v along the
            # sequence, kernel shared across each head's d dims
            v_tokens = tf.reshape(
                tf.transpose(v, (0, 2, 1, 3)), (batch, n_pad, 1, h * d)
            )
            kernel = tf.repeat(
                tf.reshape(self.conv_weight, (self.conv_kernel, 1, h, 1)),
                d,
                axis=2,
            )  # (conv_kernel, 1, h*d, 1)
            v_conv = tf.nn.depthwise_conv2d(
                v_tokens, kernel, strides=[1, 1, 1, 1], padding="SAME"
            )
            v_conv = tf.transpose(
                tf.reshape(v_conv, (batch, n_pad, h, d)), (0, 2, 1, 3)
            )
            out = out + v_conv

            # 8. merge heads, drop the front padding, project
            out = tf.reshape(tf.transpose(out, (0, 2, 1, 3)), (batch, n_pad, h * d))
            out = out[:, -n:]
            out = self.to_out(out)
            return self.dropout(out, training=training)

        def compute_output_shape(self, input_shape):
            return input_shape

        def get_config(self):
            config = super().get_config()
            config.update(
                {
                    "dim": self.dim,
                    "dim_head": self.dim_head,
                    "heads": self.heads,
                    "num_landmarks": self.num_landmarks,
                    "pinv_iterations": self.pinv_iterations,
                    "conv_kernel": self.conv_kernel,
                    "dropout": self.dropout_rate,
                }
            )
            return config

    # register for keras model serialisation (checkpointing in the
    # DeepClassifier base saves and reloads the whole graph)
    try:
        register = tf.keras.saving.register_keras_serializable
    except AttributeError:  # keras 3 shimmed under tf.keras without .saving
        from keras import saving

        register = saving.register_keras_serializable
    register = register(package="aeon.networks._timemil")
    for layer_class in (
        PadToMinTime,
        ReplicatePad,
        ClsToken,
        TakeClsToken,
        WarmupBlend,
        WaveletPositionalEncoding,
        NystromAttention,
    ):
        register(layer_class)

    _custom_layers = {
        "PadToMinTime": PadToMinTime,
        "ReplicatePad": ReplicatePad,
        "ClsToken": ClsToken,
        "TakeClsToken": TakeClsToken,
        "WarmupBlend": WarmupBlend,
        "WaveletPositionalEncoding": WaveletPositionalEncoding,
        "NystromAttention": NystromAttention,
    }
    return _custom_layers


class TimeMILNetwork(BaseDeepLearningNetwork):
    """TimeMIL network: time-aware multiple instance learning for TSC.

    Implements the TimeMIL architecture [1] (torch reference ported to the
    aeon TensorFlow stack). Each time point is treated as an instance of a
    bag (the series). The pipeline is:

    1. Input ``x`` has shape ``(B, T, C)`` — time-major, as in
       :class:`~aeon.networks.InceptionNetwork`. If ``T < 21`` (the largest
       Inception kernel), the time axis is symmetrically padded to 21 first.
    2. **InceptionTime feature extractor**: 2 sequential InceptionBlocks,
       each of 3 InceptionModules plus a 1x1-conv + batch-norm residual
       from the block input (output = ReLU(sum)). Each module concatenates a
       bottleneck 1x1 conv (32 channels, only if the input has more than one
       channel), three same-padded convs with kernel sizes [10, 20, 40] and
       a max-pool(3, stride 1) + 1x1-conv branch, then batch-norm and ReLU.
       With ``out_channels = m_dim // 4`` per branch the feature dim is
       ``4 * out_channels = m_dim``.
       Shapes: ``(B, T', C) -> (B, T', m_dim)``, ``T' = max(T, 21)``.
    3. **Global token**: mean over the time axis, ``(B, 1, m_dim)``.
    4. A learnable CLS token ``(1, 1, m_dim)`` is prepended:
       ``(B, T' + 1, m_dim)``. Token count ``N = T' + 1``.
    5. **Wavelet positional encoding (WPE1)**: three learnable Mexican-hat
       wavelet kernels (size 19, one per channel) depthwise-convolve the
       feature tokens along time; responses are summed, linearly projected
       and added (CLS token unchanged). Shape preserved.
    6. **TransLayer1**: ``x = x + NystromAttention(LayerNorm(x))``.
       NystromAttention uses 8 heads of dimension ``m_dim // 8``,
       ``L = m_dim // 2`` landmarks and 6 pseudo-inverse iterations. When
       ``N % L != 0`` the sequence is zero-padded at the front to a multiple
       of ``L`` and sliced back afterwards. Shape preserved.
    7. **WPE2** — an independent second wavelet encoding — then
       **TransLayer2**.
    8. The CLS token ``x[:, 0]`` is taken, blended with the global token
       during training (``0.1 * cls + 0.99 * global``, reference constants
       kept verbatim — they intentionally do not sum to 1) and passed
       through the head ``Linear(m_dim, m_dim) -> ReLU -> Dropout``.

    The network output is the head's hidden representation with shape
    ``(B, m_dim)``; when used through
    :class:`~aeon.classification.deep_learning.TimeMILClassifier` the base
    ``DeepClassifier`` appends the final ``Dense(n_classes, softmax)``,
    producing class probabilities of shape ``(B, n_classes)``.

    Parameters
    ----------
    m_dim : int, default = 128
        Feature dimension of the tokens; must be divisible by 4 and by
        ``num_heads``. Sets the extractor branch width (``m_dim // 4``),
        the attention inner dim (``num_heads`` heads of ``m_dim //
        num_heads``) and the landmark count (``m_dim // 2``).
    dropout : float, default = 0.2
        Dropout rate in the attention output projection and the head.
    use_warmup : bool, default = True
        Whether to blend the CLS token with the global token during
        training (reference behaviour). The blend is disabled at inference.
    num_heads : int, default = 8
        Number of attention heads.
    pinv_iterations : int, default = 6
        Iterations of the Moore-Penrose pseudo-inverse approximation.
    residual_conv_kernel : int, default = 33
        Kernel size of the depthwise conv applied to attention values.
    wavelet_kernel_size : int, default = 19
        Fixed size of the Mexican-hat wavelet kernels.
    min_series_length : int, default = 21
        Series shorter than this are padded on the time axis before the
        extractor.

    References
    ----------
    .. [1] Wu et al. TimeMIL: Advancing Multivariate Time Series
    Classification via a Time-aware Multiple Instance Learning, ICML 2024,
    https://arxiv.org/abs/2405.03140

    Examples
    --------
    >>> from aeon.networks import TimeMILNetwork
    >>> network = TimeMILNetwork(m_dim=16)
    >>> input_layer, output_layer = network.build_network((21, 2))
    """

    _config = {
        **BaseDeepLearningNetwork._config,
        "structure": "encoder",
    }

    def __init__(
        self,
        m_dim=128,
        dropout=0.2,
        use_warmup=True,
        num_heads=8,
        pinv_iterations=6,
        residual_conv_kernel=33,
        wavelet_kernel_size=19,
        min_series_length=21,
    ):
        self.m_dim = m_dim
        self.dropout = dropout
        self.use_warmup = use_warmup
        self.num_heads = num_heads
        self.pinv_iterations = pinv_iterations
        self.residual_conv_kernel = residual_conv_kernel
        self.wavelet_kernel_size = wavelet_kernel_size
        self.min_series_length = min_series_length

        super().__init__()

    def _check_params(self):
        if self.m_dim % self.num_heads != 0:
            raise ValueError(
                f"m_dim ({self.m_dim}) must be divisible by num_heads "
                f"({self.num_heads})"
            )
        if self.m_dim % 4 != 0:
            raise ValueError(f"m_dim ({self.m_dim}) must be divisible by 4")

    @staticmethod
    def _replicate_pad(x, kernel_size):
        """Pad the time axis with edge-replicated values (torch 'replicate').

        Split as torch 'same' does, so the following 'valid' conv reproduces
        a torch 'same'-padded replicate convolution.
        """
        left = (kernel_size - 1) // 2
        right = kernel_size - 1 - left
        layers = _get_custom_layers()
        return layers["ReplicatePad"](left=left, right=right)(x)

    def _inception_module(self, input_tensor, out_channels):
        """InceptionModule: bottleneck + [10, 20, 40] convs + pooled branch.

        Shapes: ``(B, T', c_in) -> (B, T', 4 * out_channels)``. The
        bottleneck is only applied when the input has more than one channel.
        Convolutions use torch-faithful edge-replicated 'same' padding
        (manual pad + 'valid' conv) and biases, matching the reference
        implementation.
        """
        import tensorflow as tf

        if int(input_tensor.shape[-1]) > 1:
            input_inception = tf.keras.layers.Conv1D(
                filters=32, kernel_size=1, padding="same", use_bias=True
            )(input_tensor)
        else:
            input_inception = input_tensor

        conv_list = []
        for k in (10, 20, 40):
            padded = self._replicate_pad(input_inception, k)
            conv_list.append(
                tf.keras.layers.Conv1D(
                    filters=out_channels, kernel_size=k, padding="valid", use_bias=True
                )(padded)
            )
        pooled = tf.keras.layers.MaxPool1D(pool_size=3, strides=1, padding="same")(
            input_tensor
        )
        conv_list.append(
            tf.keras.layers.Conv1D(
                filters=out_channels, kernel_size=1, padding="same", use_bias=True
            )(pooled)
        )

        x = tf.keras.layers.Concatenate(axis=2)(conv_list)
        x = tf.keras.layers.BatchNormalization(epsilon=1e-5)(x)
        return tf.keras.layers.Activation("relu")(x)

    def _inception_block(self, input_tensor, out_channels):
        """InceptionBlock: 3 modules + 1x1-conv + BN residual, ReLU output.

        Shapes: ``(B, T', c_in) -> (B, T', 4 * out_channels)``.
        """
        import tensorflow as tf

        x = input_tensor
        for _ in range(3):
            x = self._inception_module(x, out_channels)

        shortcut = tf.keras.layers.Conv1D(
            filters=int(x.shape[-1]), kernel_size=1, padding="same", use_bias=True
        )(input_tensor)
        shortcut = tf.keras.layers.BatchNormalization(epsilon=1e-5)(shortcut)
        x = tf.keras.layers.Add()([x, shortcut])
        return tf.keras.layers.Activation("relu")(x)

    def _transformer_layer(self, x):
        """TransLayer: ``x + NystromAttention(LayerNorm(x))``, shape preserved."""
        import tensorflow as tf

        normed = tf.keras.layers.LayerNormalization(epsilon=1e-5)(x)
        layers = _get_custom_layers()
        attention = layers["NystromAttention"](
            dim=self.m_dim,
            dim_head=self.m_dim // self.num_heads,
            heads=self.num_heads,
            num_landmarks=self.m_dim // 2,
            pinv_iterations=self.pinv_iterations,
            conv_kernel=self.residual_conv_kernel,
            dropout=self.dropout,
        )(normed)
        return tf.keras.layers.Add()([x, attention])

    def build_base_graph(self, x):
        """Construct the network graph without input and output layers.

        Input ``(B, T, C)`` -> output ``(B, m_dim)``: the CLS token after
        the warmup blend and the head's hidden layer.

        Parameters
        ----------
        x : a keras input tensor of shape (B, T, C)
            Input series in time-major layout.

        Returns
        -------
        output_layer : a keras tensor of shape (B, m_dim)
        """
        import tensorflow as tf

        self._check_params()
        layers = _get_custom_layers()
        out_channels = self.m_dim // 4

        # 1. pad short series up to the largest kernel size
        t = x.shape[1]
        if t is not None and t < self.min_series_length:
            x = layers["PadToMinTime"](pad_amount=self.min_series_length - t)(x)

        # 2. InceptionTime feature extractor: (B, T', C) -> (B, T', m_dim)
        x = self._inception_block(x, out_channels)
        x = self._inception_block(x, out_channels)

        # 3-4. global token and learnable CLS token: (B, T' + 1, m_dim)
        global_token = tf.keras.layers.GlobalAveragePooling1D(keepdims=True)(x)
        x = layers["ClsToken"](dim=self.m_dim)(x)

        # 5-7. wavelet PE + Nystrom transformer, twice
        for _ in range(2):
            x = layers["WaveletPositionalEncoding"](
                dim=self.m_dim, kernel_size=self.wavelet_kernel_size
            )(x)
            x = self._transformer_layer(x)

        # 8-9. classification from the CLS token only
        cls_out = layers["TakeClsToken"]()(x)
        if self.use_warmup:
            cls_out = layers["WarmupBlend"]()([cls_out, global_token])

        # 10. head up to the classifier's output Dense
        head = tf.keras.layers.Dense(
            self.m_dim, kernel_initializer=tf.keras.initializers.GlorotNormal()
        )(cls_out)
        head = tf.keras.layers.Activation("relu")(head)
        return tf.keras.layers.Dropout(self.dropout)(head)

    def build_network(self, input_shape, **kwargs):
        """Construct a network and return its input and output layers.

        Parameters
        ----------
        input_shape : tuple of shape = (n_timepoints (m), n_channels (d))
            The shape of the data fed into the input layer.

        Returns
        -------
        input_layer : a keras layer
        output_layer : a keras layer
        """
        import tensorflow as tf

        input_layer = tf.keras.layers.Input(input_shape)
        output_layer = self.build_base_graph(input_layer)

        return input_layer, output_layer
