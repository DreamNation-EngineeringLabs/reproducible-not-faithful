import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from hel.models.utils import positive_semidefinite_init
from hel.models.leapfrog_dynamics import (
    apply_rnn_leapfrog_rhel,
    apply_rnn_leapfrog_bptt,
    apply_rnn_leapfrog_eprop,
    apply_rnn_leapfrog_truncated_bptt,
)


class RNNSingleLayer(eqx.Module):
    """Hamiltonian RNN layer (leapfrog integration); `training_algo` selects how gradients are computed."""
    linear_encoder: eqx.nn.Linear
    W: jax.Array
    b: jax.Array
    alpha: jax.Array
    beta: jax.Array
    dt: jax.Array = eqx.field(static=True)
    training_algo: str = eqx.field(static=True)
    epsilon: float = eqx.field(static=True)
    truncate_len: int = eqx.field(static=True)

    def __init__(self, N, N_input, training_algo, epsilon, truncated_len, dt,
                 beta_value, w_init_type, w_init_min=None, w_init_max=None, precision=None, *, key):
        dtype = jnp.float64 if precision == "float64" else jnp.float32
        if w_init_type != 'positive_semi-definite':
            raise ValueError(f"Unknown w_init_type: {w_init_type}")

        linear_encoder_key, W_key, alpha_key, key = jr.split(key, 4)
        self.linear_encoder = eqx.nn.Linear(N_input, N, key=linear_encoder_key)
        w_init_min = 0.5 if w_init_min is None else w_init_min
        w_init_max = 1.0 if w_init_max is None else w_init_max
        self.W = positive_semidefinite_init(w_init_min, w_init_max)(W_key, (N, N), dtype)
        self.b = jnp.zeros((N,), dtype=dtype)
        self.alpha = jr.uniform(alpha_key, shape=(N,), dtype=dtype, minval=0.0, maxval=1.0)
        self.beta = jnp.array([beta_value], dtype=dtype)
        self.dt = jnp.array([dt], dtype=dtype)
        self.epsilon = epsilon
        self.training_algo = training_algo
        self.truncate_len = truncated_len

    def __call__(self, x):
        x_encoded = jax.vmap(self.linear_encoder)(x)
        vjp_arg = (x_encoded, self.W, self.b, self.alpha, self.beta, self.dt, self.epsilon)
        if self.training_algo == "HEL":
            return apply_rnn_leapfrog_rhel(vjp_arg)
        elif self.training_algo == "BPTT":
            return apply_rnn_leapfrog_bptt(vjp_arg)
        elif self.training_algo == "BPTT-TRUNCATED":
            return apply_rnn_leapfrog_truncated_bptt(vjp_arg, self.truncate_len)
        elif self.training_algo == "EPROP":
            return apply_rnn_leapfrog_eprop(vjp_arg)
        else:
            raise ValueError(f"Unknown training algorithm: {self.training_algo}")


# ---- RNN Model ----

class RNN(eqx.Module):
    """Hamiltonian RNN layer followed by a linear readout."""
    rnn: eqx.Module
    linear_layer: eqx.nn.Linear
    classification: bool
    output_step: int = eqx.field(static=True)

    def __init__(self, N_input, hidden_size, output_dim, classification, output_step,
                 beta_value=None, precision=None, dt=None,
                 epsilon=None, training_algo=None, truncated_len=None,
                 w_init_type=None, w_init_max=None, w_init_min=None, *, key):
        """
        Args:
            N_input: Input dimension
            hidden_size: Hidden state size
            output_dim: Output dimension
            classification: Whether this is a classification task
            output_step: Output step size (regression only)
            beta_value: Beta parameter
            precision: Precision ("float32" or "float64")
            dt: Time step
            epsilon: Nudging amplitude (HEL)
            training_algo: "HEL", "BPTT", "BPTT-TRUNCATED" or "EPROP"
            truncated_len: Truncation length (truncated BPTT)
            w_init_type: Weight initialization type
            key: PRNG key
        """
        # The third key was used by a removed layer; kept so initialisations are unchanged.
        rnn_key, linear_layer_key, _ = jr.split(key, 3)
        self.rnn = RNNSingleLayer(N=hidden_size, N_input=N_input,
                    beta_value=beta_value, precision=precision, dt=dt, epsilon=epsilon,
                    training_algo=training_algo, truncated_len=truncated_len,
                    w_init_type=w_init_type, w_init_max=w_init_max, w_init_min=w_init_min, key=rnn_key)
        self.linear_layer = eqx.nn.Linear(hidden_size, output_dim, key=linear_layer_key)
        self.classification = classification
        self.output_step = output_step

    def __call__(self, x):
        x = self.rnn(x)

        # Output layer
        if self.classification:
            x = jnp.mean(x, axis=0)
            x = self.linear_layer(x)
        else:
            x = x[self.output_step - 1 :: self.output_step]
            x = jax.nn.tanh(jax.vmap(self.linear_layer)(x))
        return x
