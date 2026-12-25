import jax.numpy as jnp
import jax.random as jr


def positive_semidefinite_init(w_init_min: float, w_init_max: float):
    """Initializer that creates positive semi-definite matrices via W = W_temp.T @ W_temp."""

    def init(key, shape, dtype=jnp.float32):
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError("positive_semidefinite_init only supports square matrices")

        W_temp = jr.uniform(key, shape, dtype=dtype, minval=w_init_min, maxval=w_init_max)
        return W_temp.T @ W_temp

    return init
