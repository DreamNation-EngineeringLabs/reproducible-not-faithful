import jax
import jax.numpy as jnp


def kinetic(pi):
    """Kinetic Hamiltonian for single-layer models."""
    return 0.5 * sum(pi**2)

grad_state_kinetic = jax.grad(kinetic, argnums=(0))



# ------ Potential single layer for eprop, truncated bptt... -------------

def potential(phi, W_in_u, W, b, alpha, beta):
    """Compute the potential Hamiltonian of the RNN.

    Args:
        phi: (N,) state vector
        W_in_u: (N,) input vector
        W: (N, N) recurrent weight matrix
        b: (N,) bias vector
        alpha: (N,) per-neuron alpha parameters
        beta: (N,) per-neuron beta parameters
    """
    norm_term = 0.5 * jnp.sum(alpha * phi**2) * 0.0 # 0.0 to disable normalization
    input_term = jnp.tanh(phi).T @ W_in_u
    bias_term = b.T @ jnp.tanh(phi)
    tanh_phi_beta = jnp.tanh(beta * phi) # Element-wise multiplication for per-neuron beta
    rec_term = 0.5 * jnp.dot(tanh_phi_beta, (1 / beta ) * (W @ tanh_phi_beta))
    return jnp.sum(input_term + rec_term + bias_term + norm_term)

grad_state_potential = jax.grad(potential, argnums=(0))
grad_parameters_potential = jax.grad(potential, argnums=(1, 2, 3, 4, 5))

