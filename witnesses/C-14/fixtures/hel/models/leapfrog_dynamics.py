import equinox as eqx
import jax
import jax.numpy as jnp
from jax.lax import stop_gradient
from functools import partial

from hel.models.hamiltonians import (
    grad_state_potential, 
    grad_state_kinetic, 
    grad_parameters_potential
)



@jax.jit
def apply_rnn_leapfrog(rnn_arg, carry_ini):
    W_in_u_elements, eps_nudging, W, b, alpha, beta, dt = rnn_arg

    def state_update_leapfrog(carry, input_nudging):
        pi, phi = carry
        W_in_u_element, eps_nudging = input_nudging

        # Run RNN for one step
        phi_half = phi + 0.5 * dt * grad_state_kinetic(pi)
        pi = pi - dt * grad_state_potential(phi_half, W_in_u_element, W, b, alpha, beta)
        phi = phi_half + 0.5 * dt * grad_state_kinetic(pi)
        pi += eps_nudging

        return (pi, phi), (pi, phi, phi_half)

    # loop over the input sequence
    _, (pi, phi, phi_half) = jax.lax.scan(state_update_leapfrog, carry_ini, (W_in_u_elements, eps_nudging))

    return (pi, phi, phi_half)



@jax.jit
def apply_rnn_leapfrog_bptt(vjp_arg):
    W_in_u_elements, W, b, alpha, beta, dt, _ = vjp_arg

    carry_ini = (jnp.zeros_like(vjp_arg[2]), jnp.zeros_like(vjp_arg[2]))
    vjp_arg = (W_in_u_elements, jnp.zeros_like(W_in_u_elements), W, b, alpha, beta, dt)

    pi, phi, _ = apply_rnn_leapfrog(vjp_arg, carry_ini)

    return phi


@partial(jax.jit, static_argnums=(1,))
def apply_rnn_leapfrog_truncated_bptt(vjp_arg, chunk_size):
    W_in_u_elements, W, b, alpha, beta, dt, _ = vjp_arg
    seq_len = W_in_u_elements.shape[0]

    def single_step(carry, W_in_u_element):
        pi, phi = carry
        
        # Run RNN for one step
        phi_half = phi + 0.5 * dt * grad_state_kinetic(pi)
        pi = pi - dt * grad_state_potential(phi_half, W_in_u_element, W, b, alpha, beta)
        phi = phi_half + 0.5 * dt * grad_state_kinetic(pi)
        
        return (pi, phi), phi
    
    def process_chunk(carry, chunk_inputs):
        # Run RNN on chunk with gradients
        final_carry, phi_chunk = jax.lax.scan(single_step, carry, chunk_inputs)
        # Detach carry for next chunk
        detached_carry = jax.tree.map(stop_gradient, final_carry)
        return detached_carry, phi_chunk
    
    # Split sequence into chunks
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    padded_inputs = jnp.concatenate([
        W_in_u_elements,
        jnp.zeros((num_chunks * chunk_size - seq_len,) + W_in_u_elements.shape[1:])
    ])
    chunks = padded_inputs.reshape(num_chunks, chunk_size, -1)
    
    # Process each chunk
    initial_carry = (jnp.zeros_like(b), jnp.zeros_like(b))
    _, phi_chunks = jax.lax.scan(process_chunk, initial_carry, chunks)
    
    # Flatten and trim to original sequence length
    return phi_chunks.reshape(-1, *b.shape)[:seq_len]


@jax.jit
def apply_rnn_leapfrog_eprop(vjp_arg, args=None):
    W_in_u_elements, W, b, alpha, beta, dt, _ = vjp_arg
    
    def state_update(carry, W_in_u_element):
        pi, phi, pi_grad, phi_grad = carry
        
        # Forward pass variables (stop gradient to prevent automatic differentiation)
        phi_half = stop_gradient(phi + 0.5 * dt * grad_state_kinetic(pi))
        pi_new = stop_gradient(pi - dt * grad_state_potential(phi_half, W_in_u_element, W, b, alpha, beta))
        phi_new = stop_gradient(phi_half + 0.5 * dt * grad_state_kinetic(pi_new))

        # phi_grad and pi_grad have phi, pi dyna but keep their gradients
        phi_grad_corrected = phi + phi_grad
        phi_grad_corrected -= stop_gradient(phi_grad)
        pi_grad_corrected = pi_grad + pi
        pi_grad_corrected -= stop_gradient(pi_grad)

        # Duplicate variables for gradient computation
        phi_half_grad = phi_grad_corrected + 0.5 * dt * grad_state_kinetic(pi_grad_corrected)
        pi_grad_new = pi_grad_corrected - dt * grad_state_potential(stop_gradient(phi_half_grad), W_in_u_element, W, b, alpha, beta)
        phi_grad_new = phi_half_grad + 0.5 * dt * grad_state_kinetic(pi_grad_new)
        pi_grad_new -= dt * grad_state_potential(phi_grad_corrected, jnp.zeros_like(W_in_u_element), W, jnp.zeros_like(b), jnp.zeros_like(alpha), beta)
        pi_grad_new += dt * stop_gradient(grad_state_potential(phi_grad_corrected, jnp.zeros_like(W_in_u_element), W, jnp.zeros_like(b), jnp.zeros_like(alpha), beta))

        return (pi_new, phi_new, pi_grad_new, phi_grad_new), (pi_new, phi_new, pi_grad_new, phi_grad_new)

    carry_ini = (jnp.zeros_like(vjp_arg[2]), jnp.zeros_like(vjp_arg[2]), jnp.zeros_like(vjp_arg[2]), jnp.zeros_like(vjp_arg[2]))
    _, (pi, phi, pi_grad, phi_grad) = jax.lax.scan(state_update, carry_ini, W_in_u_elements)

    return phi_grad


@eqx.filter_custom_vjp
@jax.jit
def apply_rnn_leapfrog_rhel(vjp_arg):
    W_in_u_elements, W, b, alpha, beta, dt, _ = vjp_arg

    carry_ini = (jnp.zeros_like(vjp_arg[2]), jnp.zeros_like(vjp_arg[2]))
    vjp_arg = (W_in_u_elements, jnp.zeros_like(W_in_u_elements), W, b, alpha, beta, dt)

    pi, phi, _ = apply_rnn_leapfrog(vjp_arg, carry_ini)

    return phi

@apply_rnn_leapfrog_rhel.def_fwd
def fn_fwd(perturbed, vjp_arg):
    W_in_u_elements, W, b, alpha, beta, dt, _ = vjp_arg

    carry_ini = (jnp.zeros_like(vjp_arg[2]), jnp.zeros_like(vjp_arg[2]))
    vjp_arg = (W_in_u_elements, jnp.zeros_like(W_in_u_elements), W, b, alpha, beta, dt)

    pi, phi, _ = apply_rnn_leapfrog(vjp_arg, carry_ini)

    return phi, (pi[-1], phi[-1])

@apply_rnn_leapfrog_rhel.def_bwd
def fn_bwd(residuals, grad_obj, perturbed, vjp_arg):
    W_in_u_elements, W, b, alpha, beta, dt, epsilon = vjp_arg

    W_in_u_elements_reversed = W_in_u_elements[::-1, :]
    nudging_reversed = grad_obj[::-1, :]
    epsilons = jnp.array([+epsilon, -epsilon]) # jnp.array([+epsilon, jnp.zeros_like(epsilon)])

    def dynamics_and_grads(W_in_u_elements_reversed, nudging_reversed, W, b, alpha, beta, dt, epsilon):
        eps_nudging = epsilon * nudging_reversed

        # perturbation already at the beginning
        pi_end, phi_end = residuals
        carry_ini = (-pi_end + eps_nudging[0], phi_end)
        eps_nudging_reversed = jnp.concatenate([eps_nudging[1:], jnp.zeros_like(eps_nudging[:1])])

        # compute the dynamics
        rnn_arg = (W_in_u_elements_reversed, eps_nudging_reversed, W, b, alpha, beta, dt)
        pi, phi, phi_half = apply_rnn_leapfrog(rnn_arg, carry_ini)

        grads_t_single_phase = jax.vmap(grad_parameters_potential, in_axes=(0, 0, None, None, None, None))(
            phi_half[:, :], W_in_u_elements_reversed, W, b, alpha, beta
        )
        
        # average gradient over time
        grads_single_phase = [jnp.sum(grads, axis=0) if i != 0 else grads[::-1] for i, grads in enumerate(grads_t_single_phase)]

        # add the null gradients
        full_grads_single_phase = (
            grads_single_phase[0],
            grads_single_phase[1],
            grads_single_phase[2],
            grads_single_phase[3],
            grads_single_phase[4],
            jnp.zeros_like(dt),
            jnp.zeros_like(epsilon),
        )
        return full_grads_single_phase

    # run dynamics_and_grads twice: with epsilon = +ε and epsilon = 0
    full_grads = jax.vmap(dynamics_and_grads, in_axes=(None, None, None, None, None, None, None, 0))(
        W_in_u_elements_reversed, nudging_reversed, W, b, alpha, beta, dt, epsilons
    )

    # do the contrastive gradient
    grads_rhel = jax.tree.map(lambda x: - dt * (x[0] - x[1]) / (2 * epsilon), full_grads)

    return grads_rhel

