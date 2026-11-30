"""Relative convergence used for convergence tests

See discussion in Section :ref:`sec:stopping_criterion` on how the relative divergence is used to check whether the Lippmann Schwinger solver has converged.
"""

import jax
import numpy as np
from jax import numpy as jnp

from jaxmaterials.common import GridSpec
from jaxmaterials.solver.derivatives import backward_divergence

__all__ = ["relative_divergence", "relative_divergence_fourier"]


def relative_divergence(
    sigma: jax.Array, grid_spec: GridSpec, normalisation: str = "AMITEX"
) -> jax.Array:
    """Relative divergence of stress :math:`\\sigma` in real space

    Computes the ratio

    .. math::

        R(\\sigma) = \\begin{cases} 
            \\frac{\\sqrt{\\langle\\|D^-\\cdot \\sigma\\|^2\\rangle}}{\\|\\langle \\sigma \\rangle\\|} 
              & \\text{for normalisation=AMITEX}\\
            \\frac{\\Delta x\\;\\Delta y\\;\\Delta z\\sqrt{\\langle\\|D^-\\cdot \\sigma\\|^2\\rangle}}
                  {\\sqrt{\\langle(\\Delta y\\Delta z)^2 \\|\\sigma\\cdot e_x\\|^2 
                  + (\\Delta x\\Delta z)^2 \\|\\sigma\\cdot e_y\\|^2
                  + (\\Delta x\\Delta y)^2 \\|\\sigma\\cdot e_z\\|^2\\rangle}} & \\text{otherwise}
        \\end{cases}

    defined in Section :ref:`sec:stopping_criterion`.

    Parameters
    ==========
    sigma :
        stress :math:`\\sigma`, array of shape ``(6,nx,ny,nz)``
    grid_spec :
        specification of computational grid
    normalisation :
        normalisation to use, must be "AMITEX" or "Moulinec-Suquet"

    Returns
    =======
    float :
        ratio :math:`R(\\sigma)`
    """
    mesh = jax.sharding.get_abstract_mesh()
    sigma_full = sigma if mesh.empty else jax.sharding.reshard(sigma, jax.P())
    dsigma = backward_divergence(sigma_full, grid_spec)
    dsigma_nrm = jnp.sqrt(jnp.sum(dsigma**2))
    if normalisation == "AMITEX":
        D_sq_nrm = jnp.sqrt(
            jnp.sum(
                (grid_spec.dy * grid_spec.dz) ** 2
                * (sigma[0] ** 2 + sigma[3] ** 2 + sigma[4] ** 2)
                + (grid_spec.dx * grid_spec.dz) ** 2
                * (sigma[1] ** 2 + sigma[3] ** 2 + sigma[5] ** 2)
                + (grid_spec.dx * grid_spec.dy) ** 2
                * (sigma[2] ** 2 + sigma[4] ** 2 + sigma[5] ** 2)
            )
        )
        dV = grid_spec.dx * grid_spec.dy * grid_spec.dz
        return dV * dsigma_nrm / D_sq_nrm
    elif normalisation == "Moulinec-Suquet":
        sigma_avg = jnp.mean(sigma, axis=[1, 2, 3])
        sigma_avg_nrm = jnp.sqrt(
            jnp.sum(sigma_avg[:3] ** 2) + 2 * jnp.sum(sigma_avg[3:] ** 2)
        )
        return dsigma_nrm / (jnp.sqrt(grid_spec.number_of_voxels) * sigma_avg_nrm)
    else:
        raise RuntimeError(f"Unknown normalisation: {normalisation}")


def relative_divergence_fourier(
    sigma_hat: jax.Array,
    xi: jax.Array,
    grid_spec: GridSpec,
    normalisation: str = "AMITEX",
) -> jax.Array:
    """Relative divergence of stress :math:`\\sigma` in Fourier space

    Computes the ratio

    .. math::

        \\widehat{R}(\\widehat{\\sigma}) = \\frac{\\sqrt{N\\langle\\|\\xi\\cdot \\widehat{\\sigma}\\|^2\\rangle}}{\\|\\widehat{\\sigma}_{\\boldsymbol{\\xi}=0}\\|}

    or the corresponding expression for the AMITEX stopping criterion defined in
    Section :ref:`sec:stopping_criterion`. Here :math:`\\boldsymbol{\\xi}` are the
    Fourier vectors computed in :py:func:`jaxmaterials.solver.fourier.get_xi`.

    Parameters
    ==========
    sigma_hat :
        stress :math:`\\sigma` in Fourier space, array of shape ``(6,nx,ny,nz)``
    xi :
        Fourier vectors, array of shape ``(6,nx,ny,nz)``
    grid_spec :
        specification of computational grid
    normalisation :
        normalisation to use, must be "AMITEX" or "Moulinec-Suquet"

    Returns
    =======
    float
        ratio :math:`\\widehat{R}(\\widehat{\\sigma})`
    """
    dsigma_hat = jnp.stack(
        [
            xi[0, ...] * sigma_hat[0, ...]
            + xi[1, ...] * sigma_hat[3, ...]
            + xi[2, ...] * sigma_hat[4, ...],
            xi[0, ...] * sigma_hat[3, ...]
            + xi[1, ...] * sigma_hat[1, ...]
            + xi[2, ...] * sigma_hat[5, ...],
            xi[0, ...] * sigma_hat[4, ...]
            + xi[1, ...] * sigma_hat[5, ...]
            + xi[2, ...] * sigma_hat[2, ...],
        ]
    )
    nzh = grid_spec.nz // 2 + 1
    scaling_factor = np.zeros(xi.shape[-1])
    scaling_factor[0] = 1
    scaling_factor[1:nzh] = 2
    if grid_spec.nz % 2 == 0:
        scaling_factor[nzh - 1] = 1
    dsigma_nrm = jnp.sqrt(
        jnp.sum(scaling_factor[None, None, None, :] * jnp.abs(dsigma_hat) ** 2)
    )

    if normalisation == "AMITEX":
        D_hat_sq = (
            (grid_spec.dy * grid_spec.dz) ** 2
            * (
                jnp.abs(sigma_hat[0, ...]) ** 2
                + jnp.abs(sigma_hat[3, ...]) ** 2
                + jnp.abs(sigma_hat[4, ...]) ** 2
            )
            + (grid_spec.dx * grid_spec.dz) ** 2
            * (
                jnp.abs(sigma_hat[1, ...]) ** 2
                + jnp.abs(sigma_hat[3, ...]) ** 2
                + jnp.abs(sigma_hat[5, ...]) ** 2
            )
            + (grid_spec.dx * grid_spec.dy) ** 2
            * (
                jnp.abs(sigma_hat[2, ...]) ** 2
                + jnp.abs(sigma_hat[4, ...]) ** 2
                + jnp.abs(sigma_hat[5, ...]) ** 2
            )
        )
        D_hat_nrm = jnp.sqrt(jnp.sum(scaling_factor[None, None, None, :] * D_hat_sq))
        dV = grid_spec.dx * grid_spec.dy * grid_spec.dz
        return dV * dsigma_nrm / D_hat_nrm
    elif normalisation == "Moulinec-Suquet":

        def zero_component(u):
            mesh = jax.sharding.get_abstract_mesh()
            if mesh.empty:
                return u[:, 0, 0, 0]
            else:

                @jax.shard_map(
                    in_specs=jax.typeof(sigma_hat).sharding.spec,
                    out_specs=jax.P(None),
                )
                def _reduce_zero(local_u):
                    idx = jnp.stack(
                        [jax.lax.axis_index(axis) for axis in mesh.axis_names]
                    )
                    value = jnp.where(
                        jnp.all(idx == 0),
                        local_u[:, 0, 0, 0],
                        jnp.zeros_like(local_u[:, 0, 0, 0]),
                    )
                    return jax.lax.psum(jnp.real(value), mesh.axis_names)

                return _reduce_zero(u)

        sigma_hat_zero = jnp.real(zero_component(sigma_hat))
        sigma_hat_zero_nrm = jnp.sqrt(
            jnp.sum(sigma_hat_zero[:3] ** 2) + 2 * jnp.sum(sigma_hat_zero[3:] ** 2)
        )
        return dsigma_nrm / sigma_hat_zero_nrm
    else:
        raise RuntimeError(f"Unknown normalisation: {normalisation}")
