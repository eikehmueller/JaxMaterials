import functools

import jax
import numpy as np
import pytest
from fixtures import (
    grid_spec,
    grid_spec_small,
    initialise_isotropic_material,
    perturbed_parameters,
    reference_parameters,
    rng,
    get_parallel_gridspec,
)
from jax import numpy as jnp
from jax.experimental.multihost_utils import process_allgather
from jax.test_util import check_vjp

from jaxmaterials.solver._backend import (
    _lippmann_schwinger_adjoint_jax,
    _lippmann_schwinger_jax,
    solve,
)
from jaxmaterials.solver.hooke import compute_sigma_anisotropic, compute_sigma_isotropic
from jaxmaterials.solver.lippmann_schwinger import (
    lippmann_schwinger,
    lippmann_schwinger_anisotropic,
    lippmann_schwinger_isotropic,
)

jax.config.update("jax_enable_x64", True)


def compute_sigma_inelastic(
    epsilon: jax.Array, params: dict[str, jax.Array]
) -> jax.Array:
    """Compute stress from strain for inelastic material

    Returns :math:`\\sigma_{ij} = \\sigma_{ij}(\\epsilon_{kl})` for a ficticious inelastic material.
    Voigt notation ``{00,11,22,01,02,12}`` is used for the stress and strain tensor.

    Parameters
    ==========
    epsilon :
        strain field :math:`\\epsilon`
    params :
        Lame parameters :math:`\\lambda` and :math:`\\mu`, dictionary
        of the form ``{"lambda":lambda, "mu":mu}``, where ``lambda`` and ``mu`` are
        of shape ``(nx,ny,nz)``

    Returns
    =======
    jax.Array
        stress field :math:`\\sigma` of shape ``(6,nx,ny,nz)``, using Voigt notation for indexing.
    """
    tr_epsilon = epsilon[0, ...] + epsilon[1, ...] + epsilon[2, ...]
    sigma = 2 * params["mu"] / (
        1 + 0.1 * jnp.linalg.norm(tr_epsilon, axis=0)
    ) * epsilon + params["lambda"] * jnp.stack(
        3 * [tr_epsilon] + 3 * [jnp.zeros(epsilon.shape[-3:], dtype=epsilon.dtype)]
    )
    return sigma


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 1, 2, 4, 8])
def test_adjoint_isotropic(grid_spec, rng, dtype, depth):
    """Check that isotropic adjoint solver converges in a small number of iterations"""
    f_rhs = rng.normal(size=(6, grid_spec.nx, grid_spec.ny, grid_spec.nz)).astype(dtype)
    params = initialise_isotropic_material(grid_spec, rng, dtype)
    ref_params = reference_parameters(params)
    epsilon = jnp.zeros((6, grid_spec.nx, grid_spec.ny, grid_spec.nz), dtype=dtype)
    _, its = _lippmann_schwinger_adjoint_jax(
        compute_sigma_isotropic,
        epsilon,
        params,
        f_rhs,
        ref_params,
        grid_spec,
        tol=1.0e-6 if dtype == np.float32 else 1.0e-12,
        depth=depth,
        maxits=32,
        dynamic_stopping=True,
        verbose=1,
    )
    assert its < 10 if dtype == np.float32 else 20


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 1, 2, 4, 8])
def test_adjoint_anisotropic(grid_spec, rng, dtype, depth):
    """Check that anisotropic adjoint solver converges in a small number of iterations"""
    f_rhs = rng.normal(size=(6, grid_spec.nx, grid_spec.ny, grid_spec.nz)).astype(dtype)
    params_isotropic = initialise_isotropic_material(grid_spec, rng, dtype)
    ref_params = reference_parameters(params_isotropic)
    params = perturbed_parameters(rng, params_isotropic, delta=0.1)
    epsilon = jnp.zeros((6, grid_spec.nx, grid_spec.ny, grid_spec.nz), dtype=dtype)
    _, its = _lippmann_schwinger_adjoint_jax(
        compute_sigma_anisotropic,
        epsilon,
        params,
        f_rhs,
        ref_params,
        grid_spec,
        tol=1.0e-6 if dtype == np.float32 else 1.0e-12,
        depth=depth,
        maxits=32,
        dynamic_stopping=True,
        verbose=1,
    )
    assert its < 10 if dtype == np.float32 else 21


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 4])
def test_vjp_isotropic_finite_difference(grid_spec_small, rng, dtype, depth):
    """Compare custom gradient with adjoint method to finite difference approximation"""
    params = initialise_isotropic_material(grid_spec_small, rng, dtype)
    epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
    tol = 1.0e-6 if dtype == jnp.float32 else 1.0e-12

    def loss_fn(params, epsilon_bar):
        epsilon, sigma = lippmann_schwinger_isotropic(
            params,
            epsilon_bar,
            grid_spec_small,
            tol=tol,
            depth=depth,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    rtol = 1.0e-7 if dtype == jnp.float64 else 4.0e-3
    check_vjp(
        loss_fn,
        functools.partial(jax.vjp, loss_fn),
        args=(params, epsilon_bar),
        rtol=rtol,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 4])
def test_vjp_anisotropic_finite_difference(grid_spec_small, rng, dtype, depth):
    """Compare custom gradient with adjoint method to finite difference approximation"""
    params = initialise_isotropic_material(grid_spec_small, rng, dtype)
    epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
    params_anisotropic = perturbed_parameters(rng, params, delta=0.1)
    tol = 1.0e-6 if dtype == jnp.float32 else 1.0e-12
    ref_params = {
        field: 1 / 2 * (np.min(params[field]) + np.max(params[field]))
        for field in params.keys()
    }

    def loss_fn(params_anisotropic, epsilon_bar):
        epsilon, sigma = lippmann_schwinger_anisotropic(
            params_anisotropic,
            epsilon_bar,
            ref_params,
            grid_spec_small,
            tol=tol,
            depth=depth,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    rtol = 1.0e-5 if dtype == jnp.float64 else 8.0e-2
    check_vjp(
        loss_fn,
        functools.partial(jax.vjp, loss_fn),
        args=(params_anisotropic, epsilon_bar),
        rtol=rtol,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 4])
def test_vjp_inelastic_finite_difference(grid_spec_small, rng, dtype, depth):
    """Compare custom gradient with adjoint method to finite difference approximation"""
    params = initialise_isotropic_material(grid_spec_small, rng, dtype)
    ref_params = reference_parameters(params)
    epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
    tol = 1.0e-6 if dtype == jnp.float32 else 1.0e-12

    def loss_fn(params, epsilon_bar):
        epsilon, sigma = lippmann_schwinger(
            compute_sigma_inelastic,
            params,
            epsilon_bar,
            ref_params,
            grid_spec_small,
            tol=tol,
            depth=depth,
            verbose=1,
        )

        return jnp.sum(sigma**2)

    rtol = 1.0e-7 if dtype == jnp.float64 else 1.0e-2
    check_vjp(
        loss_fn,
        functools.partial(jax.vjp, loss_fn),
        args=(params, epsilon_bar),
        rtol=rtol,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 4])
def test_vjp_isotropic(grid_spec_small, rng, dtype, depth):
    """Verify that for fixed number of iteration custom gradient with adjoint method matches JAX gradient"""
    params = initialise_isotropic_material(grid_spec_small, rng, dtype)
    ref_params = reference_parameters(params)
    epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
    tol = 1.0e-20
    maxits = 32
    delta_epsilon_initial = jnp.zeros((6, *grid_spec_small.extents), dtype=dtype)

    def loss_fn_adjoint(params, epsilon_bar):
        epsilon, sigma = solve(
            compute_sigma_isotropic,
            params,
            epsilon_bar,
            delta_epsilon_initial,
            ref_params,
            grid_spec_small,
            tol=tol,
            maxits=maxits,
            depth=depth,
            stopping_criterion="AMITEX",
            dynamic_stopping=False,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    def loss_fn(params, epsilon_bar):
        epsilon, sigma = _lippmann_schwinger_jax(
            compute_sigma_isotropic,
            params,
            epsilon_bar,
            delta_epsilon_initial,
            ref_params,
            grid_spec_small,
            tol=tol,
            depth=depth,
            maxits=maxits,
            stopping_criterion="AMITEX",
            dynamic_stopping=False,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    g_adjoint = jax.grad(loss_fn_adjoint, argnums=(0, 1))(params, epsilon_bar)
    g_autodiff = jax.grad(loss_fn, argnums=(0, 1))(params, epsilon_bar)
    rtol = 1.0e-12 if dtype == jnp.float64 else 4.0e-3
    for x, y in zip(jax.tree.flatten(g_adjoint)[0], jax.tree.flatten(g_autodiff)[0]):
        print("||x|| = ", np.linalg.norm(x), "||y|| = ", np.linalg.norm(y))
        assert np.linalg.norm(x - y) / np.linalg.norm(y) < rtol


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 4])
def test_vjp_anisotropic(grid_spec_small, rng, dtype, depth):
    """Verify that for fixed number of iteration custom gradient with adjoint method matches JAX gradient"""
    params = initialise_isotropic_material(grid_spec_small, rng, dtype)
    ref_params = reference_parameters(params)
    epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
    params_anisotropic = perturbed_parameters(rng, params, delta=0.1)
    tol = 1.0e-20
    maxits = 32
    delta_epsilon_initial = jnp.zeros((6, *grid_spec_small.extents), dtype=dtype)

    def loss_fn_adjoint(params_anisotropic, epsilon_bar):
        epsilon, sigma = solve(
            compute_sigma_anisotropic,
            params_anisotropic,
            epsilon_bar,
            delta_epsilon_initial,
            ref_params,
            grid_spec_small,
            tol=tol,
            maxits=maxits,
            depth=depth,
            stopping_criterion="AMITEX",
            dynamic_stopping=False,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    def loss_fn(params_anisotropic, epsilon_bar):
        epsilon, sigma = _lippmann_schwinger_jax(
            compute_sigma_anisotropic,
            params_anisotropic,
            epsilon_bar,
            delta_epsilon_initial,
            ref_params,
            grid_spec_small,
            tol=tol,
            depth=depth,
            maxits=maxits,
            stopping_criterion="AMITEX",
            dynamic_stopping=False,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    g_adjoint = jax.grad(
        loss_fn_adjoint,
        argnums=(0, 1),
    )(params_anisotropic, epsilon_bar)
    g_autodiff = jax.grad(
        loss_fn,
        argnums=(0, 1),
    )(params_anisotropic, epsilon_bar)
    rtol = 1.0e-11 if dtype == jnp.float64 else 2.0e-4
    assert all(
        np.linalg.norm(x - y) / np.linalg.norm(y) < rtol
        for x, y in zip(jax.tree.flatten(g_adjoint)[0], jax.tree.flatten(g_autodiff)[0])
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [0, 4])
def test_vjp_inelastic(grid_spec_small, rng, dtype, depth):
    """Verify that for fixed number of iteration custom gradient with adjoint method matches JAX gradient"""
    params = initialise_isotropic_material(grid_spec_small, rng, dtype)
    ref_params = reference_parameters(params)
    epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
    tol = 1.0e-20
    maxits = 256
    delta_epsilon_initial = jnp.zeros((6, *grid_spec_small.extents), dtype=dtype)

    def loss_fn_adjoint(params, epsilon_bar):
        epsilon, sigma = solve(
            compute_sigma_inelastic,
            params,
            epsilon_bar,
            delta_epsilon_initial,
            ref_params,
            grid_spec_small,
            tol=tol,
            maxits=maxits,
            depth=depth,
            stopping_criterion="AMITEX",
            dynamic_stopping=False,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    def loss_fn(params, epsilon_bar):
        epsilon, sigma = _lippmann_schwinger_jax(
            compute_sigma_inelastic,
            params,
            epsilon_bar,
            delta_epsilon_initial,
            ref_params,
            grid_spec_small,
            tol=tol,
            depth=depth,
            maxits=maxits,
            stopping_criterion="AMITEX",
            dynamic_stopping=False,
            verbose=1,
        )
        return jnp.sum(sigma**2)

    g_adjoint = jax.grad(loss_fn_adjoint, argnums=(0, 1))(params, epsilon_bar)
    g_autodiff = jax.grad(loss_fn, argnums=(0, 1))(params, epsilon_bar)
    rtol = 1.0e-11 if dtype == jnp.float64 else 1.0e-5

    assert all(
        np.linalg.norm(x - y) / np.linalg.norm(y) < rtol
        for x, y in zip(jax.tree.flatten(g_adjoint)[0], jax.tree.flatten(g_autodiff)[0])
    )


@pytest.mark.parallel(nprocs=6)
@pytest.mark.parametrize("depth", [0, 2, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_distributed(rng, depth, dtype):
    """Verify that the adjoint computation works when run in a distributed memory configuration

    Compare the results of a sequential run and a run on 6 cores in a distributed
    memory configuration.

    :arg rng: random number generator
    :arg depth: depth of Anderson acceleration
    :arg dtype: data type (single or double precision)
    """
    try:
        jax.distributed.initialize(cluster_detection_method="mpi4py")

        tol = 1.0e-4 if dtype == np.float32 else 1.0e-12
        epsilon_bar = np.array([2.1, 0.9, 0.8, 0.4, 0.9, 0.5], dtype=dtype)
        grid_spec_sequential, _ = get_parallel_gridspec(None)
        params_sequential = initialise_isotropic_material(
            grid_spec_sequential, rng, dtype
        )

        def loss_fn(params, epsilon_bar, grid_spec):
            epsilon, sigma = lippmann_schwinger_isotropic(
                params,
                epsilon_bar,
                grid_spec=grid_spec,
                tol=0.1 * tol,
                depth=depth,
                verbose=1,
            )
            return jnp.sum(epsilon**2 + sigma**2)

        # ==== Sequential run ====
        grad_fn = jax.grad(loss_fn, argnums=(0, 1))
        g_params_sequential, g_epsilon_bar_sequential = grad_fn(
            params_sequential, epsilon_bar, grid_spec_sequential
        )

        # ==== Parallel run ====
        grid_spec_distributed, sharding = get_parallel_gridspec("pencil")
        with jax.set_mesh(sharding.mesh):
            params_distributed = {
                key: jax.make_array_from_callback(
                    value.shape, sharding, lambda index, value=value: value[index]
                )
                for key, value in params_sequential.items()
            }
            grad_fn = jax.grad(loss_fn, argnums=(0, 1))
            g_params_distributed, g_epsilon_bar = grad_fn(
                params_distributed, epsilon_bar, grid_spec_distributed
            )
            g_params = process_allgather(g_params_distributed, tiled=True)

        # Verify that gradients are in fact distributed
        for g in g_params_distributed.values():
            assert not g.is_fully_addressable
        assert (
            np.linalg.norm(g_epsilon_bar_sequential - g_epsilon_bar)
            / np.linalg.norm(g_epsilon_bar_sequential)
            < tol
        )
        for key in ("mu", "lambda"):
            assert (
                np.linalg.norm(g_params_sequential[key] - g_params[key])
                / np.linalg.norm(g_params_sequential[key])
                < tol
            )
    finally:
        jax.distributed.shutdown()
