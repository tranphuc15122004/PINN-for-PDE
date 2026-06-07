import math

import torch


def get_gl_weights(alpha, num_terms, device=None, dtype=None):
    """Return shifted Grunwald-Letnikov binomial weights."""

    alpha = float(alpha)
    num_terms = int(num_terms)
    if not 1.0 < alpha <= 2.0:
        raise ValueError("alpha must be in (1, 2] for the shifted GL stencil.")
    if num_terms < 1:
        raise ValueError("num_terms must be positive.")

    if dtype is None:
        dtype = torch.get_default_dtype()

    weights = torch.zeros(num_terms, device=device, dtype=dtype)
    weights[0] = 1.0
    for k in range(1, num_terms):
        weights[k] = weights[k - 1] * (k - 1 - alpha) / k
    return weights


def get_fractional_binomial_weights(alpha, num_terms, device=None, dtype=None):
    """Return GL weights for a positive fractional derivative order."""

    alpha = float(alpha)
    num_terms = int(num_terms)
    if alpha <= 0.0:
        raise ValueError("alpha must be positive.")
    if num_terms < 1:
        raise ValueError("num_terms must be positive.")

    if dtype is None:
        dtype = torch.get_default_dtype()

    weights = torch.zeros(num_terms, device=device, dtype=dtype)
    weights[0] = 1.0
    for k in range(1, num_terms):
        weights[k] = weights[k - 1] * (k - 1 - alpha) / k
    return weights


def riemann_liouville_left_matrix_1d(
    num_points,
    alpha,
    h,
    device=None,
    dtype=None,
):
    r"""Build a left-sided GL matrix for :math:`D_{0+}^\alpha y`.

    The matrix uses the standard one-sided Grunwald-Letnikov approximation

    .. math::
        D_{0+}^\alpha y(x_i) \approx h^{-\alpha}
        \sum_{k=0}^{i} (-1)^k {\alpha \choose k} y(x_{i-k}).

    It is intended for the fractional ODE benchmarks in ``problem.md`` where
    ``0 < alpha < 1``.
    """

    num_points = int(num_points)
    alpha = float(alpha)
    h = float(h)
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1) for this RL benchmark.")
    if h <= 0.0:
        raise ValueError("h must be positive.")

    if dtype is None:
        dtype = torch.get_default_dtype()

    weights = get_fractional_binomial_weights(
        alpha, num_points, device=device, dtype=dtype
    )
    operator = torch.zeros((num_points, num_points), device=device, dtype=dtype)
    for i in range(num_points):
        operator[i, : i + 1] = torch.flip(weights[: i + 1], dims=[0])
    return (h ** (-alpha)) * operator


def c_alpha_1d(alpha):
    r"""Return :math:`C_{\alpha,1}` from the fPINN fractional Laplacian."""

    alpha = float(alpha)
    if not 1.0 < alpha <= 2.0:
        raise ValueError("alpha must be in (1, 2].")
    return 1.0 / (2.0 * math.cos(alpha * math.pi / 2.0))


def fractional_laplacian_matrix_1d(
    num_points,
    alpha,
    h,
    device=None,
    dtype=None,
    include_normalization=True,
):
    r"""Build the 1D shifted-GL matrix for :math:`(-\Delta)^{\alpha/2}`.

    This implements Eq. (18) of Pang, Lu, and Karniadakis, fPINNs, SIAM J.
    Sci. Comput. 41(4), 2019, in one spatial dimension:

    .. math::
        (-\Delta)^{\alpha/2}u(x_i)
        \approx C_{\alpha,1}\{D^\alpha_{+1}u(x_i)
        + D^\alpha_{-1}u(x_i)\}.

    The directional derivatives use the shifted Grunwald-Letnikov formula from
    Eq. (17). Boundary rows are zero because the model ansatz enforces the
    homogeneous Dirichlet conditions.

    Set ``include_normalization=False`` only to reproduce the unnormalized
    DeepXDE-style convention :math:`D^\alpha_{+1}+D^\alpha_{-1}`.
    """

    num_points = int(num_points)
    alpha = float(alpha)
    h = float(h)
    if num_points < 3:
        raise ValueError("num_points must be at least 3 including boundaries.")
    if not 1.0 < alpha <= 2.0:
        raise ValueError("alpha must be in (1, 2].")
    if h <= 0.0:
        raise ValueError("h must be positive.")

    if dtype is None:
        dtype = torch.get_default_dtype()

    weights = get_gl_weights(alpha, num_points, device=device, dtype=dtype)
    operator = torch.zeros((num_points, num_points), device=device, dtype=dtype)

    for i in range(1, num_points - 1):
        # D^alpha_{+1}: columns 1..i+1 receive w_i, ..., w_0.
        operator[i, 1 : i + 2] = torch.flip(weights[: i + 1], dims=[0])

        # D^alpha_{-1}: columns i-1..N-2 receive w_0, ..., w_{N-1-i}.
        operator[i, i - 1 : num_points - 1] += weights[: num_points - i]

    scale = h ** (-alpha)
    if include_normalization:
        scale *= c_alpha_1d(alpha)
    return scale * operator


def apply_fractional_laplacian_1d(u_values, operator_matrix):
    """Apply a precomputed 1D fractional Laplacian matrix."""

    return operator_matrix @ u_values


def get_l1_weights(gamma, num_steps, device=None, dtype=None):
    """Return L1 weights for the Caputo time-fractional derivative."""

    gamma = float(gamma)
    num_steps = int(num_steps)
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative.")

    if dtype is None:
        dtype = torch.get_default_dtype()

    weights = torch.zeros(num_steps, device=device, dtype=dtype)
    for k in range(num_steps):
        weights[k] = (k + 1) ** (1 - gamma) - k ** (1 - gamma)
    return weights


def time_fractional_caputo_l1(u_vals, gamma, dt):
    """Approximate the Caputo derivative at the last time in ``u_vals``.

    ``u_vals`` is expected to have shape ``(num_spatial_points, num_times)``.
    This helper is not used by the static Poisson trainer, but it is kept
    correct for future space-time fPINN extensions.
    """

    gamma = float(gamma)
    dt = float(dt)
    if dt <= 0.0:
        raise ValueError("dt must be positive.")

    num_steps = u_vals.shape[1]
    if num_steps < 2:
        return torch.zeros_like(u_vals[:, :1])

    weights = get_l1_weights(
        gamma,
        num_steps - 1,
        device=u_vals.device,
        dtype=u_vals.dtype,
    )
    u_diffs = u_vals[:, 1:] - u_vals[:, :-1]
    integral_sum = torch.matmul(u_diffs, torch.flip(weights, dims=[0]).unsqueeze(1))
    factor = 1.0 / (math.gamma(2.0 - gamma) * (dt**gamma))
    return factor * integral_sum


def caputo_l1_grid(u_grid, gamma, dt):
    """Approximate the Caputo derivative at every time level of a 2D grid.

    ``u_grid`` has shape ``(num_x, num_t)``. The returned tensor has the same
    shape; column zero is set to zero because the Caputo derivative is evaluated
    only for positive time levels in the fPINN residual.
    """

    gamma = float(gamma)
    dt = float(dt)
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if u_grid.ndim != 2:
        raise ValueError("u_grid must have shape (num_x, num_t).")

    num_t = u_grid.shape[1]
    derivative = torch.zeros_like(u_grid)
    if num_t < 2:
        return derivative

    weights = get_l1_weights(
        gamma,
        num_t - 1,
        device=u_grid.device,
        dtype=u_grid.dtype,
    )
    u_diffs = u_grid[:, 1:] - u_grid[:, :-1]
    factor = 1.0 / (math.gamma(2.0 - gamma) * (dt**gamma))

    for n in range(1, num_t):
        derivative[:, n] = factor * torch.sum(
            weights[:n].unsqueeze(0) * torch.flip(u_diffs[:, :n], dims=[1]),
            dim=1,
        )

    return derivative
