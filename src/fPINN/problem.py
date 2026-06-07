from dataclasses import dataclass

import torch

try:
    from .operators import caputo_l1_grid
except ImportError:  # pragma: no cover - supports direct script execution.
    from operators import caputo_l1_grid


def _as_column_residual(values):
    return values.reshape(-1, 1)


@dataclass
class StaticFractionalPoisson1DProblem:
    r"""Residual builder for ``c (-Delta)^(alpha/2) u = f``."""

    def residual(self, model, dataset):
        u_pred = model(dataset.x)
        frac_u = dataset.diffusion_coefficient * (dataset.operator_matrix @ u_pred)
        residual = (
            frac_u[dataset.interior_idx]
            - dataset.forcing[dataset.interior_idx]
        )
        return residual, {"u": u_pred}


@dataclass
class RiemannLiouvilleODE1DProblem:
    r"""Residual builder for ``D_{0+}^alpha y - lambda y = f``."""

    def residual(self, model, dataset):
        y_pred = model(dataset.x)
        rl_derivative = dataset.operator_matrix @ y_pred
        residual = (
            rl_derivative[dataset.residual_idx]
            - dataset.reaction_coefficient * y_pred[dataset.residual_idx]
            - dataset.forcing[dataset.residual_idx]
        )
        return residual, {"y": y_pred, "rl_derivative": rl_derivative}


@dataclass
class SpaceTimeFractionalADE1DProblem:
    r"""Residual builder for a 1D space-time fractional ADE.

    The residual corresponds to the paper convention

    .. math::
        \partial_t^\gamma u + c(-\Delta)^{\alpha/2}u + v u_x - f = 0.

    The Caputo derivative and fractional Laplacian are discretized, while
    ``u_x`` is computed through PyTorch automatic differentiation.
    """

    gamma: float

    def residual(self, model, dataset):
        inputs = dataset.inputs.detach().clone().requires_grad_(True)
        u_flat = model(inputs)
        u_grid = u_flat.reshape(dataset.num_x, dataset.num_t)

        caputo_t = caputo_l1_grid(u_grid, self.gamma, dataset.dt)
        frac_space = dataset.diffusion_coefficient * (
            dataset.space_operator @ u_grid
        )

        if dataset.velocity == 0.0:
            advection = torch.zeros_like(u_grid)
        else:
            grad_u = torch.autograd.grad(
                u_flat,
                inputs,
                grad_outputs=torch.ones_like(u_flat),
                create_graph=True,
                retain_graph=True,
            )[0]
            advection = dataset.velocity * grad_u[:, 0].reshape(
                dataset.num_x, dataset.num_t
            )

        residual_grid = caputo_t + frac_space + advection - dataset.forcing
        residual = residual_grid[
            dataset.interior_x_idx[:, None],
            dataset.positive_t_idx[None, :],
        ]
        return _as_column_residual(residual), {
            "u": u_grid,
            "caputo_t": caputo_t,
            "frac_space": frac_space,
            "advection": advection,
        }
