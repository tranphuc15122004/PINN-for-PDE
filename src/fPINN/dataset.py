from dataclasses import dataclass

import torch

try:
    from .operators import (
        fractional_laplacian_matrix_1d,
        riemann_liouville_left_matrix_1d,
    )
except ImportError:  # pragma: no cover - supports direct script execution.
    from operators import fractional_laplacian_matrix_1d, riemann_liouville_left_matrix_1d


@dataclass
class FractionalPoissonBatch:
    x: torch.Tensor
    interior_idx: torch.Tensor
    operator_matrix: torch.Tensor
    forcing: torch.Tensor
    exact_solution: torch.Tensor
    diffusion_coefficient: float
    h: float


class FractionalPoisson1DDataset:
    """Static-grid dataset for a 1D fractional Poisson demo.

    The dataset stores the grid, the dense operator matrix, and the forcing term
    computed from a manufactured exact solution.
    """

    def __init__(
        self,
        x_min,
        x_max,
        num_points,
        alpha,
        exact_solution,
        diffusion_coefficient=1.0,
        include_normalization=True,
        device="cpu",
        dtype=None,
    ):
        if dtype is None:
            dtype = torch.get_default_dtype()

        self.device = device
        self.dtype = dtype
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.num_points = int(num_points)
        self.alpha = float(alpha)
        self.diffusion_coefficient = float(diffusion_coefficient)
        self.include_normalization = bool(include_normalization)
        self.exact_solution_fn = exact_solution

        if self.num_points < 3:
            raise ValueError("num_points must be at least 3 including boundaries.")
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min.")
        if self.diffusion_coefficient == 0.0:
            raise ValueError("diffusion_coefficient must be non-zero.")

        self.x = torch.linspace(
            self.x_min, self.x_max, self.num_points, device=device, dtype=dtype
        ).unsqueeze(1)
        self.h = (self.x_max - self.x_min) / (self.num_points - 1)

        self.interior_idx = torch.arange(1, self.num_points - 1, device=device)
        self.operator_matrix = fractional_laplacian_matrix_1d(
            self.num_points,
            self.alpha,
            self.h,
            device=device,
            dtype=dtype,
            include_normalization=self.include_normalization,
        )

        with torch.no_grad():
            self.exact_solution = self.exact_solution_fn(self.x).reshape(-1, 1)
            self.forcing = (
                self.diffusion_coefficient
                * (self.operator_matrix @ self.exact_solution)
            )

    def full_batch(self):
        return FractionalPoissonBatch(
            x=self.x,
            interior_idx=self.interior_idx,
            operator_matrix=self.operator_matrix,
            forcing=self.forcing,
            exact_solution=self.exact_solution,
            diffusion_coefficient=self.diffusion_coefficient,
            h=self.h,
        )

    def test_grid(self, num_points=1000):
        x_test = torch.linspace(
            self.x_min,
            self.x_max,
            int(num_points),
            device=self.device,
            dtype=self.dtype,
        ).unsqueeze(1)
        with torch.no_grad():
            u_test = self.exact_solution_fn(x_test).reshape(-1, 1)
        return x_test, u_test


FractionalDataset = FractionalPoisson1DDataset


@dataclass
class RiemannLiouvilleODEBatch:
    x: torch.Tensor
    residual_idx: torch.Tensor
    operator_matrix: torch.Tensor
    forcing: torch.Tensor
    exact_solution: torch.Tensor
    alpha: float
    h: float


class RiemannLiouvilleODE1DDataset:
    """Uniform-grid dataset for left-sided Riemann-Liouville ODEs."""

    def __init__(
        self,
        x_min,
        x_max,
        num_points,
        alpha,
        exact_solution,
        forcing,
        reaction_coefficient=0.0,
        device="cpu",
        dtype=None,
    ):
        if dtype is None:
            dtype = torch.get_default_dtype()

        self.device = device
        self.dtype = dtype
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.num_points = int(num_points)
        self.alpha = float(alpha)
        self.reaction_coefficient = float(reaction_coefficient)
        self.exact_solution_fn = exact_solution
        self.forcing_fn = forcing

        if self.num_points < 2:
            raise ValueError("num_points must be at least 2.")
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min.")

        self.x = torch.linspace(
            self.x_min, self.x_max, self.num_points, device=device, dtype=dtype
        ).unsqueeze(1)
        self.h = (self.x_max - self.x_min) / (self.num_points - 1)
        self.residual_idx = torch.arange(1, self.num_points, device=device)
        self.operator_matrix = riemann_liouville_left_matrix_1d(
            self.num_points,
            self.alpha,
            self.h,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            self.exact_solution = self.exact_solution_fn(self.x).reshape(-1, 1)
            self.forcing = torch.as_tensor(
                self.forcing_fn(self.x), device=device, dtype=dtype
            ).reshape(-1, 1)

    def full_batch(self):
        return RiemannLiouvilleODEBatch(
            x=self.x,
            residual_idx=self.residual_idx,
            operator_matrix=self.operator_matrix,
            forcing=self.forcing,
            exact_solution=self.exact_solution,
            alpha=self.alpha,
            h=self.h,
        )

    def test_points(self, points):
        x_test = torch.as_tensor(points, device=self.device, dtype=self.dtype).reshape(
            -1, 1
        )
        with torch.no_grad():
            u_test = self.exact_solution_fn(x_test).reshape(-1, 1)
        return x_test, u_test


@dataclass
class SpaceTimeFractionalADEBatch:
    inputs: torch.Tensor
    x: torch.Tensor
    t: torch.Tensor
    forcing: torch.Tensor
    space_operator: torch.Tensor
    interior_x_idx: torch.Tensor
    positive_t_idx: torch.Tensor
    h: float
    dt: float


class SpaceTimeFractionalADE1DDataset:
    """Tensor-product grid for 1D space-time fractional ADE residuals."""

    def __init__(
        self,
        x_min,
        x_max,
        t_min,
        t_max,
        num_x,
        num_t,
        alpha,
        forcing,
        exact_solution=None,
        initial_condition=None,
        diffusion_coefficient=1.0,
        velocity=0.0,
        include_normalization=True,
        device="cpu",
        dtype=None,
    ):
        if dtype is None:
            dtype = torch.get_default_dtype()

        self.device = device
        self.dtype = dtype
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.num_x = int(num_x)
        self.num_t = int(num_t)
        self.alpha = float(alpha)
        self.diffusion_coefficient = float(diffusion_coefficient)
        self.velocity = float(velocity)
        self.include_normalization = bool(include_normalization)
        self.forcing_fn = forcing
        self.exact_solution_fn = exact_solution
        self.initial_condition_fn = initial_condition

        if self.num_x < 3:
            raise ValueError("num_x must be at least 3 including boundaries.")
        if self.num_t < 2:
            raise ValueError("num_t must be at least 2 including initial time.")
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min.")
        if self.t_max <= self.t_min:
            raise ValueError("t_max must be greater than t_min.")

        self.x = torch.linspace(
            self.x_min, self.x_max, self.num_x, device=device, dtype=dtype
        ).unsqueeze(1)
        self.t = torch.linspace(
            self.t_min, self.t_max, self.num_t, device=device, dtype=dtype
        ).unsqueeze(1)
        self.h = (self.x_max - self.x_min) / (self.num_x - 1)
        self.dt = (self.t_max - self.t_min) / (self.num_t - 1)

        x_grid, t_grid = torch.meshgrid(
            self.x.squeeze(1), self.t.squeeze(1), indexing="ij"
        )
        self.x_grid = x_grid
        self.t_grid = t_grid
        self.inputs = torch.stack([x_grid.reshape(-1), t_grid.reshape(-1)], dim=1)

        self.interior_x_idx = torch.arange(1, self.num_x - 1, device=device)
        self.positive_t_idx = torch.arange(1, self.num_t, device=device)
        self.space_operator = fractional_laplacian_matrix_1d(
            self.num_x,
            self.alpha,
            self.h,
            device=device,
            dtype=dtype,
            include_normalization=self.include_normalization,
        )

        with torch.no_grad():
            self.forcing = torch.as_tensor(
                self.forcing_fn(self.x_grid, self.t_grid),
                device=device,
                dtype=dtype,
            )
            if self.forcing.ndim == 0:
                self.forcing = self.forcing.expand_as(self.x_grid)
            if self.exact_solution_fn is None:
                self.exact_solution = None
            else:
                self.exact_solution = torch.as_tensor(
                    self.exact_solution_fn(self.x_grid, self.t_grid),
                    device=device,
                    dtype=dtype,
                )
                if self.exact_solution.ndim == 0:
                    self.exact_solution = self.exact_solution.expand_as(self.x_grid)

    def full_batch(self):
        return SpaceTimeFractionalADEBatch(
            inputs=self.inputs,
            x=self.x,
            t=self.t,
            forcing=self.forcing,
            space_operator=self.space_operator,
            interior_x_idx=self.interior_x_idx,
            positive_t_idx=self.positive_t_idx,
            h=self.h,
            dt=self.dt,
        )

    def test_grid(self):
        if self.exact_solution is None:
            return self.inputs, None
        return self.inputs, self.exact_solution.reshape(-1, 1)
