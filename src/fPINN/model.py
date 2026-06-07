import torch
import torch.nn as nn


class FeedForwardNN(nn.Module):
    def __init__(self, layers, activation=None):
        super().__init__()
        self.activation = activation if activation is not None else nn.Tanh()
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
        )
        self._init_weights()

    def _init_weights(self):
        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.linears[:-1]:
            x = self.activation(layer(x))
        return self.linears[-1](x)


class FractionalPoissonModel(nn.Module):
    """1D fractional Poisson PINN with a hard Dirichlet boundary ansatz."""

    def __init__(self, layers, x_min=0.0, x_max=1.0, activation=None):
        super().__init__()
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.net = FeedForwardNN(layers, activation=activation)

    def _scale_input(self, x):
        return 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0

    def _boundary_factor(self, x):
        return (x - self.x_min) * (self.x_max - x)

    def forward(self, x):
        scaled_x = self._scale_input(x)
        raw_u = self.net(scaled_x)
        return self._boundary_factor(x) * raw_u


class SpaceTimeFractionalModel(nn.Module):
    """1D space-time fPINN ansatz with hard initial and Dirichlet constraints."""

    def __init__(
        self,
        layers,
        x_min=0.0,
        x_max=1.0,
        t_min=0.0,
        t_max=1.0,
        initial_condition=None,
        activation=None,
    ):
        super().__init__()
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.initial_condition = initial_condition
        self.net = FeedForwardNN(layers, activation=activation)

    def _scale_x(self, x):
        return 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0

    def _scale_t(self, t):
        return 2.0 * (t - self.t_min) / (self.t_max - self.t_min) - 1.0

    def _boundary_factor(self, x):
        return (x - self.x_min) * (self.x_max - x)

    def _initial_value(self, x):
        if self.initial_condition is None:
            return torch.zeros_like(x)
        return self.initial_condition(x).reshape_as(x)

    def forward(self, xt):
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        scaled_xt = torch.cat([self._scale_x(x), self._scale_t(t)], dim=1)
        raw_u = self.net(scaled_xt)
        return self._initial_value(x) + (t - self.t_min) * self._boundary_factor(x) * raw_u


class RiemannLiouvilleODEModel(nn.Module):
    """1D fractional ODE ansatz satisfying y(0)=0 for the benchmark cases."""

    def __init__(self, layers, x_min=0.0, x_max=1.0, activation=None):
        super().__init__()
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.net = FeedForwardNN(layers, activation=activation)

    def _scale_input(self, x):
        return 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0

    def forward(self, x):
        return (x - self.x_min) * self.net(self._scale_input(x))


fPINNModel = FractionalPoissonModel
