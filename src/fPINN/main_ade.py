from pathlib import Path

import torch

try:
    from .dataset import SpaceTimeFractionalADE1DDataset
    from .model import SpaceTimeFractionalModel
    from .operators import caputo_l1_grid
    from .problem import SpaceTimeFractionalADE1DProblem
    from .trainer import GenericFPINNTrainer
except ImportError:  # pragma: no cover - supports `python main_ade.py`.
    from dataset import SpaceTimeFractionalADE1DDataset
    from model import SpaceTimeFractionalModel
    from operators import caputo_l1_grid
    from problem import SpaceTimeFractionalADE1DProblem
    from trainer import GenericFPINNTrainer


def spatial_profile(x):
    return (x * (1.0 - x)) ** 2


def spatial_profile_x(x):
    return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x)


def initial_condition(x):
    return spatial_profile(x)


def exact_solution(x, t):
    return spatial_profile(x) * (1.0 + t)


def zero_forcing(x, t):
    return torch.zeros_like(x + t)


def build_manufactured_forcing(dataset, gamma):
    exact_grid = exact_solution(dataset.x_grid, dataset.t_grid)
    caputo_t = caputo_l1_grid(exact_grid, gamma, dataset.dt)
    frac_space = dataset.diffusion_coefficient * (
        dataset.space_operator @ exact_grid
    )
    advection = dataset.velocity * spatial_profile_x(dataset.x_grid) * (
        1.0 + dataset.t_grid
    )
    return caputo_t + frac_space + advection


def save_results_artifact(dataset, u_pred, save_path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "inputs": dataset.inputs.detach().cpu(),
            "u_true": dataset.exact_solution.reshape(-1, 1).detach().cpu(),
            "u_pred": u_pred.detach().cpu(),
            "alpha": dataset.alpha,
            "gamma": dataset.gamma,
            "diffusion_coefficient": dataset.diffusion_coefficient,
            "velocity": dataset.velocity,
        },
        save_path,
    )
    print(f"Saved ADE comparison artifact to {save_path}")


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_default_dtype(torch.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    alpha = 1.6
    gamma = 0.8
    diffusion_coefficient = 0.2
    velocity = 0.1

    dataset = SpaceTimeFractionalADE1DDataset(
        x_min=0.0,
        x_max=1.0,
        t_min=0.0,
        t_max=1.0,
        num_x=48,
        num_t=32,
        alpha=alpha,
        forcing=zero_forcing,
        exact_solution=exact_solution,
        initial_condition=initial_condition,
        diffusion_coefficient=diffusion_coefficient,
        velocity=velocity,
        device=device,
        dtype=torch.float64,
    )
    dataset.gamma = gamma
    dataset.forcing = build_manufactured_forcing(dataset, gamma)

    model = SpaceTimeFractionalModel(
        [2, 64, 64, 64, 1],
        x_min=dataset.x_min,
        x_max=dataset.x_max,
        t_min=dataset.t_min,
        t_max=dataset.t_max,
        initial_condition=initial_condition,
        activation=torch.nn.Tanh(),
    ).to(device)

    problem = SpaceTimeFractionalADE1DProblem(gamma=gamma)
    trainer = GenericFPINNTrainer(
        model,
        dataset,
        problem,
        lr=1e-3,
        lbfgs_max_iter=100,
    )

    print("--- Training fPINN for the 1D space-time fractional ADE ---")
    history = trainer.fit(adam_epochs=1500, log_every=150)

    inputs_test, u_true = dataset.test_grid()
    with torch.no_grad():
        u_pred = trainer.predict(inputs_test)
    rel_l2 = trainer.relative_l2_error(inputs_test, u_true)
    max_abs = float(torch.max(torch.abs(u_pred - u_true)).cpu())
    print(f"Relative L2 error: {rel_l2:.6e}")
    print(f"Max absolute error: {max_abs:.6e}")

    output_dir = Path(__file__).resolve().parent / "outputs"
    save_results_artifact(dataset, u_pred, output_dir / "fractional_ade_1d.pt")
    print(f"Adam steps: {len(history['adam'])}, LBFGS evaluations: {len(history['lbfgs'])}")
