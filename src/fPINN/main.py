import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

try:
    from .dataset import FractionalDataset
    from .model import fPINNModel
    from .trainer import fPINNTrainer
except ImportError:  # pragma: no cover - supports `python main.py`.
    from dataset import FractionalDataset
    from model import fPINNModel
    from trainer import fPINNTrainer


@dataclass(frozen=True)
class TestCase:
    name: str
    description: str
    exact_solution: Callable[[torch.Tensor], torch.Tensor]


def quartic_bump(x):
    return (x * (1.0 - x)) ** 2


def sine_mode(x):
    return torch.sin(torch.pi * x)


def mixed_modes(x):
    return x * (1.0 - x) * (
        torch.sin(2.0 * torch.pi * x) + 0.35 * torch.sin(5.0 * torch.pi * x)
    )


def asymmetric_layer(x):
    return x * (1.0 - x) * torch.exp(-6.0 * x)


def oscillatory_bump(x):
    return x * (1.0 - x) * torch.sin(8.0 * torch.pi * x)


TEST_CASES = [
    TestCase(
        name="quartic_bump",
        description="smooth positive polynomial",
        exact_solution=quartic_bump,
    ),
    TestCase(
        name="sine_mode",
        description="single global sine mode",
        exact_solution=sine_mode,
    ),
    TestCase(
        name="mixed_modes",
        description="mixed low/high frequency signed signal",
        exact_solution=mixed_modes,
    ),
    TestCase(
        name="asymmetric_layer",
        description="asymmetric exponentially decaying profile",
        exact_solution=asymmetric_layer,
    ),
    TestCase(
        name="oscillatory_bump",
        description="harder high-frequency profile",
        exact_solution=oscillatory_bump,
    ),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run several manufactured 1D fractional Poisson fPINN tests."
    )
    parser.add_argument("--alpha", type=float, default=1.6)
    parser.add_argument("--diffusion-coefficient", type=float, default=1.0)
    parser.add_argument("--num-points", type=int, default=128)
    parser.add_argument("--test-points", type=int, default=1000)
    parser.add_argument("--adam-epochs", type=int, default=1500)
    parser.add_argument("--lbfgs-max-iter", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional subset of case names to run.",
    )
    return parser.parse_args()


def selected_cases(case_names):
    if case_names is None:
        return TEST_CASES

    available = {case.name: case for case in TEST_CASES}
    missing = sorted(set(case_names) - set(available))
    if missing:
        raise ValueError(
            f"Unknown test case(s): {', '.join(missing)}. "
            f"Available: {', '.join(available)}"
        )
    return [available[name] for name in case_names]


def save_results_artifact(test_case, x_test, u_true, u_pred, metadata, save_path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "case": test_case.name,
            "description": test_case.description,
            "x_test": x_test.detach().cpu(),
            "u_true": u_true.detach().cpu(),
            "u_pred": u_pred.detach().cpu(),
            **metadata,
        },
        save_path,
    )
    print(f"Saved comparison artifact: {save_path.name}")


def build_dataset(args, test_case, device):
    return FractionalDataset(
        x_min=0.0,
        x_max=1.0,
        num_points=args.num_points,
        alpha=args.alpha,
        exact_solution=test_case.exact_solution,
        diffusion_coefficient=args.diffusion_coefficient,
        include_normalization=True,
        device=device,
        dtype=torch.float64,
    )


def build_model(device):
    return fPINNModel(
        [1, 64, 64, 64, 64, 1],
        x_min=0.0,
        x_max=1.0,
        activation=torch.nn.Tanh(),
    ).to(device)


def run_case(args, test_case, device, output_dir, case_index):
    torch.manual_seed(args.seed + case_index)

    dataset = build_dataset(args, test_case, device)
    model = build_model(device)
    trainer = fPINNTrainer(
        model,
        dataset,
        lr=args.lr,
        lbfgs_max_iter=args.lbfgs_max_iter,
    )

    print("")
    print(f"=== Case: {test_case.name} | {test_case.description} ===")
    history = trainer.fit(adam_epochs=args.adam_epochs, log_every=max(1, args.adam_epochs // 5))

    x_test, u_true = dataset.test_grid(num_points=args.test_points)
    with torch.no_grad():
        u_pred = trainer.predict(x_test)

    rel_l2 = trainer.relative_l2_error(x_test, u_true)
    max_abs = float(torch.max(torch.abs(u_pred - u_true)).cpu())
    final_loss = (
        history["lbfgs"][-1]
        if history["lbfgs"]
        else history["adam"][-1]
        if history["adam"]
        else float("nan")
    )

    metadata = {
        "alpha": args.alpha,
        "diffusion_coefficient": args.diffusion_coefficient,
        "include_normalization": dataset.include_normalization,
        "num_points": args.num_points,
        "history": history,
        "relative_l2_error": rel_l2,
        "max_abs_error": max_abs,
        "final_loss": final_loss,
    }

    save_results_artifact(
        test_case,
        x_test,
        u_true,
        u_pred,
        metadata,
        output_dir / f"{test_case.name}_comparison.pt",
    )
    torch.save(
        {
            "case": test_case.name,
            "model_state_dict": model.state_dict(),
            **metadata,
        },
        output_dir / f"{test_case.name}_checkpoint.pt",
    )

    print(f"Relative L2 error: {rel_l2:.6e}")
    print(f"Max absolute error: {max_abs:.6e}")
    print(f"Final residual loss: {final_loss:.6e}")

    return {
        "case": test_case.name,
        "description": test_case.description,
        "relative_l2_error": rel_l2,
        "max_abs_error": max_abs,
        "final_loss": final_loss,
    }


def print_summary(results):
    print("")
    print("=== Benchmark summary ===")
    print(f"{'case':<20} {'rel_l2':>12} {'max_abs':>12} {'final_loss':>12}")
    print("-" * 61)
    for result in results:
        print(
            f"{result['case']:<20} "
            f"{result['relative_l2_error']:>12.4e} "
            f"{result['max_abs_error']:>12.4e} "
            f"{result['final_loss']:>12.4e}"
        )


def save_summary_csv(results, save_path):
    with save_path.open("w", encoding="utf-8") as file:
        file.write("case,description,relative_l2_error,max_abs_error,final_loss\n")
        for result in results:
            file.write(
                f"{result['case']},"
                f"\"{result['description']}\","
                f"{result['relative_l2_error']:.12e},"
                f"{result['max_abs_error']:.12e},"
                f"{result['final_loss']:.12e}\n"
            )


if __name__ == "__main__":
    args = parse_args()
    if args.quick:
        args.adam_epochs = 200
        args.lbfgs_max_iter = 0
        args.num_points = min(args.num_points, 64)
        args.test_points = min(args.test_points, 300)

    torch.set_default_dtype(torch.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(
        "Config: "
        f"alpha={args.alpha}, c={args.diffusion_coefficient}, "
        f"num_points={args.num_points}, adam_epochs={args.adam_epochs}, "
        f"lbfgs_max_iter={args.lbfgs_max_iter}"
    )

    output_dir = Path(__file__).resolve().parent / "outputs" / "poisson_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = [
        run_case(args, test_case, device, output_dir, index)
        for index, test_case in enumerate(selected_cases(args.cases))
    ]
    torch.save(results, output_dir / "summary.pt")
    save_summary_csv(results, output_dir / "summary.csv")
    print_summary(results)
    print("Saved benchmark summary: summary.pt, summary.csv")
