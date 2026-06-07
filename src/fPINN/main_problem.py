import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

try:
    from .dataset import RiemannLiouvilleODE1DDataset
    from .model import RiemannLiouvilleODEModel
    from .problem import RiemannLiouvilleODE1DProblem
    from .trainer import GenericFPINNTrainer
except ImportError:  # pragma: no cover - supports `python main_problem.py`.
    from dataset import RiemannLiouvilleODE1DDataset
    from model import RiemannLiouvilleODEModel
    from problem import RiemannLiouvilleODE1DProblem
    from trainer import GenericFPINNTrainer


REFERENCE_X = [0.1 * i for i in range(1, 11)]


@dataclass(frozen=True)
class ReferenceProblem:
    name: str
    alpha: float
    hidden_width: int
    exact_solution: Callable[[torch.Tensor], torch.Tensor]
    forcing: Callable[[torch.Tensor], torch.Tensor]
    reaction_coefficient: float
    reference_ann: list[float]


def y_linear(x):
    return x


def y_quadratic(x):
    return x**2


def forcing_example_41(x):
    alpha = 0.75
    coefficient = math.gamma(2.0) / math.gamma(2.0 - alpha)
    return coefficient * torch.clamp(x, min=0.0) ** (1.0 - alpha)


def forcing_example_42(x):
    coefficient = math.gamma(3.0) / math.gamma(2.25)
    return coefficient * torch.clamp(x, min=0.0) ** 1.25


REFERENCE_PROBLEMS = [
    ReferenceProblem(
        name="example_4_1_alpha_0_75",
        alpha=0.75,
        hidden_width=6,
        exact_solution=y_linear,
        forcing=forcing_example_41,
        reaction_coefficient=0.0,
        reference_ann=[
            0.098366,
            0.199878,
            0.299794,
            0.398923,
            0.498303,
            0.598746,
            0.699843,
            0.798521,
            0.898314,
            0.999891,
        ],
    ),
    ReferenceProblem(
        name="example_4_2_width_6",
        alpha=0.75,
        hidden_width=6,
        exact_solution=y_quadratic,
        forcing=forcing_example_42,
        reaction_coefficient=0.0,
        reference_ann=[
            0.007909,
            0.038518,
            0.088754,
            0.158841,
            0.248075,
            0.357482,
            0.488902,
            0.637378,
            0.807240,
            0.998708,
        ],
    ),
    ReferenceProblem(
        name="example_4_2_width_10",
        alpha=0.75,
        hidden_width=10,
        exact_solution=y_quadratic,
        forcing=forcing_example_42,
        reaction_coefficient=0.0,
        reference_ann=[
            0.006169,
            0.040343,
            0.089418,
            0.156785,
            0.245666,
            0.357688,
            0.490350,
            0.635568,
            0.806306,
            0.999117,
        ],
    ),
    ReferenceProblem(
        name="example_4_2_width_20",
        alpha=0.75,
        hidden_width=20,
        exact_solution=y_quadratic,
        forcing=forcing_example_42,
        reaction_coefficient=0.0,
        reference_ann=[
            0.001865,
            0.032515,
            0.082107,
            0.151414,
            0.240878,
            0.349838,
            0.479006,
            0.627930,
            0.796375,
            0.987286,
        ],
    ),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run problem.md Riemann-Liouville ODE benchmarks."
    )
    parser.add_argument("--num-points", type=int, default=80)
    parser.add_argument("--adam-epochs", type=int, default=1500)
    parser.add_argument("--lbfgs-max-iter", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cases", nargs="*", default=None)
    return parser.parse_args()


def selected_problems(case_names):
    if case_names is None:
        return REFERENCE_PROBLEMS
    available = {problem.name: problem for problem in REFERENCE_PROBLEMS}
    missing = sorted(set(case_names) - set(available))
    if missing:
        raise ValueError(
            f"Unknown case(s): {', '.join(missing)}. "
            f"Available: {', '.join(available)}"
        )
    return [available[name] for name in case_names]


def build_model(problem, device):
    return RiemannLiouvilleODEModel(
        [1, problem.hidden_width, 1],
        x_min=0.0,
        x_max=1.0,
        activation=torch.nn.Tanh(),
    ).to(device)


def run_problem(args, problem, device, output_dir, index):
    torch.manual_seed(args.seed + index)
    dataset = RiemannLiouvilleODE1DDataset(
        x_min=0.0,
        x_max=1.0,
        num_points=args.num_points,
        alpha=problem.alpha,
        exact_solution=problem.exact_solution,
        forcing=problem.forcing,
        reaction_coefficient=problem.reaction_coefficient,
        device=device,
        dtype=torch.float64,
    )
    model = build_model(problem, device)
    trainer = GenericFPINNTrainer(
        model,
        dataset,
        RiemannLiouvilleODE1DProblem(),
        lr=args.lr,
        lbfgs_max_iter=args.lbfgs_max_iter,
    )

    print("")
    print(f"=== problem.md benchmark: {problem.name} ===")
    history = trainer.fit(
        adam_epochs=args.adam_epochs,
        log_every=max(1, args.adam_epochs // 5),
    )

    x_test, y_true = dataset.test_points(REFERENCE_X)
    with torch.no_grad():
        y_pred = trainer.predict(x_test)
    y_ref = torch.tensor(
        problem.reference_ann, device=device, dtype=torch.float64
    ).reshape(-1, 1)

    fpinn_abs = torch.abs(y_pred - y_true)
    ref_abs = torch.abs(y_ref - y_true)
    fpinn_mae = float(torch.mean(fpinn_abs).cpu())
    ref_mae = float(torch.mean(ref_abs).cpu())
    fpinn_max = float(torch.max(fpinn_abs).cpu())
    ref_max = float(torch.max(ref_abs).cpu())
    rel_l2 = trainer.relative_l2_error(x_test, y_true)
    final_loss = (
        history["lbfgs"][-1]
        if history["lbfgs"]
        else history["adam"][-1]
        if history["adam"]
        else float("nan")
    )

    rows = []
    for i in range(len(REFERENCE_X)):
        rows.append(
            {
                "x": float(x_test[i].cpu()),
                "analytical": float(y_true[i].cpu()),
                "fpinn": float(y_pred[i].cpu()),
                "reference_ann": float(y_ref[i].cpu()),
                "fpinn_abs_error": float(fpinn_abs[i].cpu()),
                "reference_abs_error": float(ref_abs[i].cpu()),
            }
        )

    save_case_csv(rows, output_dir / f"{problem.name}.csv")
    torch.save(
        {
            "problem": problem.name,
            "alpha": problem.alpha,
            "hidden_width": problem.hidden_width,
            "history": history,
            "rows": rows,
            "fpinn_mae": fpinn_mae,
            "reference_mae": ref_mae,
            "fpinn_max_abs": fpinn_max,
            "reference_max_abs": ref_max,
            "relative_l2_error": rel_l2,
            "final_loss": final_loss,
            "model_state_dict": model.state_dict(),
        },
        output_dir / f"{problem.name}.pt",
    )

    print_case_table(rows)
    print(
        "Metrics: "
        f"fPINN MAE={fpinn_mae:.6e}, ref ANN MAE={ref_mae:.6e}, "
        f"fPINN max={fpinn_max:.6e}, ref ANN max={ref_max:.6e}, "
        f"rel_l2={rel_l2:.6e}, final_loss={final_loss:.6e}"
    )

    return {
        "case": problem.name,
        "alpha": problem.alpha,
        "hidden_width": problem.hidden_width,
        "fpinn_mae": fpinn_mae,
        "reference_mae": ref_mae,
        "fpinn_max_abs": fpinn_max,
        "reference_max_abs": ref_max,
        "relative_l2_error": rel_l2,
        "final_loss": final_loss,
    }


def print_case_table(rows):
    print(f"{'x':>5} {'analytic':>12} {'fPINN':>12} {'ref_ANN':>12} {'err_fPINN':>12} {'err_ref':>12}")
    for row in rows:
        print(
            f"{row['x']:>5.1f} "
            f"{row['analytical']:>12.6f} "
            f"{row['fpinn']:>12.6f} "
            f"{row['reference_ann']:>12.6f} "
            f"{row['fpinn_abs_error']:>12.6e} "
            f"{row['reference_abs_error']:>12.6e}"
        )


def save_case_csv(rows, save_path):
    with save_path.open("w", encoding="utf-8") as file:
        file.write(
            "x,analytical,fpinn,reference_ann,fpinn_abs_error,reference_abs_error\n"
        )
        for row in rows:
            file.write(
                f"{row['x']:.10f},"
                f"{row['analytical']:.12e},"
                f"{row['fpinn']:.12e},"
                f"{row['reference_ann']:.12e},"
                f"{row['fpinn_abs_error']:.12e},"
                f"{row['reference_abs_error']:.12e}\n"
            )


def save_summary_csv(results, save_path):
    with save_path.open("w", encoding="utf-8") as file:
        file.write(
            "case,alpha,hidden_width,fpinn_mae,reference_mae,"
            "fpinn_max_abs,reference_max_abs,relative_l2_error,final_loss\n"
        )
        for result in results:
            file.write(
                f"{result['case']},"
                f"{result['alpha']:.6f},"
                f"{result['hidden_width']},"
                f"{result['fpinn_mae']:.12e},"
                f"{result['reference_mae']:.12e},"
                f"{result['fpinn_max_abs']:.12e},"
                f"{result['reference_max_abs']:.12e},"
                f"{result['relative_l2_error']:.12e},"
                f"{result['final_loss']:.12e}\n"
            )


def print_summary(results):
    print("")
    print("=== problem.md comparison summary ===")
    print(
        f"{'case':<24} {'width':>5} {'fPINN_MAE':>12} "
        f"{'ref_MAE':>12} {'fPINN_max':>12} {'ref_max':>12}"
    )
    print("-" * 81)
    for result in results:
        print(
            f"{result['case']:<24} "
            f"{result['hidden_width']:>5} "
            f"{result['fpinn_mae']:>12.4e} "
            f"{result['reference_mae']:>12.4e} "
            f"{result['fpinn_max_abs']:>12.4e} "
            f"{result['reference_max_abs']:>12.4e}"
        )


if __name__ == "__main__":
    args = parse_args()
    if args.quick:
        args.num_points = min(args.num_points, 40)
        args.adam_epochs = 300
        args.lbfgs_max_iter = 40

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(
        "Config: "
        f"num_points={args.num_points}, adam_epochs={args.adam_epochs}, "
        f"lbfgs_max_iter={args.lbfgs_max_iter}, lr={args.lr}"
    )

    output_dir = Path(__file__).resolve().parent / "outputs" / "problem_md"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = [
        run_problem(args, problem, device, output_dir, index)
        for index, problem in enumerate(selected_problems(args.cases))
    ]
    torch.save(results, output_dir / "summary.pt")
    save_summary_csv(results, output_dir / "summary.csv")
    print_summary(results)
    print("Saved problem.md comparison: summary.pt, summary.csv")
