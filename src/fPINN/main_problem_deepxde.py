import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch


os.environ.setdefault("DDE_BACKEND", "pytorch")


def _install_matplotlib_stub():
    """Avoid importing binary matplotlib wheels incompatible with NumPy 2."""

    if "matplotlib" in sys.modules:
        return
    matplotlib = types.ModuleType("matplotlib")
    pyplot = types.ModuleType("matplotlib.pyplot")
    animation = types.ModuleType("matplotlib.animation")
    animation.FuncAnimation = object
    pyplot.plot = lambda *args, **kwargs: None
    pyplot.figure = lambda *args, **kwargs: None
    pyplot.show = lambda *args, **kwargs: None
    pyplot.savefig = lambda *args, **kwargs: None
    pyplot.close = lambda *args, **kwargs: None
    pyplot.semilogy = lambda *args, **kwargs: None
    pyplot.legend = lambda *args, **kwargs: None
    pyplot.xlabel = lambda *args, **kwargs: None
    pyplot.ylabel = lambda *args, **kwargs: None
    pyplot.title = lambda *args, **kwargs: None
    sys.modules["matplotlib"] = matplotlib
    sys.modules["matplotlib.pyplot"] = pyplot
    sys.modules["matplotlib.animation"] = animation
    mpl_toolkits = types.ModuleType("mpl_toolkits")
    mplot3d = types.ModuleType("mpl_toolkits.mplot3d")
    mplot3d.Axes3D = object
    sys.modules["mpl_toolkits"] = mpl_toolkits
    sys.modules["mpl_toolkits.mplot3d"] = mplot3d


_install_matplotlib_stub()

import deepxde.deepxde as dde  # noqa: E402

try:
    from .main_problem import REFERENCE_PROBLEMS, REFERENCE_X, selected_problems
    from .operators import riemann_liouville_left_matrix_1d
except ImportError:  # pragma: no cover - supports `python main_problem_deepxde.py`.
    from main_problem import REFERENCE_PROBLEMS, REFERENCE_X, selected_problems
    from operators import riemann_liouville_left_matrix_1d


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run problem.md benchmarks using DeepXDE's PyTorch training stack."
    )
    parser.add_argument("--num-points", type=int, default=240)
    parser.add_argument("--adam-epochs", type=int, default=1500)
    parser.add_argument("--lbfgs-max-iter", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cases", nargs="*", default=None)
    return parser.parse_args()


def make_training_data(problem, num_points):
    x = np.linspace(0.0, 1.0, num_points).reshape(-1, 1)
    h = 1.0 / (num_points - 1)
    operator = riemann_liouville_left_matrix_1d(
        num_points,
        problem.alpha,
        h,
        dtype=torch.float64,
    )
    x_torch = torch.tensor(x, dtype=torch.float64)
    forcing = problem.forcing(x_torch).detach().cpu().numpy()
    return x.astype(np.float64), forcing.astype(np.float64), operator


def make_net(problem):
    net = dde.nn.FNN(
        [1, problem.hidden_width, 1],
        "tanh",
        "Glorot normal",
    )

    def output_transform(x, y):
        return x[:, 0:1] * y

    net.apply_output_transform(output_transform)
    return net


def run_problem(args, problem, output_dir, index):
    dde.config.set_random_seed(args.seed + index)
    dde.config.set_default_float("float64")
    torch.manual_seed(args.seed + index)

    x_train, forcing, operator = make_training_data(problem, args.num_points)
    residual_idx = torch.arange(1, args.num_points, dtype=torch.long)
    forcing_torch = torch.tensor(forcing, dtype=torch.float64)

    def residual(_, y):
        rl_derivative = operator.to(y.device) @ y
        f = forcing_torch.to(y.device)
        return (
            rl_derivative[residual_idx.to(y.device)]
            - problem.reaction_coefficient * y[residual_idx.to(y.device)]
            - f[residual_idx.to(y.device)]
        )

    data = dde.data.PDE(
        dde.geometry.Interval(0.0, 1.0),
        residual,
        [],
        num_domain=0,
        num_boundary=0,
        anchors=x_train,
        train_distribution="uniform",
    )
    model = dde.Model(data, make_net(problem))

    print("")
    print(f"=== DeepXDE benchmark: {problem.name} ===")
    model.compile("adam", lr=args.lr)
    losshistory, train_state = model.train(
        iterations=args.adam_epochs,
        display_every=max(1, args.adam_epochs // 5),
    )
    if args.lbfgs_max_iter > 0:
        dde.optimizers.config.set_LBFGS_options(maxiter=args.lbfgs_max_iter)
        model.compile("L-BFGS")
        losshistory, train_state = model.train(display_every=1)

    x_test = np.array(REFERENCE_X, dtype=np.float64).reshape(-1, 1)
    y_pred_np = model.predict(x_test)
    x_test_torch = torch.tensor(x_test, dtype=torch.float64)
    y_true = problem.exact_solution(x_test_torch).detach().cpu().numpy()
    y_ref = np.array(problem.reference_ann, dtype=np.float64).reshape(-1, 1)

    deepxde_abs = np.abs(y_pred_np - y_true)
    ref_abs = np.abs(y_ref - y_true)
    deepxde_mae = float(np.mean(deepxde_abs))
    ref_mae = float(np.mean(ref_abs))
    deepxde_max = float(np.max(deepxde_abs))
    ref_max = float(np.max(ref_abs))
    rel_l2 = float(np.linalg.norm(y_pred_np - y_true) / np.linalg.norm(y_true))

    rows = []
    for i, x_value in enumerate(REFERENCE_X):
        rows.append(
            {
                "x": float(x_value),
                "analytical": float(y_true[i, 0]),
                "deepxde": float(y_pred_np[i, 0]),
                "reference_ann": float(y_ref[i, 0]),
                "deepxde_abs_error": float(deepxde_abs[i, 0]),
                "reference_abs_error": float(ref_abs[i, 0]),
            }
        )

    save_case_csv(rows, output_dir / f"{problem.name}.csv")
    print_case_table(rows)
    print(
        "Metrics: "
        f"DeepXDE MAE={deepxde_mae:.6e}, ref ANN MAE={ref_mae:.6e}, "
        f"DeepXDE max={deepxde_max:.6e}, ref ANN max={ref_max:.6e}, "
        f"rel_l2={rel_l2:.6e}"
    )
    return {
        "case": problem.name,
        "alpha": problem.alpha,
        "hidden_width": problem.hidden_width,
        "deepxde_mae": deepxde_mae,
        "reference_mae": ref_mae,
        "deepxde_max_abs": deepxde_max,
        "reference_max_abs": ref_max,
        "relative_l2_error": rel_l2,
    }


def print_case_table(rows):
    print(
        f"{'x':>5} {'analytic':>12} {'DeepXDE':>12} "
        f"{'ref_ANN':>12} {'err_DDE':>12} {'err_ref':>12}"
    )
    for row in rows:
        print(
            f"{row['x']:>5.1f} "
            f"{row['analytical']:>12.6f} "
            f"{row['deepxde']:>12.6f} "
            f"{row['reference_ann']:>12.6f} "
            f"{row['deepxde_abs_error']:>12.6e} "
            f"{row['reference_abs_error']:>12.6e}"
        )


def save_case_csv(rows, save_path):
    with save_path.open("w", encoding="utf-8") as file:
        file.write(
            "x,analytical,deepxde,reference_ann,deepxde_abs_error,reference_abs_error\n"
        )
        for row in rows:
            file.write(
                f"{row['x']:.10f},"
                f"{row['analytical']:.12e},"
                f"{row['deepxde']:.12e},"
                f"{row['reference_ann']:.12e},"
                f"{row['deepxde_abs_error']:.12e},"
                f"{row['reference_abs_error']:.12e}\n"
            )


def save_summary_csv(results, save_path):
    with save_path.open("w", encoding="utf-8") as file:
        file.write(
            "case,alpha,hidden_width,deepxde_mae,reference_mae,"
            "deepxde_max_abs,reference_max_abs,relative_l2_error\n"
        )
        for result in results:
            file.write(
                f"{result['case']},"
                f"{result['alpha']:.6f},"
                f"{result['hidden_width']},"
                f"{result['deepxde_mae']:.12e},"
                f"{result['reference_mae']:.12e},"
                f"{result['deepxde_max_abs']:.12e},"
                f"{result['reference_max_abs']:.12e},"
                f"{result['relative_l2_error']:.12e}\n"
            )


def print_summary(results):
    print("")
    print("=== DeepXDE comparison summary ===")
    print(
        f"{'case':<24} {'width':>5} {'DDE_MAE':>12} "
        f"{'ref_MAE':>12} {'DDE_max':>12} {'ref_max':>12}"
    )
    print("-" * 81)
    for result in results:
        print(
            f"{result['case']:<24} "
            f"{result['hidden_width']:>5} "
            f"{result['deepxde_mae']:>12.4e} "
            f"{result['reference_mae']:>12.4e} "
            f"{result['deepxde_max_abs']:>12.4e} "
            f"{result['reference_max_abs']:>12.4e}"
        )


if __name__ == "__main__":
    args = parse_args()
    if args.quick:
        args.num_points = min(args.num_points, 40)
        args.adam_epochs = 300
        args.lbfgs_max_iter = 40

    print("Using DeepXDE backend: pytorch")
    print(
        "Config: "
        f"num_points={args.num_points}, adam_epochs={args.adam_epochs}, "
        f"lbfgs_max_iter={args.lbfgs_max_iter}, lr={args.lr}"
    )

    run_name = "problem_md_deepxde_lbfgs" if args.lbfgs_max_iter > 0 else "problem_md_deepxde_adam"
    output_dir = Path(__file__).resolve().parent / "outputs" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    results = [
        run_problem(args, problem, output_dir, index)
        for index, problem in enumerate(selected_problems(args.cases))
    ]
    torch.save(results, output_dir / "summary.pt")
    save_summary_csv(results, output_dir / "summary.csv")
    print_summary(results)
    print("Saved DeepXDE comparison: summary.pt, summary.csv")
