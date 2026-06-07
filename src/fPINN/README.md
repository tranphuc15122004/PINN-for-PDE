# fPINN Demo Pipeline

This folder contains runnable fPINN demos and a small extensible residual
framework. It follows the core idea from Pang, Lu, and Karniadakis: use a neural
network surrogate for the solution, compute integer-order derivatives with
automatic differentiation, and discretize fractional operators numerically.

## What This Solves

The Poisson example solves a manufactured 1D fractional Poisson problem on
`[0, 1]` with zero Dirichlet boundaries:

```text
c (-Delta)^(alpha/2) u(x) = f(x).
```

The source term is generated from an exact solution, so the training script can
report relative error after fitting.

By default `operators.fractional_laplacian_matrix_1d` includes the normalization
factor `C_{alpha,1} = 1 / (2 cos(alpha pi / 2))` from Eq. (18) of the fPINN
paper. Set `include_normalization=False` only if you intentionally want the
unnormalized DeepXDE-style directional derivative sum.

The ADE example solves the 1D space-time residual

```text
D_t^gamma u + c (-Delta)^(alpha/2) u + v u_x = f
```

where `D_t^gamma` is approximated by the Caputo L1 scheme, the space-fractional
operator is the shifted-GL fractional Laplacian, and `u_x` is computed with
PyTorch autograd.

## Training Pipeline

```mermaid
flowchart TD
    A[Problem setup: alpha, c, domain, exact solution] --> B[Build static grid]
    B --> C[Precompute shifted-GL fractional Laplacian matrix A]
    A --> D[Build hard-constraint NN: u(x) = x(1-x)NN(x)]
    D --> E[Forward pass on all grid points]
    C --> F[Apply cA to network output]
    E --> F
    F --> G[Residual r = cA u_pred - f]
    G --> H[Loss = mean(r^2)]
    H --> I[Adam training]
    I --> J[Optional L-BFGS refinement]
    J --> K[Trained model]
    K --> L[Inference on dense test grid]
    L --> M[Relative L2 error + artifact]
```

## How To Run

From the repository root:

```bash
python -m src.fPINN.main
python -m src.fPINN.main_ade
python -m src.fPINN.main_problem
python -m src.fPINN.main_problem_deepxde
```

For a fast smoke test of the Poisson benchmark:

```bash
python -m src.fPINN.main --quick
python -m src.fPINN.main --quick --cases quartic_bump sine_mode
python -m src.fPINN.main_problem --quick
python -m src.fPINN.main_problem_deepxde --quick
```

Direct execution also works:

```bash
cd "c:\PHUC\thayHung\anh trai NGọc\src\fPINN"
python main.py
python main_ade.py
```

## Files

- `main.py`: end-to-end training and inference script.
- `main_ade.py`: manufactured 1D space-time fractional ADE example.
- `main_problem.py`: reproduces the Riemann-Liouville ODE benchmarks from
  `problem.md` and compares fPINN against the reference ANN tables.
- `main_problem_deepxde.py`: runs the same `problem.md` benchmarks through the
  DeepXDE PyTorch model/training stack with a custom Riemann-Liouville residual.
- `dataset.py`: Poisson and space-time grid datasets.
- `operators.py`: shifted GL weights, fractional Laplacian, and Caputo L1 helpers.
- `model.py`: hard-constraint Poisson and space-time neural networks.
- `problem.py`: reusable PDE residual builders.
- `trainer.py`: generic Adam plus optional L-BFGS training loop.
