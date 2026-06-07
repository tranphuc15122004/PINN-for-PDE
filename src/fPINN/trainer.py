import torch


class GenericFPINNTrainer:
    """Train an fPINN from a model, dataset, and PDE residual builder."""

    def __init__(self, model, dataset, problem, lr=1e-3, lbfgs_max_iter=200):
        self.model = model
        self.dataset = dataset
        self.problem = problem
        self.lr = lr
        self.lbfgs_max_iter = lbfgs_max_iter
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def residual(self):
        return self.problem.residual(self.model, self.dataset)

    def loss_fn(self):
        residual, _details = self.residual()
        return torch.mean(residual**2)

    def train_adam(self, epochs, log_every=100):
        history = []
        for epoch in range(1, epochs + 1):
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss_fn()
            loss.backward()
            self.optimizer.step()

            loss_value = float(loss.detach().cpu())
            history.append(loss_value)
            if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
                print(f"[Adam] epoch {epoch:05d} | loss = {loss_value:.6e}")
        return history

    def train_lbfgs(self):
        if self.lbfgs_max_iter <= 0:
            return []

        history = []
        optimizer = torch.optim.LBFGS(
            self.model.parameters(),
            lr=1.0,
            max_iter=self.lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = self.loss_fn()
            loss.backward()
            history.append(float(loss.detach().cpu()))
            return loss

        self.model.train()
        optimizer.step(closure)
        print(
            f"[LBFGS] final loss = {history[-1]:.6e}" if history else "[LBFGS] skipped"
        )
        return history

    def fit(self, adam_epochs=2000, log_every=200):
        adam_history = self.train_adam(adam_epochs, log_every=log_every)
        lbfgs_history = self.train_lbfgs()
        return {"adam": adam_history, "lbfgs": lbfgs_history}

    @torch.no_grad()
    def predict(self, x):
        self.model.eval()
        return self.model(x)

    @torch.no_grad()
    def relative_l2_error(self, x_test, u_true):
        u_pred = self.predict(x_test)
        numerator = torch.linalg.norm(u_pred - u_true)
        denominator = torch.linalg.norm(u_true)
        return float((numerator / denominator).cpu())


class FractionalPoissonTrainer(GenericFPINNTrainer):
    """Train a static-grid 1D fractional Poisson fPINN."""

    def __init__(self, model, dataset, lr=1e-3, lbfgs_max_iter=200):
        try:
            from .problem import StaticFractionalPoisson1DProblem
        except ImportError:  # pragma: no cover - supports direct script execution.
            from problem import StaticFractionalPoisson1DProblem

        super().__init__(
            model,
            dataset,
            problem=StaticFractionalPoisson1DProblem(),
            lr=lr,
            lbfgs_max_iter=lbfgs_max_iter,
        )


fPINNTrainer = FractionalPoissonTrainer
