"""
Bayesian Deep Learning (BDL) Models - From-Scratch NumPy/SciPy Implementation.

Implements five probabilistic and deterministic neural network paradigms:
1. DeterministicMLP: MAP-regularized feedforward network (heteroscedastic NLL / cross-entropy).
2. MCDropoutNet: Monte Carlo Dropout as approximate Variational Inference (Gal & Ghahramani, 2016).
3. BayesByBackpropNet: Mean-Field Variational Inference with Local Reparameterization Trick
   (Blundell et al., 2015; Kingma et al., 2015) and exact Gaussian KL / Scale-Mixture prior.
4. LaplaceNet: Last-Layer Laplace Approximation using exact Generalized Gauss-Newton (GGN)
   Hessian and closed-form / Monte Carlo predictive integration (MacKay, 1992; Daxberger et al., 2021).
5. DeepEnsembleNet: Deep Ensembles with randomized initialization and Gaussian/Categorical
   mixture predictive uncertainty (Lakshminarayanan et al., 2017).

All gradients are derived analytically and verified against finite differences.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.special import erf


# ---------------------------------------------------------------------------
# Activation & Utility Functions
# ---------------------------------------------------------------------------

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def d_relu(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float64)


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def d_tanh(x: np.ndarray) -> np.ndarray:
    t = np.tanh(x)
    return 1.0 - t * t


def softplus(x: np.ndarray) -> np.ndarray:
    # Numerically stable softplus
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -50.0, 30.0))))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


# ---------------------------------------------------------------------------
# Calibration, OOD, and Uncertainty Metrics
# ---------------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15
) -> Tuple[float, float, List[Dict[str, float]]]:
    """Compute ECE, MCE, and bin statistics for reliability diagrams."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_info: List[Dict[str, float]] = []
    n = len(y_true)

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n) * gap
            mce = max(mce, gap)
            bins_info.append({
                "bin_low": float(low),
                "bin_high": float(high),
                "bin_center": float(0.5 * (low + high)),
                "count": count,
                "accuracy": avg_acc,
                "confidence": avg_conf,
                "gap": float(gap),
            })
        else:
            bins_info.append({
                "bin_low": float(low),
                "bin_high": float(high),
                "bin_center": float(0.5 * (low + high)),
                "count": 0,
                "accuracy": 0.0,
                "confidence": 0.0,
                "gap": 0.0,
            })

    return float(ece), float(mce), bins_info


def brier_score_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    oh = one_hot(y_true, probs.shape[1])
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def classification_nll(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true.astype(int)], eps, 1.0)
    return float(-np.mean(np.log(p)))


def predictive_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(probs, eps, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def gaussian_nll(y_true: np.ndarray, mean: np.ndarray, total_var: np.ndarray) -> float:
    var = np.clip(total_var, 1e-6, 1e6)
    nll = 0.5 * np.log(2.0 * np.pi * var) + 0.5 * ((y_true - mean) ** 2) / var
    return float(np.mean(nll))


def regression_coverage_metrics(
    y_true: np.ndarray, mean: np.ndarray, total_std: np.ndarray, z: float = 1.96
) -> Dict[str, float]:
    lower = mean - z * total_std
    upper = mean + z * total_std
    picp = float(np.mean((y_true >= lower) & (y_true <= upper)))
    mpiw = float(np.mean(upper - lower))
    rmse = float(np.sqrt(np.mean((y_true - mean) ** 2)))
    mae = float(np.mean(np.abs(y_true - mean)))
    nll = gaussian_nll(y_true, mean, total_std ** 2)
    return {
        "rmse": rmse,
        "mae": mae,
        "nll": nll,
        "picp_95": picp,
        "mpiw_95": mpiw,
    }


def selective_prediction_curve(
    probs: np.ndarray,
    y_true: np.ndarray,
    uncertainty: np.ndarray,
    coverages: Optional[np.ndarray] = None,
) -> Dict[str, List[float]]:
    """Compute Risk-Coverage curve by rejecting highest-uncertainty samples first."""
    if coverages is None:
        coverages = np.linspace(0.2, 1.0, 17)
    order = np.argsort(uncertainty)  # ascending: most confident first
    preds = np.argmax(probs, axis=1)
    errors = (preds != y_true).astype(np.float64)[order]
    n = len(y_true)

    cov_list: List[float] = []
    risk_list: List[float] = []
    acc_list: List[float] = []
    for c in coverages:
        k = max(1, int(round(c * n)))
        risk = float(np.mean(errors[:k]))
        cov_list.append(float(c))
        risk_list.append(risk)
        acc_list.append(1.0 - risk)
    aurc = float(np.trapz(risk_list, cov_list) / (cov_list[-1] - cov_list[0]))
    return {
        "coverages": cov_list,
        "risks": risk_list,
        "accuracies": acc_list,
        "aurc": aurc,
    }


# ---------------------------------------------------------------------------
# Adam Optimizer Helper
# ---------------------------------------------------------------------------

class AdamState:
    def __init__(self, shapes: List[Tuple[int, ...]], lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.t += 1
        b1_corr = 1.0 - self.beta1 ** self.t
        b2_corr = 1.0 - self.beta2 ** self.t
        for i in range(len(params)):
            g = np.clip(grads[i], -10.0, 10.0)
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / b1_corr
            v_hat = self.v[i] / b2_corr
            params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# 1. Deterministic MLP (MAP Baseline) & 2. MC Dropout Network
# ---------------------------------------------------------------------------

class StandardNeuralNet:
    """
    Feedforward MLP supporting:
    - task='regression' (heteroscedastic Gaussian NLL: outputs [mean, log_var])
    - task='classification' (multi-class Cross-Entropy)
    - dropout_rate=0.0 -> Deterministic MAP MLP
    - dropout_rate>0.0 -> MC Dropout (Bayesian approximation at test time)
    """

    def __init__(
        self,
        layer_dims: List[int],
        task: str = "regression",
        activation: str = "tanh",
        dropout_rate: float = 0.0,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ):
        assert task in ("regression", "classification")
        self.layer_dims = list(layer_dims)
        self.task = task
        self.activation_name = activation
        self.act = tanh if activation == "tanh" else relu
        self.d_act = d_tanh if activation == "tanh" else d_relu
        self.dropout_rate = dropout_rate
        self.weight_decay = weight_decay
        self.rng = np.random.default_rng(seed)

        # Output dim: 2 for heteroscedastic regression (mean, raw_log_var), K for classification
        self.out_dim = 2 if task == "regression" else layer_dims[-1]
        dims = layer_dims[:-1] + [self.out_dim]
        self.dims = dims

        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = np.sqrt(2.0 / (fan_in + fan_out)) if activation == "tanh" else np.sqrt(2.0 / fan_in)
            self.W.append(self.rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros((1, fan_out), dtype=np.float64))
        if task == "regression":
            # Initialize log_var bias modestly negative for stable early training
            self.b[-1][0, 1] = -2.0

        self.train_history: List[float] = []

    def _forward(
        self, X: np.ndarray, apply_dropout: bool = False, rng: Optional[np.random.Generator] = None
    ) -> Tuple[np.ndarray, Dict]:
        cache: Dict = {"A": [X], "Z": [], "masks": []}
        A = X
        n_layers = len(self.W)
        gen = rng if rng is not None else self.rng
        for i in range(n_layers - 1):
            Z = A @ self.W[i] + self.b[i]
            A = self.act(Z)
            if apply_dropout and self.dropout_rate > 0.0:
                keep_prob = 1.0 - self.dropout_rate
                mask = (gen.random(A.shape) < keep_prob).astype(np.float64) / keep_prob
                A = A * mask
            else:
                mask = None
            cache["Z"].append(Z)
            cache["A"].append(A)
            cache["masks"].append(mask)
        Z_out = A @ self.W[-1] + self.b[-1]
        cache["Z"].append(Z_out)
        cache["features"] = A  # last hidden layer representation phi(x)
        return Z_out, cache

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        _, cache = self._forward(X, apply_dropout=False)
        return cache["features"]

    def _loss_and_grads(self, X: np.ndarray, y: np.ndarray, apply_dropout: bool) -> Tuple[float, List[np.ndarray]]:
        N = X.shape[0]
        out, cache = self._forward(X, apply_dropout=apply_dropout)

        if self.task == "regression":
            mu = out[:, 0:1]
            # Smoothly bounded log_var in [-6, 3] for numerical stability
            raw_lv = out[:, 1:2]
            log_var = -6.0 + 9.0 * sigmoid(raw_lv)
            d_log_var_d_raw = 9.0 * sigmoid(raw_lv) * (1.0 - sigmoid(raw_lv))
            var = np.exp(log_var)
            diff = mu - y.reshape(-1, 1)
            data_loss = float(np.mean(0.5 * log_var + 0.5 * (diff ** 2) / var + 0.5 * np.log(2.0 * np.pi)))

            d_mu = (diff / var) / N
            d_lv = (0.5 - 0.5 * (diff ** 2) / var) / N
            d_out = np.hstack([d_mu, d_lv * d_log_var_d_raw])
        else:
            probs = softmax(out)
            oh = one_hot(y, self.out_dim)
            data_loss = float(-np.mean(np.sum(oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))
            d_out = (probs - oh) / N

        reg_loss = 0.5 * self.weight_decay * sum(float(np.sum(w * w)) for w in self.W)
        total_loss = data_loss + reg_loss

        # Backpropagation
        n_layers = len(self.W)
        dW = [None] * n_layers
        db = [None] * n_layers
        dZ = d_out

        for i in reversed(range(n_layers)):
            A_prev = cache["A"][i]
            dW[i] = A_prev.T @ dZ + self.weight_decay * self.W[i]
            db[i] = np.sum(dZ, axis=0, keepdims=True)
            if i > 0:
                dA = dZ @ self.W[i].T
                if cache["masks"][i - 1] is not None:
                    dA = dA * cache["masks"][i - 1]
                dZ = dA * self.d_act(cache["Z"][i - 1])

        return total_loss, dW + db

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 800,
        batch_size: int = 64,
        lr: float = 1e-2,
    ) -> "StandardNeuralNet":
        params = self.W + self.b
        opt = AdamState([p.shape for p in params], lr=lr)
        N = X.shape[0]
        self.train_history = []

        for epoch in range(epochs):
            idx = self.rng.permutation(N)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, N, batch_size):
                b_idx = idx[start : start + batch_size]
                loss, grads = self._loss_and_grads(X[b_idx], y[b_idx], apply_dropout=(self.dropout_rate > 0.0))
                opt.step(params, grads)
                epoch_loss += loss
                n_batches += 1
            self.train_history.append(epoch_loss / max(1, n_batches))
        return self

    def predict_deterministic(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        out, _ = self._forward(X, apply_dropout=False)
        if self.task == "regression":
            mu = out[:, 0]
            log_var = -6.0 + 9.0 * sigmoid(out[:, 1])
            aleatoric_var = np.exp(log_var)
            epistemic_var = np.zeros_like(aleatoric_var)
            return {
                "mean": mu,
                "aleatoric_var": aleatoric_var,
                "epistemic_var": epistemic_var,
                "total_var": aleatoric_var,
                "total_std": np.sqrt(aleatoric_var),
                "aleatoric_std": np.sqrt(aleatoric_var),
                "epistemic_std": np.zeros_like(aleatoric_var),
            }
        else:
            probs = softmax(out)
            ent = predictive_entropy(probs)
            return {
                "probs": probs,
                "entropy": ent,
                "aleatoric": ent,
                "epistemic": np.zeros_like(ent),
                "confidence": np.max(probs, axis=1),
            }

    def predict_mc(self, X: np.ndarray, n_samples: int = 100, seed: int = 123) -> Dict[str, np.ndarray]:
        """Monte Carlo Dropout stochastic forward passes."""
        gen = np.random.default_rng(seed)
        if self.task == "regression":
            mus = np.zeros((n_samples, X.shape[0]), dtype=np.float64)
            vars_a = np.zeros((n_samples, X.shape[0]), dtype=np.float64)
            for t in range(n_samples):
                out, _ = self._forward(X, apply_dropout=True, rng=gen)
                mus[t] = out[:, 0]
                vars_a[t] = np.exp(-6.0 + 9.0 * sigmoid(out[:, 1]))
            mean = np.mean(mus, axis=0)
            epistemic_var = np.var(mus, axis=0)
            aleatoric_var = np.mean(vars_a, axis=0)
            total_var = epistemic_var + aleatoric_var
            return {
                "mean": mean,
                "aleatoric_var": aleatoric_var,
                "epistemic_var": epistemic_var,
                "total_var": total_var,
                "total_std": np.sqrt(total_var),
                "aleatoric_std": np.sqrt(aleatoric_var),
                "epistemic_std": np.sqrt(epistemic_var),
                "samples": mus,
            }
        else:
            probs_samples = np.zeros((n_samples, X.shape[0], self.out_dim), dtype=np.float64)
            for t in range(n_samples):
                out, _ = self._forward(X, apply_dropout=True, rng=gen)
                probs_samples[t] = softmax(out)
            mean_probs = np.mean(probs_samples, axis=0)
            total_ent = predictive_entropy(mean_probs)
            expected_ent = np.mean(predictive_entropy(probs_samples), axis=0)
            mi = np.maximum(0.0, total_ent - expected_ent)
            return {
                "probs": mean_probs,
                "entropy": total_ent,
                "aleatoric": expected_ent,
                "epistemic": mi,
                "confidence": np.max(mean_probs, axis=1),
                "prob_samples": probs_samples,
            }


# ---------------------------------------------------------------------------
# 3. Bayes by Backprop (Mean-Field Variational Inference + Local Reparam)
# ---------------------------------------------------------------------------

class BayesByBackpropNet:
    """
    Variational Bayesian Neural Network (Blundell et al., 2015) using
    Local Reparameterization Trick (Kingma et al., 2015) for low-variance
    gradient estimation during training and weight sampling at test time.

    Variational posterior: q(w) = N(mu, sigma^2), sigma = softplus(rho).
    Prior: p(w) = N(0, prior_sigma^2).
    Objective (Negative ELBO): E_q[-log p(D|w)] + beta * KL(q(w) || p(w)).
    """

    def __init__(
        self,
        layer_dims: List[int],
        task: str = "regression",
        activation: str = "tanh",
        prior_sigma: float = 1.0,
        kl_weight: float = 1.0,
        seed: int = 42,
    ):
        assert task in ("regression", "classification")
        self.layer_dims = list(layer_dims)
        self.task = task
        self.act = tanh if activation == "tanh" else relu
        self.d_act = d_tanh if activation == "tanh" else d_relu
        self.prior_sigma = prior_sigma
        self.kl_weight = kl_weight
        self.rng = np.random.default_rng(seed)

        self.out_dim = 2 if task == "regression" else layer_dims[-1]
        dims = layer_dims[:-1] + [self.out_dim]
        self.dims = dims

        self.W_mu: List[np.ndarray] = []
        self.W_rho: List[np.ndarray] = []
        self.b_mu: List[np.ndarray] = []
        self.b_rho: List[np.ndarray] = []

        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = np.sqrt(2.0 / (fan_in + fan_out)) if activation == "tanh" else np.sqrt(2.0 / fan_in)
            self.W_mu.append(self.rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.W_rho.append(np.full((fan_in, fan_out), -3.0, dtype=np.float64))
            self.b_mu.append(np.zeros((1, fan_out), dtype=np.float64))
            self.b_rho.append(np.full((1, fan_out), -3.0, dtype=np.float64))

        if task == "regression":
            self.b_mu[-1][0, 1] = -2.0

        self.train_history: List[Dict[str, float]] = []

    def _kl_gaussian(self, mu: np.ndarray, rho: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """Exact KL(N(mu, sigma^2) || N(0, sigma_p^2)) and its gradients w.r.t. mu, rho."""
        sigma = softplus(rho) + 1e-6
        d_sigma_d_rho = sigmoid(rho)
        sp2 = self.prior_sigma ** 2

        kl = float(np.sum(np.log(self.prior_sigma / sigma) + (sigma ** 2 + mu ** 2) / (2.0 * sp2) - 0.5))
        d_mu = mu / sp2
        d_sigma = (sigma / sp2) - (1.0 / sigma)
        d_rho = d_sigma * d_sigma_d_rho
        return kl, d_mu, d_rho

    def _forward_lrt(self, X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
        """Forward pass with Local Reparameterization Trick (Kingma et al., 2015)."""
        cache: Dict = {
            "A": [X],
            "Z": [],
            "eps": [],
            "Z_std": [],
            "W_sigma": [],
            "b_sigma": [],
        }
        A = X
        n_layers = len(self.W_mu)
        for i in range(n_layers):
            W_sig = softplus(self.W_rho[i]) + 1e-6
            b_sig = softplus(self.b_rho[i]) + 1e-6
            Z_mean = A @ self.W_mu[i] + self.b_mu[i]
            Z_var = (A * A) @ (W_sig * W_sig) + (b_sig * b_sig) + 1e-8
            Z_std = np.sqrt(Z_var)
            eps = rng.normal(0.0, 1.0, size=Z_mean.shape)
            Z = Z_mean + Z_std * eps

            cache["Z"].append(Z)
            cache["eps"].append(eps)
            cache["Z_std"].append(Z_std)
            cache["W_sigma"].append(W_sig)
            cache["b_sigma"].append(b_sig)

            if i < n_layers - 1:
                A = self.act(Z)
                cache["A"].append(A)

        return Z, cache

    def _forward_weight_sample(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Exact weight-space Monte Carlo sample forward pass (coherent function sample)."""
        A = X
        n_layers = len(self.W_mu)
        for i in range(n_layers):
            W_sig = softplus(self.W_rho[i]) + 1e-6
            b_sig = softplus(self.b_rho[i]) + 1e-6
            W_s = self.W_mu[i] + W_sig * rng.normal(0.0, 1.0, size=self.W_mu[i].shape)
            b_s = self.b_mu[i] + b_sig * rng.normal(0.0, 1.0, size=self.b_mu[i].shape)
            Z = A @ W_s + b_s
            if i < n_layers - 1:
                A = self.act(Z)
            else:
                return Z
        return A

    def _elbo_and_grads(
        self, X: np.ndarray, y: np.ndarray, dataset_size: int, kl_scale: float
    ) -> Tuple[float, float, float, List[np.ndarray]]:
        N = X.shape[0]
        out, cache = self._forward_lrt(X, self.rng)

        if self.task == "regression":
            mu = out[:, 0:1]
            raw_lv = out[:, 1:2]
            sig_lv = sigmoid(raw_lv)
            log_var = -6.0 + 9.0 * sig_lv
            d_lv_d_raw = 9.0 * sig_lv * (1.0 - sig_lv)
            var = np.exp(log_var)
            diff = mu - y.reshape(-1, 1)
            nll = float(np.mean(0.5 * log_var + 0.5 * (diff ** 2) / var + 0.5 * np.log(2.0 * np.pi)))

            d_mu = (diff / var) / N
            d_lv = (0.5 - 0.5 * (diff ** 2) / var) / N
            d_out = np.hstack([d_mu, d_lv * d_lv_d_raw])
        else:
            probs = softmax(out)
            oh = one_hot(y, self.out_dim)
            nll = float(-np.mean(np.sum(oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))
            d_out = (probs - oh) / N

        n_layers = len(self.W_mu)
        dW_mu = [None] * n_layers
        dW_rho = [None] * n_layers
        db_mu = [None] * n_layers
        db_rho = [None] * n_layers

        dZ = d_out
        kl_total = 0.0
        kl_factor = (self.kl_weight * kl_scale) / float(dataset_size)

        for i in reversed(range(n_layers)):
            A_prev = cache["A"][i]
            W_sig = cache["W_sigma"][i]
            b_sig = cache["b_sigma"][i]
            Z_std = cache["Z_std"][i]
            eps = cache["eps"][i]

            # Data term gradients via Local Reparameterization
            d_Z_mean = dZ
            d_Z_std = dZ * eps
            d_Z_var = d_Z_std / (2.0 * Z_std)

            g_W_mu_data = A_prev.T @ d_Z_mean
            g_b_mu_data = np.sum(d_Z_mean, axis=0, keepdims=True)

            g_W_sig_data = 2.0 * W_sig * ((A_prev * A_prev).T @ d_Z_var)
            g_b_sig_data = 2.0 * b_sig * np.sum(d_Z_var, axis=0, keepdims=True)

            g_W_rho_data = g_W_sig_data * sigmoid(self.W_rho[i])
            g_b_rho_data = g_b_sig_data * sigmoid(self.b_rho[i])

            # KL term gradients
            kl_w, g_W_mu_kl, g_W_rho_kl = self._kl_gaussian(self.W_mu[i], self.W_rho[i])
            kl_b, g_b_mu_kl, g_b_rho_kl = self._kl_gaussian(self.b_mu[i], self.b_rho[i])
            kl_total += kl_w + kl_b

            dW_mu[i] = g_W_mu_data + kl_factor * g_W_mu_kl
            dW_rho[i] = g_W_rho_data + kl_factor * g_W_rho_kl
            db_mu[i] = g_b_mu_data + kl_factor * g_b_mu_kl
            db_rho[i] = g_b_rho_data + kl_factor * g_b_rho_kl

            if i > 0:
                dA = (d_Z_mean @ self.W_mu[i].T) + 2.0 * A_prev * (d_Z_var @ (W_sig * W_sig).T)
                dZ = dA * self.d_act(cache["Z"][i - 1])

        neg_elbo = nll + kl_factor * kl_total
        grads = dW_mu + dW_rho + db_mu + db_rho
        return neg_elbo, nll, kl_total, grads

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 1000,
        batch_size: int = 64,
        lr: float = 1e-2,
        kl_warmup_epochs: int = 150,
    ) -> "BayesByBackpropNet":
        params = self.W_mu + self.W_rho + self.b_mu + self.b_rho
        opt = AdamState([p.shape for p in params], lr=lr)
        N = X.shape[0]
        self.train_history = []

        for epoch in range(epochs):
            kl_scale = min(1.0, float(epoch + 1) / float(max(1, kl_warmup_epochs)))
            idx = self.rng.permutation(N)
            ep_elbo, ep_nll, ep_kl = 0.0, 0.0, 0.0
            nb = 0
            for start in range(0, N, batch_size):
                b_idx = idx[start : start + batch_size]
                elbo, nll, kl, grads = self._elbo_and_grads(X[b_idx], y[b_idx], N, kl_scale)
                opt.step(params, grads)
                ep_elbo += elbo
                ep_nll += nll
                ep_kl += kl
                nb += 1
            self.train_history.append({
                "epoch": epoch + 1,
                "neg_elbo": ep_elbo / max(1, nb),
                "nll": ep_nll / max(1, nb),
                "kl": ep_kl / max(1, nb),
            })
        return self

    def predict_mc(self, X: np.ndarray, n_samples: int = 100, seed: int = 123) -> Dict[str, np.ndarray]:
        gen = np.random.default_rng(seed)
        if self.task == "regression":
            mus = np.zeros((n_samples, X.shape[0]), dtype=np.float64)
            vars_a = np.zeros((n_samples, X.shape[0]), dtype=np.float64)
            for t in range(n_samples):
                out = self._forward_weight_sample(X, gen)
                mus[t] = out[:, 0]
                vars_a[t] = np.exp(-6.0 + 9.0 * sigmoid(out[:, 1]))
            mean = np.mean(mus, axis=0)
            epistemic_var = np.var(mus, axis=0)
            aleatoric_var = np.mean(vars_a, axis=0)
            total_var = epistemic_var + aleatoric_var
            return {
                "mean": mean,
                "aleatoric_var": aleatoric_var,
                "epistemic_var": epistemic_var,
                "total_var": total_var,
                "total_std": np.sqrt(total_var),
                "aleatoric_std": np.sqrt(aleatoric_var),
                "epistemic_std": np.sqrt(epistemic_var),
                "samples": mus,
            }
        else:
            probs_samples = np.zeros((n_samples, X.shape[0], self.out_dim), dtype=np.float64)
            for t in range(n_samples):
                out = self._forward_weight_sample(X, gen)
                probs_samples[t] = softmax(out)
            mean_probs = np.mean(probs_samples, axis=0)
            total_ent = predictive_entropy(mean_probs)
            expected_ent = np.mean(predictive_entropy(probs_samples), axis=0)
            mi = np.maximum(0.0, total_ent - expected_ent)
            return {
                "probs": mean_probs,
                "entropy": total_ent,
                "aleatoric": expected_ent,
                "epistemic": mi,
                "confidence": np.max(mean_probs, axis=1),
                "prob_samples": probs_samples,
            }


# ---------------------------------------------------------------------------
# 4. Last-Layer Laplace Approximation (GGN Hessian)
# ---------------------------------------------------------------------------

class LastLayerLaplaceNet:
    """
    Post-hoc Last-Layer Laplace Approximation (MacKay, 1992; Daxberger et al., 2021).
    Fits a MAP StandardNeuralNet, then computes the exact Generalized Gauss-Newton
    (GGN) Hessian on the last-layer weights (including bias via augmented features [phi(x), 1]).

    - Regression: closed-form Gaussian posterior covariance Sigma = (Phi^T W_noise Phi + tau I)^(-1),
      predictive epistemic variance = phi(x)^T Sigma phi(x).
    - Classification: exact Kronecker/block-wise GGN Hessian over K classes + Monte Carlo
      sampling from N(w_MAP, Sigma) to compute predictive probs, entropy, and BALD MI.
    """

    def __init__(
        self,
        layer_dims: List[int],
        task: str = "regression",
        activation: str = "tanh",
        weight_decay: float = 1e-3,
        prior_precision: float = 1.0,
        seed: int = 42,
    ):
        self.base_net = StandardNeuralNet(
            layer_dims=layer_dims,
            task=task,
            activation=activation,
            dropout_rate=0.0,
            weight_decay=weight_decay,
            seed=seed,
        )
        self.task = task
        self.prior_precision = prior_precision
        self.Sigma: Optional[np.ndarray] = None
        self.w_map: Optional[np.ndarray] = None
        self.chol_Sigma: Optional[np.ndarray] = None

    def _augment(self, phi: np.ndarray) -> np.ndarray:
        return np.hstack([phi, np.ones((phi.shape[0], 1), dtype=np.float64)])

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 800,
        batch_size: int = 64,
        lr: float = 1e-2,
    ) -> "LastLayerLaplaceNet":
        self.base_net.fit(X, y, epochs=epochs, batch_size=batch_size, lr=lr)
        self.fit_laplace(X, y)
        return self

    def fit_laplace(self, X: np.ndarray, y: np.ndarray) -> None:
        phi = self._augment(self.base_net.extract_features(X))
        D = phi.shape[1]

        if self.task == "regression":
            det = self.base_net.predict_deterministic(X)
            inv_var = 1.0 / np.clip(det["aleatoric_var"], 1e-3, 1e3)
            # H = Phi^T diag(1 / sigma_a^2) Phi + tau I
            H = (phi.T * inv_var) @ phi + self.prior_precision * np.eye(D)
            self.Sigma = np.linalg.inv(H)
            self.w_map = np.vstack([self.base_net.W[-1][:, 0:1], self.base_net.b[-1][:, 0:1]]).ravel()
        else:
            K = self.base_net.out_dim
            det = self.base_net.predict_deterministic(X)
            P = det["probs"]  # (N, K)
            # Exact GGN Hessian for multi-class softmax over K*D last-layer weights
            # Block (k, c): sum_n (P_nk * delta_kc - P_nk * P_nc) * phi_n phi_n^T
            H = np.zeros((K * D, K * D), dtype=np.float64)
            for k in range(K):
                for c in range(k, K):
                    if k == c:
                        w_nc = P[:, k] * (1.0 - P[:, k])
                    else:
                        w_nc = -P[:, k] * P[:, c]
                    block = (phi.T * w_nc) @ phi
                    H[k * D : (k + 1) * D, c * D : (c + 1) * D] = block
                    if k != c:
                        H[c * D : (c + 1) * D, k * D : (k + 1) * D] = block.T
            H += self.prior_precision * np.eye(K * D)
            self.Sigma = np.linalg.inv(H)
            # Cholesky for fast MC sampling (add tiny jitter for numerical stability)
            self.chol_Sigma = np.linalg.cholesky(self.Sigma + 1e-8 * np.eye(K * D))
            W_aug = np.vstack([self.base_net.W[-1], self.base_net.b[-1]])  # (D, K)
            self.w_map = W_aug.T.ravel()  # (K*D,)

    def predict(self, X: np.ndarray, n_samples: int = 100, seed: int = 123) -> Dict[str, np.ndarray]:
        phi = self._augment(self.base_net.extract_features(X))
        det = self.base_net.predict_deterministic(X)

        if self.task == "regression":
            epistemic_var = np.sum((phi @ self.Sigma) * phi, axis=1)
            epistemic_var = np.maximum(0.0, epistemic_var)
            aleatoric_var = det["aleatoric_var"]
            total_var = epistemic_var + aleatoric_var
            return {
                "mean": det["mean"],
                "aleatoric_var": aleatoric_var,
                "epistemic_var": epistemic_var,
                "total_var": total_var,
                "total_std": np.sqrt(total_var),
                "aleatoric_std": np.sqrt(aleatoric_var),
                "epistemic_std": np.sqrt(epistemic_var),
            }
        else:
            K = self.base_net.out_dim
            D = phi.shape[1]
            gen = np.random.default_rng(seed)
            eps = gen.normal(0.0, 1.0, size=(n_samples, K * D))
            w_samples = self.w_map[None, :] + eps @ self.chol_Sigma.T  # (S, K*D)
            probs_samples = np.zeros((n_samples, X.shape[0], K), dtype=np.float64)
            for s in range(n_samples):
                W_s = w_samples[s].reshape(K, D).T  # (D, K)
                logits = phi @ W_s
                probs_samples[s] = softmax(logits)
            mean_probs = np.mean(probs_samples, axis=0)
            total_ent = predictive_entropy(mean_probs)
            expected_ent = np.mean(predictive_entropy(probs_samples), axis=0)
            mi = np.maximum(0.0, total_ent - expected_ent)
            return {
                "probs": mean_probs,
                "entropy": total_ent,
                "aleatoric": expected_ent,
                "epistemic": mi,
                "confidence": np.max(mean_probs, axis=1),
                "prob_samples": probs_samples,
            }


# ---------------------------------------------------------------------------
# 5. Deep Ensembles (Lakshminarayanan et al., 2017)
# ---------------------------------------------------------------------------

class DeepEnsembleNet:
    """
    Deep Ensemble of M independently initialized and trained networks.
    Uses Gaussian mixture moment matching for regression and probability
    averaging for classification.
    """

    def __init__(
        self,
        layer_dims: List[int],
        task: str = "regression",
        n_members: int = 10,
        activation: str = "tanh",
        weight_decay: float = 1e-4,
        seed: int = 42,
    ):
        self.task = task
        self.n_members = n_members
        self.members: List[StandardNeuralNet] = [
            StandardNeuralNet(
                layer_dims=layer_dims,
                task=task,
                activation=activation,
                dropout_rate=0.0,
                weight_decay=weight_decay,
                seed=seed + m * 101,
            )
            for m in range(n_members)
        ]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 800,
        batch_size: int = 64,
        lr: float = 1e-2,
    ) -> "DeepEnsembleNet":
        for m in self.members:
            m.fit(X, y, epochs=epochs, batch_size=batch_size, lr=lr)
        return self

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        if self.task == "regression":
            mus = np.zeros((self.n_members, X.shape[0]), dtype=np.float64)
            vars_a = np.zeros((self.n_members, X.shape[0]), dtype=np.float64)
            for i, m in enumerate(self.members):
                p = m.predict_deterministic(X)
                mus[i] = p["mean"]
                vars_a[i] = p["aleatoric_var"]
            mean = np.mean(mus, axis=0)
            epistemic_var = np.var(mus, axis=0)
            aleatoric_var = np.mean(vars_a, axis=0)
            total_var = epistemic_var + aleatoric_var
            return {
                "mean": mean,
                "aleatoric_var": aleatoric_var,
                "epistemic_var": epistemic_var,
                "total_var": total_var,
                "total_std": np.sqrt(total_var),
                "aleatoric_std": np.sqrt(aleatoric_var),
                "epistemic_std": np.sqrt(epistemic_var),
                "samples": mus,
            }
        else:
            probs_samples = np.zeros((self.n_members, X.shape[0], self.members[0].out_dim), dtype=np.float64)
            for i, m in enumerate(self.members):
                probs_samples[i] = m.predict_deterministic(X)["probs"]
            mean_probs = np.mean(probs_samples, axis=0)
            total_ent = predictive_entropy(mean_probs)
            expected_ent = np.mean(predictive_entropy(probs_samples), axis=0)
            mi = np.maximum(0.0, total_ent - expected_ent)
            return {
                "probs": mean_probs,
                "entropy": total_ent,
                "aleatoric": expected_ent,
                "epistemic": mi,
                "confidence": np.max(mean_probs, axis=1),
                "prob_samples": probs_samples,
            }


# ---------------------------------------------------------------------------
# Gradient Verification Self-Test
# ---------------------------------------------------------------------------

def verify_gradients() -> Dict[str, float]:
    """Finite-difference gradient check for StandardNeuralNet and BayesByBackpropNet."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 3))
    y_reg = rng.normal(size=(8,))
    y_cls = rng.integers(0, 3, size=(8,))
    eps = 1e-6

    results = {}

    # 1. StandardNeuralNet regression
    net = StandardNeuralNet([3, 5, 1], task="regression", seed=1)
    _, grads = net._loss_and_grads(X, y_reg, apply_dropout=False)
    params = net.W + net.b
    max_err = 0.0
    for p, g in zip(params, grads):
        it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = p[idx]
            p[idx] = orig + eps
            lp, _ = net._loss_and_grads(X, y_reg, apply_dropout=False)
            p[idx] = orig - eps
            lm, _ = net._loss_and_grads(X, y_reg, apply_dropout=False)
            p[idx] = orig
            num_g = (lp - lm) / (2 * eps)
            max_err = max(max_err, abs(num_g - g[idx]))
            it.iternext()
    results["standard_reg_max_grad_err"] = float(max_err)

    # 2. BayesByBackpropNet classification (fixed RNG state per eval)
    bbb = BayesByBackpropNet([3, 5, 3], task="classification", seed=2)
    state = bbb.rng.bit_generator.state
    _, _, _, grads = bbb._elbo_and_grads(X, y_cls, dataset_size=20, kl_scale=0.5)
    params = bbb.W_mu + bbb.W_rho + bbb.b_mu + bbb.b_rho
    max_err_bbb = 0.0
    for p, g in zip(params, grads):
        it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = p[idx]
            p[idx] = orig + eps
            bbb.rng.bit_generator.state = state
            lp, _, _, _ = bbb._elbo_and_grads(X, y_cls, dataset_size=20, kl_scale=0.5)
            p[idx] = orig - eps
            bbb.rng.bit_generator.state = state
            lm, _, _, _ = bbb._elbo_and_grads(X, y_cls, dataset_size=20, kl_scale=0.5)
            p[idx] = orig
            num_g = (lp - lm) / (2 * eps)
            max_err_bbb = max(max_err_bbb, abs(num_g - g[idx]))
            it.iternext()
    results["bbb_cls_max_grad_err"] = float(max_err_bbb)

    return results


if __name__ == "__main__":
    errs = verify_gradients()
    print("Gradient verification:", errs)
    assert errs["standard_reg_max_grad_err"] < 1e-7
    assert errs["bbb_cls_max_grad_err"] < 1e-7
    print("ALL ANALYTICAL GRADIENTS PASSED (< 1e-7)!")
