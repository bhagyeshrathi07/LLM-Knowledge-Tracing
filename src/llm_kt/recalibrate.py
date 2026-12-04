"""Per-model recalibration of item difficulty from a model's own checkpoint history.

Fluid Benchmarking's item parameters were fitted on 102 final models from the Open LLM
Leaderboard. Mid-training checkpoints of a single model are a different population, and
empirically a per-item running mean beats any predictor that holds those parameters fixed
(see scripts/run_models.py results, 2026-10-06). This module learns a per-item difficulty
offset for one model from history only:

    P(correct_{i,t}) = sigmoid(a_i * (theta_{s(i),t} - (b_i + delta_i)))

with theta_{s,t} one ability per (skill, checkpoint) and delta_i ~ N(0, tau^2) shrunk toward
Fluid's difficulty. Optionally (tau_a set) discrimination is recalibrated too:
a_i' = a_i * exp(gamma_i), gamma_i ~ N(0, tau_a^2) restricted to [-GAMMA_BOUND, GAMMA_BOUND],
shrunk toward Fluid's a. The bound is part of the fitted model, not a numerical device.
Everything uses history up to the origin, never the target checkpoint.

The fit maximises the penalised log-likelihood over (theta, delta, gamma) jointly by a
damped Newton method. Each step solves the full system of second derivatives (including
the terms between an ability and its items' offsets) exactly, with Levenberg-Marquardt
damping that is raised until the step increases the objective and lowered again as steps
succeed, so that near the solution the steps are plain Newton steps. With discrimination
fixed the problem is strictly concave and the optimum is unique. With gamma learned it is
not concave: the Newton matrix is used where it is positive definite and the expected
information otherwise, and the result is an approximate constrained stationary point
reached from the start used, not a global optimum; a different start can reach a
different one. A learned-discrimination fit therefore always starts from zero, which makes
it a deterministic function of the inputs.

A fit is returned only if two checks pass at the final point (see `fit_item_offsets`);
otherwise it raises.

(Until 2026-12-02 the fit alternated three rounds of eight undamped Newton steps per block
with no convergence check. Offsets of saturated items could overshoot by orders of
magnitude, and results depended on where the iteration stopped. Intermediate versions
of 2026-12-02 and 2026-12-03 used L-BFGS-B, which needed thousands of iterations along
directions where abilities and offsets move together, and undamped scoring steps, which
ran out of steps on saturated items.)

The offsets are then handed to any predictor that consumes (a, b) item parameters.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit

GAMMA_BOUND = 2.0
ACTIVE_TOL = 1e-9  # a gamma within this of +-GAMMA_BOUND is treated as on the bound
STEP_TOL = 1e-4    # tolerance for both acceptance checks, in parameter units
MAX_STEPS = 500    # accepted steps allowed; reaching the limit without passing the checks is a failure
FIRST_DAMPING = 1.0   # Levenberg-Marquardt damping at the start; x10 after a rejected step, /10 after an accepted one
MAX_DAMPING = 1e12
CG_MAX_ITER = 5000
CACHE_MAX = 700    # recalibration fits kept in memory, so settings that share a fit reuse it
_CACHE: OrderedDict[bytes, tuple] = OrderedDict()


class RecalibrationProblem:
    """Penalised log-likelihood of (theta, delta, gamma) for one model's history, and its gradient.

    Y: items x T matrix of 0/1 with NaN for unobserved cells. `learn_gamma` False keeps
    gamma at zero. Parameters are packed as [theta (n_skills * T), delta (items), gamma (items)].
    """

    def __init__(self, Y, a, b, skill_idx, n_skills, tau, theta_prior_var, tau_a):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim != 2:
            raise ValueError(f"Y must be a 2-d items x checkpoints array, got shape {Y.shape}")
        self.M = ~np.isnan(Y)
        if not np.isin(Y[self.M], (0.0, 1.0)).all():
            raise ValueError("Y must contain only 0, 1 and NaN")
        self.Y = np.where(self.M, Y, 0.0)
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.skill_idx = np.asarray(skill_idx)
        self.n_items, self.T = self.Y.shape
        self.n_skills = int(n_skills)
        shape = (self.n_items,)
        if not (self.a.shape == self.b.shape == self.skill_idx.shape == shape):
            raise ValueError(f"a, b and skill_idx must have shape {shape}, got {self.a.shape}, {self.b.shape}, "
                             f"{self.skill_idx.shape}")
        if not (np.isfinite(self.a).all() and np.isfinite(self.b).all()):
            raise ValueError("a and b must be finite")
        if not np.issubdtype(self.skill_idx.dtype, np.integer) or (
                self.n_items and not (0 <= self.skill_idx.min() and self.skill_idx.max() < self.n_skills)):
            raise ValueError("skill_idx must hold integers in [0, n_skills)")
        for name, value in (("tau", tau), ("theta_prior_var", theta_prior_var), ("tau_a", tau_a)):
            if value is None and name == "tau_a":
                continue
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and > 0, got {value}")
        self.tau2 = tau * tau
        self.theta_var = theta_prior_var
        self.learn_gamma = tau_a is not None
        self.tau_a2 = tau_a * tau_a if self.learn_gamma else 1.0
        # skills x items indicator, so a per-item table sums to a per-skill table in one product
        self.S = sparse.csr_matrix((np.ones(self.n_items), (self.skill_idx, np.arange(self.n_items))),
                                   shape=(n_skills, self.n_items))
        self.n_theta = n_skills * self.T
        # items grouped by skill, for the per-skill systems in `joint_step`
        self._order = np.argsort(self.skill_idx, kind="stable")
        self._segments = np.searchsorted(self.skill_idx[self._order], np.arange(self.n_skills + 1))

    def unpack(self, x):
        theta = x[:self.n_theta].reshape(self.n_skills, self.T)
        delta = x[self.n_theta:self.n_theta + self.n_items]
        gamma = x[self.n_theta + self.n_items:] if self.learn_gamma else np.zeros(self.n_items)
        return theta, delta, gamma

    def size(self) -> int:
        return self.n_theta + self.n_items * (2 if self.learn_gamma else 1)

    def bounds(self):
        free = [(None, None)] * (self.n_theta + self.n_items)
        return free + ([(-GAMMA_BOUND, GAMMA_BOUND)] * self.n_items if self.learn_gamma else [])

    def _parts(self, x):
        theta, delta, gamma = self.unpack(x)
        a_cur = self.a * np.exp(gamma)
        z = a_cur[:, None] * (theta[self.skill_idx, :] - (self.b + delta)[:, None])
        return theta, delta, gamma, a_cur, z

    def value(self, x) -> float:
        """Penalised log-likelihood (to be maximised)."""
        theta, delta, gamma, _, z = self._parts(x)
        loglik = np.where(self.M, self.Y * z - np.logaddexp(0.0, z), 0.0).sum()
        penalty = (theta ** 2).sum() / (2 * self.theta_var) + (delta ** 2).sum() / (2 * self.tau2)
        if self.learn_gamma:
            penalty += (gamma ** 2).sum() / (2 * self.tau_a2)
        return float(loglik - penalty)

    def value_and_grad(self, x):
        theta, delta, gamma, a_cur, z = self._parts(x)
        loglik = np.where(self.M, self.Y * z - np.logaddexp(0.0, z), 0.0).sum()
        r = np.where(self.M, self.Y - expit(z), 0.0)
        g_theta = self.S @ (a_cur[:, None] * r) - theta / self.theta_var
        g_delta = -a_cur * r.sum(axis=1) - delta / self.tau2
        penalty = (theta ** 2).sum() / (2 * self.theta_var) + (delta ** 2).sum() / (2 * self.tau2)
        grads = [g_theta.ravel(), g_delta]
        if self.learn_gamma:
            grads.append((r * z).sum(axis=1) - gamma / self.tau_a2)
            penalty += (gamma ** 2).sum() / (2 * self.tau_a2)
        return float(loglik - penalty), np.concatenate(grads)

    def information(self, x) -> np.ndarray:
        """Diagonal of the expected information plus the prior precision at x (all > 0)."""
        _, _, _, a_cur, z = self._parts(x)
        p = expit(z)
        w = np.where(self.M, p * (1 - p), 0.0)
        infos = [(self.S @ (a_cur[:, None] ** 2 * w) + 1.0 / self.theta_var).ravel(),
                 a_cur ** 2 * w.sum(axis=1) + 1.0 / self.tau2]
        if self.learn_gamma:
            infos.append((w * z * z).sum(axis=1) + 1.0 / self.tau_a2)
        return np.concatenate(infos)

    def active(self, x, grad) -> np.ndarray:
        """Coordinates held at a bound: a gamma within ACTIVE_TOL of +-GAMMA_BOUND whose
        gradient points outside it. At those the constrained first-order condition holds
        whatever the size of the gradient; a gradient pointing inside does not count."""
        mask = np.zeros(self.size(), dtype=bool)
        if self.learn_gamma:
            k = self.n_theta + self.n_items
            gamma, g = x[k:], grad[k:]
            mask[k:] = ((gamma >= GAMMA_BOUND - ACTIVE_TOL) & (g > 0)) | ((gamma <= -GAMMA_BOUND + ACTIVE_TOL) & (g < 0))
        return mask

    def scaled_gradient(self, x) -> np.ndarray:
        """Diagonally scaled stationarity residual |g_j| / h_j, h_j from `information`, zero
        at active bounds. It ignores curvature between coordinates, so on its own it does
        not bound the distance to the solution: abilities and offsets can move together
        along a direction this misses. `joint_correction` covers that."""
        _, grad = self.value_and_grad(x)
        grad[self.active(x, grad)] = 0.0
        return np.abs(grad) / self.information(x)

    def joint_step(self, x, damping: float = 0.0, observed: bool = False) -> np.ndarray | None:
        """The joint correction d solving (F + P + damping * I) d = g, computed exactly.

        F is the expected information of all parameters, P the prior precision, g the
        gradient; coordinates held at a bound (`active`) are left out and get d = 0. Every
        item belongs to one skill, so the matrix is, per skill, a diagonal block for the
        abilities (one per checkpoint) bordered by one small block per item (its offset
        and, if learned and free, its gamma). Eliminating the item blocks leaves one dense
        checkpoints x checkpoints system per skill, solved by Cholesky.

        With discrimination fixed, F + P is minus the Hessian and (damping 0) d is the Newton
        step to the unique optimum; with gamma learned it is the Fisher-scoring step. F + P
        is positive definite, so d is an ascent direction. `joint_correction` solves the
        undamped system by conjugate gradients and is kept as an independent check.

        `damping` > 0 shortens the step and turns it towards the gradient (Levenberg-
        Marquardt); it is what keeps a saturated item with a weak prior from being thrown
        thousands of units. `observed` replaces F by minus the actual Hessian in the terms
        involving gamma, which makes d the true Newton step when gamma is learned; that
        matrix need not be positive definite, and None is returned when it is not.
        """
        _, _, _, a_cur, z = self._parts(x)
        _, grad = self.value_and_grad(x)
        k = self.n_theta + self.n_items
        p = expit(z)
        w = np.where(self.M, p * (1 - p), 0.0)
        g_theta = grad[:self.n_theta].reshape(self.n_skills, self.T)
        g_delta = grad[self.n_theta:k]
        a2w = a_cur[:, None] ** 2 * w
        diag_theta = self.S @ a2w + 1.0 / self.theta_var + damping   # skills x T
        e11 = a2w.sum(axis=1) + 1.0 / self.tau2 + damping            # item block, offset-offset
        u0 = -a2w                                                    # ability-offset terms, items x T
        if self.learn_gamma:
            free = ~self.active(x, grad)[k:]
            wz = w * z
            cross, e12, e22 = a_cur[:, None] * wz, -a_cur * wz.sum(axis=1), (wz * z).sum(axis=1)
            if observed:
                r = np.where(self.M, self.Y - p, 0.0)
                cross = cross - a_cur[:, None] * r
                e12 = e12 + a_cur * r.sum(axis=1)
                e22 = e22 - (r * z).sum(axis=1)
            e12 = np.where(free, e12, 0.0)
            e22 = np.where(free, e22 + 1.0 / self.tau_a2 + damping, 1.0)
            u1 = np.where(free[:, None], cross, 0.0)                 # ability-gamma terms
            g_gamma = np.where(free, grad[k:], 0.0)
            det = e11 * e22 - e12 * e12
            if observed and not ((e22 > 0).all() and (det > 0).all()):
                return None
            v0 = (e22[:, None] * u0 - e12[:, None] * u1) / det[:, None]   # (item block)^-1 times its border
            v1 = (e11[:, None] * u1 - e12[:, None] * u0) / det[:, None]
            h0 = (e22 * g_delta - e12 * g_gamma) / det                    # (item block)^-1 times its gradient
            h1 = (e11 * g_gamma - e12 * g_delta) / det
            rhs = g_theta - self.S @ (u0 * h0[:, None] + u1 * h1[:, None])
        else:
            v0 = u0 / e11[:, None]
            h0 = g_delta / e11
            rhs = g_theta - self.S @ (u0 * h0[:, None])
        d_theta = np.zeros((self.n_skills, self.T))
        for skill in range(self.n_skills):
            idx = self._order[self._segments[skill]:self._segments[skill + 1]]
            schur = np.diag(diag_theta[skill]) - u0[idx].T @ v0[idx]
            if self.learn_gamma:
                schur -= u1[idx].T @ v1[idx]
            try:
                d_theta[skill] = cho_solve(cho_factor(schur, check_finite=False), rhs[skill], check_finite=False)
            except np.linalg.LinAlgError:
                if observed:
                    return None
                raise
        d_items = d_theta[self.skill_idx, :]
        parts = [d_theta.ravel(), h0 - (v0 * d_items).sum(axis=1)]
        if self.learn_gamma:
            parts.append(h1 - (v1 * d_items).sum(axis=1))
        return np.concatenate(parts)

    def joint_correction(self, x, rtol: float = 1e-10) -> np.ndarray | None:
        """The same system as `joint_step`, solved matrix-free by conjugate gradients to
        relative residual `rtol`: an independent implementation used to check `joint_step`.
        Returns None if the linear solve does not converge."""
        _, _, _, a_cur, z = self._parts(x)
        _, grad = self.value_and_grad(x)
        free = ~self.active(x, grad)
        p = expit(z)
        w = np.where(self.M, p * (1 - p), 0.0)

        def matvec(v):
            v = np.asarray(v, dtype=float).ravel()
            vf = np.where(free, v, 0.0)
            v_theta, v_delta, v_gamma = self.unpack(vf)
            dz = a_cur[:, None] * (v_theta[self.skill_idx, :] - v_delta[:, None])
            if self.learn_gamma:
                dz = dz + z * v_gamma[:, None]
            u = w * dz
            parts = [(self.S @ (a_cur[:, None] * u) + v_theta / self.theta_var).ravel(),
                     -a_cur * u.sum(axis=1) + v_delta / self.tau2]
            if self.learn_gamma:
                parts.append((z * u).sum(axis=1) + v_gamma / self.tau_a2)
            return np.where(free, np.concatenate(parts), v)  # identity on the held coordinates

        n = self.size()
        inv_diag = np.where(free, 1.0 / self.information(x), 1.0)
        d, flag = cg(LinearOperator((n, n), matvec=matvec), np.where(free, grad, 0.0),
                     M=LinearOperator((n, n), matvec=lambda v: inv_diag * np.asarray(v).ravel()),
                     rtol=rtol, atol=0.0, maxiter=CG_MAX_ITER)
        return d if flag == 0 else None


def fit_item_offsets(
    Y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    skill_idx: np.ndarray,
    n_skills: int,
    tau: float = 1.0,
    theta_prior_var: float = 1.0,
    tau_a: float | None = None,
    step_tol: float | None = None,
    x0: np.ndarray | None = None,
    return_info: bool = False,
):
    """Return (delta[items], gamma[items], theta[skills, T]) for a model's history.

    Y: items x T matrix of 0/1 with NaN for unobserved cells. tau_a=None keeps discrimination
    fixed (gamma all zeros); otherwise gamma ~ N(0, tau_a^2) within +-GAMMA_BOUND is learned,
    a' = a * exp(gamma). `x0` (packed parameters) replaces the zero start.

    Method: repeat { solve the damped system for a step (`joint_step`, with the actual
    Hessian in the gamma terms where that is positive definite); take it if the objective
    rises, lowering the damping, and otherwise raise the damping and solve again }. A gamma
    that would leave its bound is put on it.

    The fit is returned only if, at a point reached within MAX_STEPS accepted steps, both
    of these hold; otherwise RuntimeError is raised (the limit being reached, or no damping
    giving a step that raises the objective, are failures and never return a value):
      1. the diagonally scaled stationarity residual is at most `step_tol` everywhere
         (`RecalibrationProblem.scaled_gradient`);
      2. the joint correction is at most `step_tol` everywhere (`joint_step` with no
         damping and the expected information; this is the check that sees abilities and
         offsets moving together).
    The objective never decreases along the way. `step_tol` defaults to STEP_TOL. With
    `return_info` a dict of diagnostics is returned as a fourth value.
    """
    step_tol = STEP_TOL if step_tol is None else step_tol
    if not (np.isfinite(step_tol) and step_tol > 0):
        raise ValueError(f"step_tol must be finite and > 0, got {step_tol}")
    prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, tau, theta_prior_var, tau_a)
    n_free = prob.n_theta + prob.n_items
    x = np.zeros(prob.size()) if x0 is None else np.asarray(x0, dtype=float).copy()
    if x.shape != (prob.size(),):
        raise ValueError(f"x0 has shape {x.shape}, expected {(prob.size(),)}")
    if not np.isfinite(x).all():
        raise ValueError("x0 must be finite")
    if prob.learn_gamma and np.abs(x[n_free:]).max(initial=0.0) > GAMMA_BOUND:
        raise ValueError(f"x0 has a gamma outside +-{GAMMA_BOUND}")

    start = value = prob.value(x)
    steps = rejections = newton_steps = 0
    damping = FIRST_DAMPING
    diag = joint = np.inf
    converged, reason = False, "step limit reached"
    while True:
        check = prob.joint_step(x)                    # undamped, expected information: the acceptance check
        diag, joint = float(prob.scaled_gradient(x).max()), float(np.abs(check).max())
        if not (np.isfinite(diag) and np.isfinite(joint)):
            reason = "non-finite step"
            break
        if diag <= step_tol and joint <= step_tol:
            converged, reason = True, "both checks passed"
            break
        if steps >= MAX_STEPS:
            break
        moved = False
        while damping <= MAX_DAMPING:
            d, newton = None, False
            if prob.learn_gamma:
                d = prob.joint_step(x, damping=damping, observed=True)
                newton = d is not None
            if d is None:
                d = check if damping == 0.0 else prob.joint_step(x, damping=damping)
            candidate = x + d
            if prob.learn_gamma:
                np.clip(candidate[n_free:], -GAMMA_BOUND, GAMMA_BOUND, out=candidate[n_free:])
            cand_value = prob.value(candidate)
            if np.isfinite(cand_value) and cand_value > value:
                x, value, moved = candidate, cand_value, True
                newton_steps += int(newton or not prob.learn_gamma)
                damping = damping / 10.0 if damping > 1e-8 else 0.0
                break
            rejections += 1
            damping = max(damping * 10.0, 1e-8)
        if not moved:
            reason = "no damping gave a step that raised the objective"
            break
        steps += 1
    if not converged or not np.isfinite(value) or value < start:
        raise RuntimeError(
            f"recalibration did not converge ({reason}): diagonal residual {diag:.3g}, joint correction {joint:.3g} "
            f"(tolerance {step_tol:g}) after {steps} steps; objective {start:.6f} -> {value:.6f}")
    theta, delta, gamma = prob.unpack(x)
    out = (delta.copy(), gamma.copy(), theta.copy())
    if return_info:
        info = {"x": x, "objective": value, "objective_start": start, "converged": converged, "reason": reason,
                "steps": steps, "rejections": rejections, "newton_steps": newton_steps, "damping": damping,
                "residual_diag": diag, "residual_joint": joint,
                "n_at_bound": int((np.abs(gamma) >= GAMMA_BOUND - ACTIVE_TOL).sum()),
                "start": "zero" if x0 is None else "supplied"}
        return (*out, info)
    return out


def _digest(arr: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(arr).tobytes(), digest_size=20).digest()


def _warm_start(state: dict | None, Y, a, b, skill_idx, items, tau, tau_a) -> np.ndarray | None:
    """Packed start point from the previous origin's solution, or None for a zero start.

    Used only with discrimination fixed (tau_a None), where the optimum is unique, so the
    start changes the run time and not the result (beyond the convergence tolerance). It is
    reused only if nothing but one new checkpoint has changed: same tau, same items in the
    same order with the same a, b and skills, and the previous response matrix equal to
    all but the last column of this one (compared by digest).
    """
    if not state or "x" not in state or tau_a is not None or state.get("tau_a") is not None or state["tau"] != tau:
        return None
    n_prev = state["n_checkpoints"]
    same = (
        Y.shape[1] == n_prev + 1
        and state["items"].equals(items)
        and np.array_equal(state["a"], a) and np.array_equal(state["b"], b)
        and np.array_equal(state["skill_idx"], skill_idx)
        and state["Y_digest"] == _digest(Y[:, :-1])
    )
    if not same:
        return None
    n_skills, n_items = int(skill_idx.max()) + 1, len(a)
    theta = state["x"][:n_skills * n_prev].reshape(n_skills, n_prev)
    delta = state["x"][n_skills * n_prev:n_skills * n_prev + n_items]
    return np.concatenate([np.c_[theta, theta[:, -1]].ravel(), delta])


def _cache_key(Y, a, b, skill_idx, items, tau, tau_a) -> bytes:
    """Digest of everything the fit depends on (responses, items, parameters, skills, priors, tolerance)."""
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((float(tau), None if tau_a is None else float(tau_a), STEP_TOL, GAMMA_BOUND, Y.shape)).encode())
    for arr in (Y, a, b, np.asarray(skill_idx, dtype=np.int64)):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("\x00".join(map(str, items)).encode())
    return h.digest()


def recalibrated_params(
    history: pd.DataFrame, params: pd.DataFrame, tau: float = 1.0, tau_a: float | None = None,
    state: dict | None = None,
) -> pd.DataFrame:
    """Per-item (a * exp(gamma), b + delta, delta, gamma) learned from one model's history.

    `params` indexed by item_id with a, b. gamma is zero unless tau_a is given. `state` is a
    dict owned by the caller and updated in place; with discrimination fixed it lets the
    next origin start from this solution (see `_warm_start`), whether this call fitted it or
    found it in the cache. With tau_a set every fit
    starts from zero, because that problem can have more than one stationary point and the
    result must not depend on which origins were fitted before. `state["diagnostics"]`
    describes the fit that produced the returned table.

    The fit depends on the history and on (tau, tau_a) only, so predictors that differ in
    something else (T-SKIRT's nu) get the same table: finished fits are kept in a
    process-wide cache keyed by a digest of all inputs.
    """
    wide = history.pivot(index="item_id", columns="checkpoint_idx", values="correct").sort_index(axis=1)
    wide = wide[wide.index.isin(params.index)]
    skill_of = history.drop_duplicates("item_id").set_index("item_id")["skill"].loc[wide.index]
    skills, skill_idx = np.unique(skill_of.to_numpy(), return_inverse=True)
    p = params.loc[wide.index]
    Y, a, b = wide.to_numpy(dtype=float), p["a"].to_numpy(dtype=float), p["b"].to_numpy(dtype=float)
    key = _cache_key(Y, a, b, skill_idx, wide.index, tau, tau_a)
    warm = False
    if key in _CACHE:
        _CACHE.move_to_end(key)
        delta, gamma, x, diagnostics = _CACHE[key]
        diagnostics = {**diagnostics, "cache_hit": True}
    else:
        x0 = _warm_start(state, Y, a, b, skill_idx, wide.index, tau, tau_a)
        warm = x0 is not None
        delta, gamma, _, info = fit_item_offsets(Y, a, b, skill_idx, len(skills), tau=tau, tau_a=tau_a, x0=x0,
                                                 return_info=True)
        x = info["x"]
        diagnostics = {
            "fit_key": key.hex(),   # the same for every row that reuses this fit
            "tau": float(tau), "tau_a": None if tau_a is None else float(tau_a), "n_checkpoints": int(Y.shape[1]),
            "start": "previous origin" if warm else "zero", "cache_hit": False,
            "converged": bool(info["converged"]), "reason": info["reason"], "steps": int(info["steps"]),
            "rejections": int(info["rejections"]), "newton_steps": int(info["newton_steps"]),
            "residual_diag": float(info["residual_diag"]),
            "residual_joint": float(info["residual_joint"]), "objective_start": float(info["objective_start"]),
            "objective": float(info["objective"]), "n_at_bound": int(info["n_at_bound"]),
            "max_abs_delta": float(np.abs(delta).max(initial=0.0)),
        }
        _CACHE[key] = (delta, gamma, x, diagnostics)
        while len(_CACHE) > CACHE_MAX:
            _CACHE.popitem(last=False)
    if state is not None:
        state.clear()
        state.update({"tau": tau, "tau_a": tau_a, "items": wide.index, "a": a, "b": b, "skill_idx": skill_idx,
                      "n_checkpoints": int(Y.shape[1]), "Y_digest": _digest(Y), "x": x, "warm": warm,
                      "diagnostics": diagnostics})
    out = p[["a", "b"]].copy()
    out["a"] = out["a"] * np.exp(gamma)
    out["b"] = out["b"] + delta
    out["delta"] = delta
    out["gamma"] = gamma
    return out


def recal_suffix(tau: float, tau_a: float | None = None) -> str:
    """Predictor-name suffix, e.g. _recal_tau1 or _recal_tau1_taua0.5."""
    return f"_recal_tau{tau:g}" + (f"_taua{tau_a:g}" if tau_a is not None else "")
