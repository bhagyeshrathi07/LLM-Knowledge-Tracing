import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime, minimize
from scipy.special import expit

from llm_kt.recalibrate import (
    GAMMA_BOUND,
    RecalibrationProblem,
    fit_item_offsets,
    recalibrated_params,
)


@pytest.fixture(autouse=True)
def empty_cache():
    import llm_kt.recalibrate as mod

    mod._CACHE.clear()
    yield
    mod._CACHE.clear()


def simulate(n_items=600, T=30, n_skills=3, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.8, 2.0, n_items)
    b_fluid = rng.normal(0, 1, n_items)
    delta_true = rng.normal(0, 0.8, n_items)          # this model's items are easier/harder than Fluid says
    skill_idx = rng.integers(0, n_skills, n_items)
    theta_true = np.cumsum(rng.normal(0.08, 0.05, (n_skills, T)), axis=1) - 1.0  # rising abilities
    z = a[:, None] * (theta_true[skill_idx, :] - (b_fluid + delta_true)[:, None])
    Y = (rng.random((n_items, T)) < expit(z)).astype(float)
    return a, b_fluid, delta_true, skill_idx, theta_true, Y


class TestFitItemOffsets:
    def test_recovers_offsets_and_abilities(self):
        a, b, delta_true, skill_idx, theta_true, Y = simulate()
        delta, gamma, theta = fit_item_offsets(Y, a, b, skill_idx, n_skills=3, tau=1.0)
        assert np.allclose(gamma, 0.0)
        assert np.corrcoef(delta, delta_true)[0, 1] > 0.8
        assert np.corrcoef(theta.ravel(), theta_true.ravel())[0, 1] > 0.9

    def test_shrinks_to_zero_with_no_data(self):
        a = np.ones(5)
        b = np.zeros(5)
        Y = np.full((5, 4), np.nan)
        delta, gamma, theta = fit_item_offsets(Y, a, b, np.zeros(5, dtype=int), n_skills=1, tau_a=0.5)
        assert np.allclose(delta, 0.0)
        assert np.allclose(gamma, 0.0)
        assert np.allclose(theta, 0.0)

    def test_improves_held_out_log_loss(self):
        a, b, _delta_true, skill_idx, _theta_true, Y = simulate(T=31)
        hist, final = Y[:, :30], Y[:, 30]
        delta, _, theta = fit_item_offsets(hist, a, b, skill_idx, n_skills=3, tau=1.0)
        th = theta[skill_idx, -1]  # carry last ability forward
        p_recal = np.clip(expit(a * (th - (b + delta))), 1e-6, 1 - 1e-6)
        _, _, theta0 = fit_item_offsets(hist, a, b, skill_idx, n_skills=3, tau=1e-6)  # delta pinned ~0
        p_fixed = np.clip(expit(a * (theta0[skill_idx, -1] - b)), 1e-6, 1 - 1e-6)
        ll = lambda p: -np.mean(final * np.log(p) + (1 - final) * np.log(1 - p))
        assert ll(p_recal) < ll(p_fixed)


def small_problem(seed=3, n_items=12, T=5, n_skills=2, missing=True):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 2.5, n_items)
    b = rng.normal(0, 1, n_items)
    skill_idx = np.arange(n_items) % n_skills
    Y = (rng.random((n_items, T)) < 0.6).astype(float)
    Y[0, :] = 1.0   # one item always right and one always wrong: the saturated case
    Y[1, :] = 0.0
    if missing:
        Y[2, 1] = np.nan
    return Y, a, b, skill_idx, n_skills


def reference_objective(theta, delta, gamma, Y, a, b, skill_idx, tau, theta_var, tau_a):
    """Penalised log-likelihood written out cell by cell, independently of the module."""
    total = 0.0
    for i in range(Y.shape[0]):
        for t in range(Y.shape[1]):
            if np.isnan(Y[i, t]):
                continue
            z = a[i] * np.exp(gamma[i]) * (theta[skill_idx[i], t] - b[i] - delta[i])
            p = 1.0 / (1.0 + np.exp(-z))
            total += np.log(p) if Y[i, t] == 1.0 else np.log(1.0 - p)
    total -= (theta ** 2).sum() / (2 * theta_var) + (delta ** 2).sum() / (2 * tau * tau)
    if tau_a is not None:
        total -= (gamma ** 2).sum() / (2 * tau_a * tau_a)
    return total


class TestSolver:
    """The fit is checked against solutions and objectives computed without the module's code."""

    def test_gradient_matches_finite_differences_of_an_independent_objective(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, tau=1.5, theta_prior_var=1.0, tau_a=0.5)
        x = np.random.default_rng(0).normal(0, 0.5, prob.size())

        def ref(v):
            theta, delta, gamma = prob.unpack(v)
            return reference_objective(theta, delta, gamma, Y, a, b, skill_idx, 1.5, 1.0, 0.5)

        value, grad = prob.value_and_grad(x)
        assert value == pytest.approx(ref(x), abs=1e-9)
        assert prob.value(x) == pytest.approx(value, abs=1e-12)
        assert np.allclose(grad, approx_fprime(x, ref, 1e-6), atol=1e-4)

    def test_concave_case_matches_an_independent_optimiser(self):
        # discrimination fixed: strictly concave, so the optimum is unique and BFGS on the
        # independent objective (numerical gradient) must land on the same point
        Y, a, b, skill_idx, n_skills = small_problem()
        T, n = Y.shape[1], Y.shape[0]

        def neg(v):
            return -reference_objective(v[:n_skills * T].reshape(n_skills, T), v[n_skills * T:], np.zeros(n),
                                        Y, a, b, skill_idx, 2.0, 1.0, None)

        ref = minimize(neg, np.zeros(n_skills * T + n), method="BFGS", options={"gtol": 1e-7})
        delta, gamma, theta = fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=2.0, step_tol=1e-6)
        assert np.all(gamma == 0.0)
        assert np.allclose(theta.ravel(), ref.x[:n_skills * T], atol=1e-4)
        assert np.allclose(delta, ref.x[n_skills * T:], atol=1e-4)

    def test_start_point_does_not_matter_in_the_concave_case(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        cold = fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=2.0, step_tol=1e-6)
        x0 = np.random.default_rng(1).normal(0, 2.0, n_skills * Y.shape[1] + Y.shape[0])
        warm = fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=2.0, step_tol=1e-6, x0=x0)
        for c, w in zip(cold, warm):
            assert np.allclose(c, w, atol=1e-4)

    def test_with_gamma_the_result_is_a_stationary_point_that_improves_on_the_start(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        _, gamma, _, info = fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=2.0, tau_a=0.5,
                                             step_tol=1e-6, return_info=True)
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 2.0, 1.0, 0.5)

        def ref(v):
            th, de, ga = prob.unpack(v)
            return reference_objective(th, de, ga, Y, a, b, skill_idx, 2.0, 1.0, 0.5)

        assert ref(info["x"]) > ref(np.zeros(prob.size()))
        assert np.all(np.abs(gamma) <= GAMMA_BOUND)
        grad = approx_fprime(info["x"], ref, 1e-6)
        interior = np.r_[np.ones(prob.n_theta + prob.n_items, bool), np.abs(gamma) < GAMMA_BOUND - 1e-9]
        assert np.abs(grad[interior]).max() < 1e-3
        # at a bound the gradient may be non-zero only if it points outside the bound
        at_bound = ~interior
        assert np.all(grad[at_bound] * np.sign(info["x"][at_bound]) >= -1e-3)

    def test_saturated_items_keep_moderate_offsets_under_a_loose_prior(self):
        # an always-right item wants delta -> -infinity; the prior stops it. The earlier
        # undamped scheme returned offsets in the hundreds or thousands here.
        rng = np.random.default_rng(5)
        n, T = 60, 40
        a = rng.uniform(1.0, 4.0, n)
        b = rng.normal(0, 1, n)
        Y = (rng.random((n, T)) < 0.5).astype(float)
        Y[:10, :] = 1.0
        Y[10:20, :] = 0.0
        for tau_a in (None, 0.5):
            delta, _, theta = fit_item_offsets(Y, a, b, np.zeros(n, dtype=int), 1, tau=8.0, tau_a=tau_a)
            assert np.abs(delta).max() < 5 * 8.0
            assert np.all(delta[:10] < 0) and np.all(delta[10:20] > 0)
            assert np.abs(theta).max() < 10

    def test_the_capped_newton_counterexample_is_solved_from_its_bad_start(self):
        # one item answered wrong then right, discrimination 10. With abilities held at zero,
        # capped Newton steps on the offset alternate between 0.4 and -0.6 when started at 0.4.
        # The joint fit from that start must reach the same point as from zero, where
        # delta = 0 by symmetry.
        args = (np.array([[0.0, 1.0]]), np.array([10.0]), np.array([0.0]), np.array([0]), 1)
        zero = fit_item_offsets(*args, tau=1.0, step_tol=1e-6)
        bad = fit_item_offsets(*args, tau=1.0, step_tol=1e-6, x0=np.array([0.0, 0.0, 0.4]))
        for z, w in zip(zero, bad):
            assert np.allclose(z, w, atol=1e-4)
        delta, _, theta = bad
        assert delta[0] == pytest.approx(0.0, abs=1e-4)
        assert theta[0, 0] == pytest.approx(-theta[0, 1], abs=1e-4)
        assert theta[0, 1] > 0

    def test_raises_instead_of_returning_an_unconverged_fit(self, monkeypatch):
        import llm_kt.recalibrate as mod

        Y, a, b, skill_idx, n_skills = small_problem()
        monkeypatch.setattr(mod, "MAX_STEPS", 1)
        with pytest.raises(RuntimeError, match="step limit reached"):
            fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=2.0, tau_a=0.5, step_tol=1e-9)

    def test_rejects_responses_that_are_not_binary(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        Y[3, 3] = 0.5
        with pytest.raises(ValueError, match="only 0, 1 and NaN"):
            fit_item_offsets(Y, a, b, skill_idx, n_skills)

    def test_rejects_bad_priors_tolerance_shapes_and_start(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        for kwargs in ({"tau": np.inf}, {"tau": 0.0}, {"theta_prior_var": np.inf}, {"tau_a": np.inf}, {"tau_a": -1.0},
                       {"step_tol": 0.0}, {"step_tol": np.inf}):
            with pytest.raises(ValueError, match="finite and > 0"):
                fit_item_offsets(Y, a, b, skill_idx, n_skills, **kwargs)
        with pytest.raises(ValueError, match="must have shape"):
            fit_item_offsets(Y, a[:-1], b, skill_idx, n_skills)
        with pytest.raises(ValueError, match=r"integers in \[0, n_skills\)"):
            fit_item_offsets(Y, a, b, skill_idx + 5, n_skills)
        with pytest.raises(ValueError, match="2-d"):
            fit_item_offsets(Y[0], a, b, skill_idx, n_skills)
        size = n_skills * Y.shape[1] + 2 * Y.shape[0]
        bad = np.zeros(size)
        bad[3] = np.nan
        with pytest.raises(ValueError, match="x0 must be finite"):
            fit_item_offsets(Y, a, b, skill_idx, n_skills, tau_a=0.5, x0=bad)
        outside = np.zeros(size)
        outside[-1] = GAMMA_BOUND + 0.5   # a real bound violation is rejected, not clipped
        with pytest.raises(ValueError, match="gamma outside"):
            fit_item_offsets(Y, a, b, skill_idx, n_skills, tau_a=0.5, x0=outside)


def checkerboard(n=200, T=20):
    """Strictly concave problem whose optimum is exactly zero: balanced responses, steep items,
    a loose offset prior. Abilities and offsets can shift together almost for free."""
    Y = ((np.arange(n)[:, None] + np.arange(T)[None, :]) % 2).astype(float)
    return Y, np.full(n, 10.0), np.zeros(n), np.zeros(n, dtype=int), 1


class TestAcceptance:
    """What it takes for a fit to be returned."""

    def test_diagonal_residual_alone_would_accept_a_point_far_from_the_optimum(self):
        # at theta = delta = 1 every coordinate's own curvature is large, so the diagonal
        # residual is tiny, but the optimum is at zero; only the joint correction shows it
        Y, a, b, skill_idx, n_skills = checkerboard()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 16.0, 1.0, None)
        ones = np.ones(prob.size())
        assert prob.scaled_gradient(ones).max() < 1e-3
        assert np.abs(prob.joint_step(ones)).max() > 0.5
        assert prob.value(np.zeros(prob.size())) - prob.value(ones) > 1.0

    def test_a_point_that_fails_the_joint_check_is_never_returned(self, monkeypatch):
        # with no steps allowed the solver sits at the all-ones start, where the diagonal
        # residual passes and the joint check does not: it must raise, not return
        import llm_kt.recalibrate as mod

        Y, a, b, skill_idx, n_skills = checkerboard()
        ones = np.ones(n_skills * Y.shape[1] + Y.shape[0])
        monkeypatch.setattr(mod, "MAX_STEPS", 0)
        with pytest.raises(RuntimeError, match="step limit reached"):
            fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=16.0, x0=ones, step_tol=1e-3)

    def test_the_same_problem_is_solved_to_its_optimum_with_normal_limits(self):
        Y, a, b, skill_idx, n_skills = checkerboard()
        ones = np.ones(n_skills * Y.shape[1] + Y.shape[0])
        delta, _, theta, info = fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=16.0, x0=ones, return_info=True)
        assert np.abs(theta).max() < 1e-3 and np.abs(delta).max() < 1e-3
        assert info["converged"] is True and info["reason"] == "both checks passed"
        assert info["residual_diag"] <= 1e-4 and info["residual_joint"] <= 1e-4
        assert info["objective"] >= info["objective_start"]
        assert info["start"] == "supplied"

    def test_exact_joint_step_agrees_with_the_conjugate_gradient_solve(self):
        # two independent implementations of the same linear system, with and without gamma,
        # and with some gammas held at a bound
        Y, a, b, skill_idx, n_skills = small_problem()
        for tau_a in (None, 0.5, 50.0):
            prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 2.0, 1.0, tau_a)
            x = np.random.default_rng(4).normal(0, 0.4, prob.size())
            if tau_a is not None:
                k = prob.n_theta + prob.n_items
                x[k:k + 4] = [GAMMA_BOUND, -GAMMA_BOUND, GAMMA_BOUND, -GAMMA_BOUND]
            exact, by_cg = prob.joint_step(x), prob.joint_correction(x, rtol=1e-13)
            assert np.allclose(exact, by_cg, atol=1e-8), tau_a
            held = prob.active(x, prob.value_and_grad(x)[1])
            assert np.all(exact[held] == 0)      # coordinates held at a bound do not move

    def test_joint_correction_is_the_newton_step_when_discrimination_is_fixed(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 2.0, 1.0, None)
        x = np.random.default_rng(2).normal(0, 0.3, prob.size())
        grad = prob.value_and_grad(x)[1]
        h = 1e-5
        hessian = np.array([(prob.value_and_grad(x + h * e)[1] - prob.value_and_grad(x - h * e)[1]) / (2 * h)
                            for e in np.eye(prob.size())])
        assert np.allclose(prob.joint_step(x), np.linalg.solve(-hessian, grad), atol=1e-5)
        assert np.allclose(prob.joint_correction(x), np.linalg.solve(-hessian, grad), atol=1e-5)

    def test_observed_curvature_gives_the_true_newton_step_with_gamma(self):
        # with gamma learned the expected information is not the Hessian; `observed` must
        # give the Newton step of the actual objective where the Newton matrix is positive
        # definite (near a fitted solution), and None where it is not (a random point)
        Y, a, b, skill_idx, n_skills = small_problem()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 2.0, 1.0, 0.5)

        def hessian_at(x, h=1e-5):
            return np.array([(prob.value_and_grad(x + h * e)[1] - prob.value_and_grad(x - h * e)[1]) / (2 * h)
                             for e in np.eye(prob.size())])

        *_, info = fit_item_offsets(Y, a, b, skill_idx, n_skills, tau=2.0, tau_a=0.5, return_info=True)
        near = info["x"] + np.random.default_rng(6).normal(0, 0.02, prob.size())
        hessian = hessian_at(near)
        assert np.all(np.linalg.eigvalsh(-hessian) > 0)
        newton = prob.joint_step(near, observed=True)
        assert np.allclose(newton, np.linalg.solve(-hessian, prob.value_and_grad(near)[1]), atol=1e-5)
        assert not np.allclose(newton, prob.joint_step(near), atol=1e-4)   # it is not the scoring step

        far = np.random.default_rng(6).normal(0, 0.2, prob.size())
        assert np.linalg.eigvalsh(-hessian_at(far)).min() < 0
        assert prob.joint_step(far, observed=True) is None
        assert prob.joint_step(far) is not None                            # the scoring step always exists

    def test_damping_shortens_the_step_and_keeps_it_an_ascent_direction(self):
        Y, a, b, skill_idx, n_skills = checkerboard()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 16.0, 1.0, None)
        x = np.ones(prob.size())
        grad = prob.value_and_grad(x)[1]
        sizes = [np.abs(prob.joint_step(x, damping=lam)).max() for lam in (0.0, 1.0, 100.0, 1e6)]
        assert sizes == sorted(sizes, reverse=True) and sizes[-1] < 1e-3 * sizes[0]
        for lam in (0.0, 1.0, 100.0):
            assert grad @ prob.joint_step(x, damping=lam) > 0

    def test_saturated_items_with_a_very_loose_prior_from_a_bad_start(self):
        # always-right and always-wrong items, prior sd 16, and a start far away: undamped
        # Newton steps here are thousands of units long. The fit must still arrive, and at
        # the same point as from zero.
        rng = np.random.default_rng(8)
        n, T = 80, 30
        a = rng.uniform(0.5, 4.0, n)
        b = rng.normal(0, 1, n)
        Y = (rng.random((n, T)) < 0.3).astype(float)
        Y[:15, :] = 0.0
        Y[15:25, :] = 1.0
        skill_idx = np.arange(n) % 2
        zero = fit_item_offsets(Y, a, b, skill_idx, 2, tau=16.0, step_tol=1e-6)
        far = fit_item_offsets(Y, a, b, skill_idx, 2, tau=16.0, step_tol=1e-6,
                               x0=rng.normal(0, 5.0, 2 * T + n))
        for z, f in zip(zero, far):
            assert np.allclose(z, f, atol=1e-4)

    def test_bound_logic_both_bounds_and_both_directions(self):
        Y, a, b, skill_idx, n_skills = small_problem()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 2.0, 1.0, 0.5)
        k = prob.n_theta + prob.n_items
        x, grad = np.zeros(prob.size()), np.zeros(prob.size())
        #           upper,out  upper,in  lower,out  lower,in  interior  just inside upper, out
        x[k:k + 6] = [2.0, 2.0, -2.0, -2.0, 0.0, 2.0 - 5e-10]
        grad[k:k + 6] = [1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
        assert prob.active(x, grad)[k:k + 6].tolist() == [True, False, True, False, False, True]
        assert not prob.active(x, grad)[:k].any()

    def test_an_inward_gradient_at_a_bound_still_counts(self):
        # every gamma on the upper bound, abilities high, a weak gamma prior. Item 0 is always
        # right, so its likelihood wants a still larger gamma: gradient points outside, the
        # bound is active, nothing to fix. Item 1 is always wrong: its gradient points back
        # inside, and that must show up as a residual however close to the bound it sits.
        Y, a, b, skill_idx, n_skills = small_problem()
        prob = RecalibrationProblem(Y, a, b, skill_idx, n_skills, 2.0, 1.0, 50.0)
        k = prob.n_theta + prob.n_items
        x = np.zeros(prob.size())
        theta = x[:prob.n_theta].reshape(n_skills, Y.shape[1])
        theta[0, :] = b[0] + 0.3   # item 0 is in skill 0, item 1 in skill 1: both sit just above
        theta[1, :] = b[1] + 0.3   # their difficulty, so neither is saturated
        x[k:] = GAMMA_BOUND
        g = prob.value_and_grad(x)[1][k:]
        residual = prob.scaled_gradient(x)[k:]
        assert g[0] > 0 and residual[0] == 0 and prob.joint_step(x)[k] == 0
        assert g[1] < 0 and residual[1] > 1e-2
        assert np.all(residual[g > 0] == 0) and np.all(residual[g < 0] > 0)


def simulate_disc(n_items=600, T=31, n_skills=3, seed=1):
    """Supplied a is off by a log-normal factor (sd 0.5); supplied b is off by N(0, 0.8)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.8, 2.0, n_items)
    b_fluid = rng.normal(0, 1, n_items)
    delta_true = rng.normal(0, 0.8, n_items)
    log_factor = rng.normal(0, 0.5, n_items)
    skill_idx = rng.integers(0, n_skills, n_items)
    theta_true = np.cumsum(rng.normal(0.08, 0.05, (n_skills, T)), axis=1) - 1.0
    z = (a * np.exp(log_factor))[:, None] * (theta_true[skill_idx, :] - (b_fluid + delta_true)[:, None])
    Y = (rng.random((n_items, T)) < expit(z)).astype(float)
    return a, b_fluid, delta_true, log_factor, skill_idx, Y


class TestDiscriminationOffsets:
    def test_recovers_both_offsets(self):
        a, b, delta_true, log_factor, skill_idx, Y = simulate_disc()
        delta, gamma, _ = fit_item_offsets(Y[:, :30], a, b, skill_idx, n_skills=3, tau=1.0, tau_a=0.5)
        assert np.corrcoef(gamma, log_factor)[0, 1] > 0.6
        assert np.corrcoef(delta, delta_true)[0, 1] > 0.8
        assert np.all(np.abs(gamma) <= 2.0)

    def test_both_offsets_beat_delta_only_held_out(self):
        a, b, _delta_true, _log_factor, skill_idx, Y = simulate_disc()
        hist, final = Y[:, :30], Y[:, 30]
        ll = lambda p: -np.mean(final * np.log(p) + (1 - final) * np.log(1 - p))

        def held_out(tau_a):
            delta, gamma, theta = fit_item_offsets(hist, a, b, skill_idx, n_skills=3, tau=1.0, tau_a=tau_a)
            p = expit(a * np.exp(gamma) * (theta[skill_idx, -1] - (b + delta)))
            return ll(np.clip(p, 1e-6, 1 - 1e-6))

        assert held_out(0.5) < held_out(None)


def _long(Y, skill_idx):
    return pd.DataFrame([{"item_id": f"i{i:03d}", "checkpoint_idx": c, "skill": f"s{skill_idx[i]}", "correct": Y[i, c]}
                         for i in range(Y.shape[0]) for c in range(Y.shape[1])])


class TestWarmStart:
    def setup_method(self):
        Y, a, b, skill_idx, _ = small_problem(n_items=30, T=8, missing=False)
        self.Y, self.skill_idx = Y, skill_idx
        self.params = pd.DataFrame({"a": a, "b": b}, index=[f"i{i:03d}" for i in range(len(a))])

    def walk(self, state, tau_a=None, tau=1.5):
        """Recalibrate on histories of 6, 7 and 8 checkpoints; return the last table and the state flags."""
        flags = []
        for T in (6, 7, 8):
            out = recalibrated_params(_long(self.Y[:, :T], self.skill_idx), self.params, tau=tau, tau_a=tau_a, state=state)
            flags.append(None if state is None else state["warm"])
        return out, flags

    def test_fixed_discrimination_warm_start_gives_the_cold_start_fit(self):
        import llm_kt.recalibrate as mod

        warm, flags = self.walk({})
        assert flags == [False, True, True]
        mod._CACHE.clear()                      # or the "cold" walk would just read the warm fits back
        cold_state = {}
        for T in (6, 7, 8):
            mod._CACHE.clear()
            cold_state.clear()                  # no previous solution: every fit starts from zero
            cold = recalibrated_params(_long(self.Y[:, :T], self.skill_idx), self.params, tau=1.5, state=cold_state)
            assert cold_state["diagnostics"]["cache_hit"] is False
            assert cold_state["diagnostics"]["start"] == "zero"
        assert np.allclose(warm[["a", "b"]], cold[["a", "b"]], atol=1e-3)

    def test_learned_discrimination_always_starts_from_zero(self):
        _, flags = self.walk({}, tau_a=0.5)
        assert flags == [False, False, False]

    def test_state_is_not_reused_when_something_else_changed(self):
        state = {}
        recalibrated_params(_long(self.Y[:, :6], self.skill_idx), self.params, tau=1.5, state=state)
        changed = self.Y[:, :7].copy()
        changed[4, 2] = 1 - changed[4, 2]            # an earlier response differs
        recalibrated_params(_long(changed, self.skill_idx), self.params, tau=1.5, state=state)
        assert state["warm"] is False
        recalibrated_params(_long(self.Y[:, :8], self.skill_idx), self.params, tau=1.5, state=state)
        assert state["warm"] is False                # history is not the previous one plus a checkpoint
        state = {}
        recalibrated_params(_long(self.Y[:, :6], self.skill_idx), self.params, tau=1.5, state=state)
        recalibrated_params(_long(self.Y[:, :7], self.skill_idx), self.params, tau=3.0, state=state)
        assert state["warm"] is False                # a different prior

    def test_state_is_not_reused_when_items_or_their_parameters_or_skills_change(self):
        first = _long(self.Y[:, :6], self.skill_idx)
        nxt = _long(self.Y[:, :7], self.skill_idx)

        def warm_after(history, params):
            state = {}
            recalibrated_params(first, self.params, tau=1.5, state=state)
            recalibrated_params(history, params, tau=1.5, state=state)
            return state["warm"]

        assert warm_after(nxt, self.params) is True                      # nothing else changed
        assert warm_after(nxt[nxt["item_id"] != "i005"], self.params) is False   # an item is gone
        changed_a = self.params.copy()
        changed_a.loc["i003", "a"] *= 1.1
        assert warm_after(nxt, changed_a) is False
        changed_b = self.params.copy()
        changed_b.loc["i003", "b"] += 0.1
        assert warm_after(nxt, changed_b) is False
        other_skill = nxt.copy()
        other_skill.loc[other_skill["item_id"] == "i004", "skill"] = "s1" if self.skill_idx[4] == 0 else "s0"
        first_same_skills = first  # the first fit keeps the original skills
        assert first_same_skills is first
        assert warm_after(other_skill, self.params) is False


class TestCache:
    def setup_method(self):
        Y, a, b, skill_idx, _ = small_problem(n_items=30, T=8, missing=False)
        self.history = _long(Y, skill_idx)
        self.params = pd.DataFrame({"a": a, "b": b}, index=[f"i{i:03d}" for i in range(len(a))])

    def test_second_call_reuses_the_fit_and_says_so(self):
        first, second = {}, {}
        one = recalibrated_params(self.history, self.params, tau=1.5, tau_a=0.5, state=first)
        two = recalibrated_params(self.history, self.params, tau=1.5, tau_a=0.5, state=second)
        assert first["diagnostics"]["cache_hit"] is False and second["diagnostics"]["cache_hit"] is True
        assert one.equals(two)
        assert first["diagnostics"]["converged"] is True
        assert first["diagnostics"]["residual_joint"] <= 1e-4

    def test_any_change_to_the_inputs_is_a_new_fit(self):
        recalibrated_params(self.history, self.params, tau=1.5, state={})
        for history, params, kwargs in [
            (self.history, self.params, {"tau": 2.0}),
            (self.history, self.params, {"tau": 1.5, "tau_a": 0.5}),
            (self.history.assign(correct=lambda d: d["correct"].where(d.index != 7, 1 - d["correct"])), self.params,
             {"tau": 1.5}),
            (self.history, self.params.assign(b=lambda d: d["b"] + 0.01), {"tau": 1.5}),
            (self.history.assign(skill=lambda d: d["skill"].where(d["item_id"] != "i004", "s9")), self.params,
             {"tau": 1.5}),
        ]:
            state = {}
            recalibrated_params(history, params, state=state, **kwargs)
            assert state["diagnostics"]["cache_hit"] is False

    def test_a_cache_hit_still_lets_the_next_origin_start_warm(self):
        short = self.history[self.history["checkpoint_idx"] <= 6]
        recalibrated_params(short, self.params, tau=1.5, state={})
        state = {}
        recalibrated_params(short, self.params, tau=1.5, state=state)       # hit
        assert state["diagnostics"]["cache_hit"] is True
        recalibrated_params(self.history, self.params, tau=1.5, state=state)  # one more checkpoint
        assert state["warm"] is True


class TestRecalibratedParams:
    def test_returns_adjusted_table(self):
        a, b, _delta_true, skill_idx, _theta_true, Y = simulate(n_items=50, T=5)
        items = [f"mmlu_s{skill_idx[i]}_{i}" for i in range(50)]
        rows = []
        for i, it in enumerate(items):
            for t in range(5):
                rows.append({"model": "m", "checkpoint_idx": t, "skill": f"s{skill_idx[i]}", "item_id": it, "correct": int(Y[i, t])})
        history = pd.DataFrame(rows)
        params = pd.DataFrame({"a": a, "b": b}, index=pd.Index(items, name="item_id"))
        out = recalibrated_params(history, params, tau=1.0)
        assert list(out.columns) == ["a", "b", "delta", "gamma"]
        assert len(out) == 50
        assert np.allclose(out["b"] - out["delta"], params.loc[out.index, "b"])
        assert np.allclose(out["a"], params.loc[out.index, "a"])
        assert np.allclose(out["gamma"], 0.0)

    def test_tau_a_scales_discrimination(self):
        a, b, _delta_true, skill_idx, _theta_true, Y = simulate(n_items=50, T=5)
        items = [f"mmlu_s{skill_idx[i]}_{i}" for i in range(50)]
        history = pd.DataFrame([{"model": "m", "checkpoint_idx": t, "skill": f"s{skill_idx[i]}", "item_id": it,
                                 "correct": int(Y[i, t])} for i, it in enumerate(items) for t in range(5)])
        params = pd.DataFrame({"a": a, "b": b}, index=pd.Index(items, name="item_id"))
        out = recalibrated_params(history, params, tau=1.0, tau_a=0.5)
        assert not np.allclose(out["gamma"], 0.0)
        assert np.allclose(out["a"], params.loc[out.index, "a"] * np.exp(out["gamma"]))

    def test_items_missing_from_params_are_ignored(self):
        history = pd.DataFrame({"model": "m", "checkpoint_idx": [0, 0, 1, 1], "skill": "s",
                                "item_id": ["x", "y", "x", "y"], "correct": [1, 0, 1, 0]})
        params = pd.DataFrame({"a": [1.0], "b": [0.0]}, index=pd.Index(["x"], name="item_id"))
        out = recalibrated_params(history, params)
        assert list(out.index) == ["x"]
