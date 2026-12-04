import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from llm_kt.tskirt import (
    PROBIT_SCALE,
    TSKIRT,
    _score_probit,
    effective_discrimination,
    fit_theta_probit,
    to_probit,
)


class TestConversion:
    def test_logistic_to_probit_divides_discrimination_only(self):
        a, b = to_probit(np.array([1.7, 3.4]), np.array([0.5, -0.5]))
        assert a == pytest.approx([1.0, 2.0])
        assert b == pytest.approx([0.5, -0.5])
        assert PROBIT_SCALE == pytest.approx(1.7)


class TestEffectiveDiscrimination:
    def test_no_elapsed_time_leaves_a_unchanged(self):
        a = np.array([0.5, 1.0, 2.0])
        assert effective_discrimination(a, nu=0.3, elapsed=np.zeros(3)) == pytest.approx(a)

    def test_older_responses_are_down_weighted(self):
        a = np.array([1.0, 1.0, 1.0])
        eff = effective_discrimination(a, nu=0.3, elapsed=np.array([0.0, 10.0, 100.0]))
        assert eff[0] > eff[1] > eff[2] > 0

    def test_zero_drift_means_no_down_weighting(self):
        a = np.array([1.0, 1.0])
        assert effective_discrimination(a, nu=0.0, elapsed=np.array([0.0, 1e6])) == pytest.approx(a)


class TestFitThetaProbit:
    def test_recovers_ability(self):
        rng = np.random.default_rng(1)
        a = rng.uniform(0.5, 1.5, 3000)
        b = rng.normal(0, 1, 3000)
        for true_theta in (-1.0, 0.8):
            y = (rng.random(3000) < norm.cdf(a * (true_theta - b))).astype(int)
            est = fit_theta_probit(a, b, y, prior_var=100.0)
            assert est == pytest.approx(true_theta, abs=0.12)

    def test_no_data_returns_prior_mean(self):
        assert fit_theta_probit(np.array([]), np.array([]), np.array([])) == 0.0

    @staticmethod
    def _old_fisher_scoring(a, b, y, prior_var=1.0, iters=30, tol=1e-6):
        """The solver used until 2026-11-17, kept here only to show what it got wrong."""
        theta = 0.0
        for _ in range(iters):
            z = a * (theta - b)
            cdf = np.clip(norm.cdf(z), 1e-12, 1 - 1e-12)
            pdf = norm.pdf(z)
            grad = float(np.sum(a * pdf * (y / cdf - (1 - y) / (1 - cdf))) - theta / prior_var)
            info = float(np.sum(a * a * pdf * pdf / (cdf * (1 - cdf))) + 1.0 / prior_var)
            step = grad / info
            theta += step
            if abs(step) < tol:
                break
        return theta

    def _hard_cases(self):
        rng = np.random.default_rng(7)
        for n, a_hi, p_right, prior_var in [(50, 4.0, 0.02, 1.0), (200, 6.0, 0.0, 1.0), (200, 6.0, 1.0, 1.0),
                                            (30, 3.0, 0.25, 100.0), (400, 8.0, 0.1, 0.25), (5, 10.0, 0.5, 1.0)]:
            for _ in range(20):
                a = rng.uniform(0.05, a_hi, n)
                b = rng.normal(0, 2.5, n)
                y = (rng.random(n) < p_right).astype(float)
                yield a, b, y, prior_var

    def test_solution_is_a_stationary_point_on_hard_inputs(self):
        # steep items, extreme difficulties, all-wrong and all-right response patterns
        for a, b, y, prior_var in self._hard_cases():
            est = fit_theta_probit(a, b, y, prior_var=prior_var)
            eps = 1e-6
            assert _score_probit(est - eps, a, b, y, prior_var) > 0 > _score_probit(est + eps, a, b, y, prior_var)

    def test_old_solver_missed_the_optimum_on_some_of_these(self):
        # regression guard: the cases above include ones the undamped solver did not solve
        missed = sum(
            abs(self._old_fisher_scoring(a, b, y, pv) - fit_theta_probit(a, b, y, prior_var=pv)) > 1e-3
            for a, b, y, pv in self._hard_cases()
        )
        assert missed > 0

    def test_matches_an_independent_maximisation_of_the_log_posterior(self):
        # reference that does not use _score_probit: maximise the log posterior directly
        from scipy.optimize import minimize_scalar

        def neg_log_post(theta, a, b, y, prior_var):
            z = a * (theta - b)
            return -(np.sum(np.where(y > 0.5, norm.logcdf(z), norm.logsf(z))) - theta * theta / (2 * prior_var))

        for case in self._hard_cases():
            a, b, y, prior_var = case
            est = fit_theta_probit(a, b, y, prior_var=prior_var)
            ref = minimize_scalar(neg_log_post, bounds=(est - 50, est + 50), args=case, method="bounded",
                                  options={"xatol": 1e-9})
            assert neg_log_post(est, *case) <= ref.fun + 1e-7
            # the score agrees with a finite difference of the same objective
            h = 1e-5
            fd = -(neg_log_post(est + h, *case) - neg_log_post(est - h, *case)) / (2 * h)
            assert _score_probit(est, a, b, y, prior_var) == pytest.approx(fd, abs=1e-3)

    def test_rejects_bad_inputs(self):
        ok = np.array([1.0, 1.0])
        with pytest.raises(ValueError, match="only 0 and 1"):
            fit_theta_probit(ok, ok, np.array([0.5, 1.0]))
        with pytest.raises(ValueError, match="one length"):
            fit_theta_probit(ok, ok, np.array([1.0]))
        with pytest.raises(ValueError, match="finite"):
            fit_theta_probit(np.array([np.nan, 1.0]), ok, np.array([0.0, 1.0]))
        with pytest.raises(ValueError, match="prior_var"):
            fit_theta_probit(ok, ok, np.array([0.0, 1.0]), prior_var=0.0)

    def test_all_wrong_and_all_right_stay_finite(self):
        a = np.full(100, 2.0)
        b = np.zeros(100)
        low = fit_theta_probit(a, b, np.zeros(100))
        high = fit_theta_probit(a, b, np.ones(100))
        assert np.isfinite(low) and np.isfinite(high)
        assert low == pytest.approx(-high)
        assert low < -1.0


def make_history(theta_by_ckpt: dict[int, float], items: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t, theta in theta_by_ckpt.items():
        a_p, b_p = to_probit(items["a"].to_numpy(), items["b"].to_numpy())
        p = norm.cdf(a_p * (theta - b_p))
        y = (rng.random(len(items)) < p).astype(int)
        for item, c in zip(items["item_id"], y):
            rows.append({"model": "m", "checkpoint_idx": t, "checkpoint_label": f"step{t}", "step": t,
                         "tokens_seen_b": pd.NA, "benchmark": "mmlu", "skill": "s", "item_id": item, "correct": int(c)})
    return pd.DataFrame(rows)


@pytest.fixture
def items():
    rng = np.random.default_rng(2)
    return pd.DataFrame({"item_id": [f"mmlu_s_{i}" for i in range(400)], "a": rng.uniform(1.0, 2.5, 400), "b": rng.normal(0, 1, 400)})


class TestTSKIRTPredictor:
    def test_predict_shape_and_range(self, items):
        hist = make_history({0: -1.0, 1: -0.5, 2: 0.0}, items)
        target = hist[hist.checkpoint_idx == 2].drop(columns="correct").assign(checkpoint_idx=3).reset_index(drop=True)
        m = TSKIRT(items, nu=0.3)
        p = m.predict(hist, target, horizon=1)
        assert p.shape == (len(target),)
        assert ((p >= 0) & (p <= 1)).all()

    def test_drift_tracks_recent_ability_better_than_static(self, items):
        # ability jumps from -1.5 (many old checkpoints) to +1.5 (one recent checkpoint)
        hist = make_history({t: -1.5 for t in range(10)} | {10: 1.5}, items)
        static = TSKIRT(items, nu=0.0)   # nu = 0: every response weighted equally -> pulled toward -1.5
        drift = TSKIRT(items, nu=1.0)    # moderate drift: old responses discounted (a / sqrt(1 + a^2 nu^2 d))
        strong = TSKIRT(items, nu=20.0)  # strong drift: old responses nearly ignored -> near +1.5
        theta_static = static.fit_skill_theta(hist, origin_time=10.0)["s"]
        theta_drift = drift.fit_skill_theta(hist, origin_time=10.0)["s"]
        theta_strong = strong.fit_skill_theta(hist, origin_time=10.0)["s"]
        # the paper's discount is a / sqrt(1 + a^2 nu^2 d): the score of an old response shrinks
        # only like 1/sqrt(d), so a moderate nu moves theta a little and a large nu a lot
        assert theta_static < -1.0
        assert theta_drift > theta_static
        assert theta_strong > 0.5

    def test_forecast_uncertainty_pulls_probabilities_toward_half(self, items):
        hist = make_history({0: 1.5, 1: 1.5, 2: 1.5}, items)
        base = hist[hist.checkpoint_idx == 2].drop(columns="correct").reset_index(drop=True)
        m = TSKIRT(items, nu=0.5)
        p_near = m.predict(hist, base.assign(checkpoint_idx=3), horizon=1)
        p_far = m.predict(hist, base.assign(checkpoint_idx=23), horizon=21)
        # farther ahead => more Wiener variance => predictions less extreme
        assert np.mean(np.abs(p_far - 0.5)) < np.mean(np.abs(p_near - 0.5))

    def test_items_without_params_fall_back_to_skill_mean(self, items):
        hist = make_history({0: 0.0, 1: 0.0}, items)
        target = hist[hist.checkpoint_idx == 1].drop(columns="correct").assign(checkpoint_idx=2).reset_index(drop=True)
        m = TSKIRT(items.iloc[1:], nu=0.3)
        p = pd.Series(m.predict(hist, target, horizon=1), index=target.item_id)
        skill_mean = hist[hist.checkpoint_idx == 1]["correct"].mean()
        assert p[items.item_id.iloc[0]] == pytest.approx(skill_mean)


class TestRecalibrateFlag:
    def test_recalibrated_tskirt_runs_and_updates_params(self, items):
        hist = make_history({0: 0.0, 1: 0.2, 2: 0.4}, items)
        target = hist[hist.checkpoint_idx == 2].drop(columns="correct").assign(checkpoint_idx=3).reset_index(drop=True)
        m = TSKIRT(items, nu=0.5, recalibrate=True, tau=1.0)
        before = m.params["b"].to_numpy().copy()
        p = m.predict(hist, target, horizon=1)
        assert m.name.endswith("_recal_tau1")
        assert p.shape == (len(target),) and ((p >= 0) & (p <= 1)).all()
        assert not np.allclose(m.params["b"].to_numpy(), before)

    def test_tau_a_changes_discrimination_and_name(self, items):
        hist = make_history({0: 0.0, 1: 0.2, 2: 0.4}, items)
        target = hist[hist.checkpoint_idx == 2].drop(columns="correct").assign(checkpoint_idx=3).reset_index(drop=True)
        m = TSKIRT(items, nu=0.5, recalibrate=True, tau=1.0, tau_a=0.5)
        before = m.params["a"].to_numpy().copy()
        p = m.predict(hist, target, horizon=1)
        assert m.name.endswith("_recal_tau1_taua0.5")
        assert p.shape == (len(target),) and ((p >= 0) & (p <= 1)).all()
        assert not np.allclose(m.params["a"].to_numpy(), before)
