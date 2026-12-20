import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from llm_kt.evaluate import assign_blocks

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = "m"
N_CKPT = 20
SUBJECTS = [f"s{i}" for i in range(4)]


@pytest.fixture(scope="module")
def six():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("analyze_six_models", REPO_ROOT / "scripts" / "analyze_six_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frame(predictors: dict[str, float], n_ckpt: int = N_CKPT) -> pd.DataFrame:
    """Complete result rows: every predictor on targets 2..n_ckpt-1 and every subject."""
    ranges = assign_blocks(n_ckpt)
    block = lambda t: next(b for b, (lo, hi) in ranges.items() if lo <= t <= hi)
    return pd.DataFrame([
        {"predictor": name, "model": MODEL, "origin_idx": t - 1, "target_idx": t, "block": block(t), "skill": s,
         "n": 10 + i, "log_loss": loss, "brier": 0.2, "accuracy": 0.6, "auc": 0.7, "horizon": 1}
        for name, loss in predictors.items() for t in range(2, n_ckpt) for i, s in enumerate(SUBJECTS)])


def problems(six, df, expected=("a", "b")):
    return six.completeness_problems(df, MODEL, list(expected), N_CKPT, n_subjects=len(SUBJECTS))


class TestCompletenessGate:
    def test_complete_inputs_pass(self, six):
        assert problems(six, frame({"a": 0.5, "b": 0.4})) == []

    def test_predictor_missing_everywhere(self, six):
        out = problems(six, frame({"a": 0.5}))
        assert any("predictor b is missing" in p for p in out)

    def test_slice_missing_from_every_predictor(self, six):
        # an intersection of slices cannot see this: all predictors lack target 7
        df = frame({"a": 0.5, "b": 0.4})
        out = problems(six, df[df["target_idx"] != 7])
        assert len(out) == 2 and all("missing targets [7]" in p for p in out)

    def test_one_slice_missing_from_one_predictor(self, six):
        df = frame({"a": 0.5, "b": 0.4})
        drop = (df["predictor"] == "b") & (df["target_idx"] == 9) & (df["skill"] == "s1")
        assert any("b has" in p for p in problems(six, df[~drop]))

    def test_duplicate_slice(self, six):
        df = frame({"a": 0.5, "b": 0.4})
        assert any("duplicate" in p for p in problems(six, pd.concat([df, df.iloc[[0]]])))

    def test_item_count_mismatch(self, six):
        df = frame({"a": 0.5, "b": 0.4})
        df.loc[(df["predictor"] == "b") & (df["target_idx"] == 5), "n"] += 1
        assert any("item counts differ" in p for p in problems(six, df))

    def test_unexpected_predictor_and_wrong_subject_count(self, six):
        out = problems(six, frame({"a": 0.5, "b": 0.4, "c": 0.3}))
        assert any("unexpected predictor c" in p for p in out)
        df = frame({"a": 0.5, "b": 0.4})
        assert any("subjects" in p for p in problems(six, df[df["skill"] != "s3"]))

    def test_test_target_labelled_as_validation(self, six):
        df = frame({"a": 0.5, "b": 0.4})
        df.loc[df["target_idx"] == df["target_idx"].max(), "block"] = "val"
        assert any("wrong block label" in p for p in problems(six, df))

    def test_non_finite_scores_and_bad_counts(self, six):
        for col in ("log_loss", "brier", "accuracy"):
            df = frame({"a": 0.5, "b": 0.4})
            df.loc[3, col] = float("nan") if col != "brier" else float("inf")
            assert any(f"non-finite {col}" in p for p in problems(six, df)), col
        df = frame({"a": 0.5, "b": 0.4})
        df["n"] = df["n"].astype(float)
        df.loc[df["target_idx"] == 5, "n"] = 0.0
        assert any("positive whole numbers" in p for p in problems(six, df))
        df = frame({"a": 0.5, "b": 0.4})
        df["auc"] = float("nan")   # an undefined AUC is allowed
        assert problems(six, df) == []

    def test_other_model_or_horizon(self, six):
        df = frame({"a": 0.5, "b": 0.4})
        other = df.assign(model="x")
        assert any("other models" in p for p in problems(six, pd.concat([df, other])))
        assert any("horizons" in p for p in problems(six, df.assign(horizon=5)))


GRID = {"g_lo": {"q": 0.1}, "g_mid": {"q": 0.3}, "g_hi": {"q": 1.0}}


class TestSelection:
    def val(self, losses):
        df = frame(losses)
        return df[df["block"] == "val"]

    def test_lowest_validation_loss_wins(self, six):
        s = six.select(self.val({"g_lo": 0.50, "g_mid": 0.40, "g_hi": 0.45}), GRID)
        assert s.loc[s["chosen"], "predictor"].tolist() == ["g_mid"]
        assert s.loc[s["chosen"], "edge"].iloc[0] == ""

    def test_tie_goes_to_first_name_and_edge_is_flagged(self, six):
        s = six.select(self.val({"g_lo": 0.40, "g_mid": 0.45, "g_hi": 0.40}), GRID)
        assert s.loc[s["chosen"], "predictor"].tolist() == ["g_hi"]
        assert s.loc[s["chosen"], "edge"].iloc[0] == "q"

    def test_refuses_rows_outside_validation(self, six):
        with pytest.raises(ValueError, match="validation rows only"):
            six.select(frame({"g_lo": 0.5, "g_mid": 0.4, "g_hi": 0.45}), GRID)

    def test_ignores_predictors_outside_the_grid(self, six):
        s = six.select(self.val({"g_lo": 0.5, "g_mid": 0.4, "g_hi": 0.45, "baseline": 0.1}), GRID)
        assert set(s["predictor"]) == set(GRID)


def test_standard_errors_do_not_depend_on_the_rest_of_the_roster(six):
    df = frame({"a": 0.40, "b": 0.50, "c": 0.45})
    df["log_loss"] += df["skill"].map({s: 0.03 * i for i, s in enumerate(SUBJECTS)})   # subjects differ, so the errors are not zero
    together = six.score(df, ["a", "b", "c"]).set_index(["block", "predictor"])
    alone = six.score(df[df["predictor"] == "c"], ["c"]).set_index(["block", "predictor"])
    assert list(together.index) == [(b, name) for b in ("val", "test") for name in ("a", "b", "c")]
    assert together.loc[("test", "c"), "log_loss_se"] > 0
    pd.testing.assert_frame_equal(together.loc[alone.index], alone)


def test_contrasts_cover_primary_and_sensitivity(six):
    kinds = [k for k, _, _ in six.contrasts({"DriftIRT": "d"})]
    assert kinds == ["DriftIRT minus Baseline*", "DriftIRT minus Baseline", "Baseline* minus Baseline",
                     "Baseline alpha=0 minus Baseline", "Baseline* alpha=0 minus Baseline*",
                     "sensitivity: DriftIRT minus Baseline* alpha=0", "sensitivity: DriftIRT minus Baseline alpha=0"]


def test_roster_matches_the_spec_grid(six):
    names = six.roster()
    assert names[:4] == ["item_mean", "item_mean_ewma_r0.917004", "item_mean_a0", "item_mean_ewma_r0.917004_a0"]
    frozen = six.families()
    assert len(names) == len(set(names)) == 4 + len({name for f in frozen.values() for name in f["grid"]})
    assert "drift_irt_qt0.003_qd0.03_pv1_fv0_zres" in names
    assert list(frozen["DriftIRT"]["tags"]) == ["driftx"]    # the recomputed files, never the first run's
    assert len(six.FAMILIES["T-SKIRT"]["grid"]) == 9
    assert "tskirt_nu0.5_checkpoint_idx_recal_tau16" in six.FAMILIES["T-SKIRT"]["grid"]
    assert len(six.FAMILIES["T-SKIRT, learned discrimination"]["grid"]) == 6
    assert "tskirt_nu0.25_checkpoint_idx_recal_tau2_taua0.5" in six.FAMILIES["T-SKIRT, learned discrimination"]["grid"]


class TestBKTRows:
    """Spec §13: one family of eight settings, and a second row chosen from its rho = 1 settings."""

    def test_grid_is_the_eight_frozen_settings(self, six):
        grid = six.FAMILIES["BKT"]["grid"]
        assert len(grid) == 8
        assert {"bkt_k0.1_r0.9_skill", "bkt_k1_r1_skill", "bkt_k0.1_r1_fluid_lo-2_hi1",
                "bkt_k1_r0.9_fluid_lo-2_hi1"} <= set(grid)
        assert set(grid) <= set(six.roster())

    def test_without_recency_is_the_rho_one_half_and_has_no_files_of_its_own(self, six):
        grid = six.FAMILIES["BKT without recency"]["grid"]
        assert set(grid) == {name for name in six.FAMILIES["BKT"]["grid"] if "_r1_" in name}
        assert len(grid) == 4
        assert six.FAMILIES["BKT without recency"]["tags"] == {}

    def test_each_file_is_read_once(self, six):
        names = [f.name for f in six.files(MODEL)]
        assert len(names) == len(set(names))
        assert sum("_bkt_" in name for name in names) == 4
        assert f"models_six_bkt_fluid_k0.1_{MODEL}_h1.parquet" in names

    def test_tags_carry_the_frozen_arguments(self, six):
        tags = six.FAMILIES["BKT"]["tags"]
        assert list(tags) == ["bkt_skill_k0.1", "bkt_skill_k1", "bkt_fluid_k0.1", "bkt_fluid_k1"]
        assert tags["bkt_fluid_k1"] == {"predictors": ["bkt"], "kappa": [1.0], "rho": [0.9, 1.0], "anchor": ["fluid"],
                                        "theta_lo": [-2.0], "theta_hi": [1.0]}

    def test_without_recency_ignores_a_better_setting_that_has_recency(self, six):
        losses = {name: 0.50 for name in six.FAMILIES["BKT"]["grid"]}
        losses["bkt_k0.1_r0.9_skill"] = 0.30      # the family winner, with recency
        losses["bkt_k1_r1_fluid_lo-2_hi1"] = 0.40  # the best setting without it
        df = frame(losses)
        val = df[df["block"] == "val"]

        def pick(family: str) -> str:
            s = six.select(val, six.FAMILIES[family]["grid"])
            return s.loc[s["chosen"], "predictor"].iloc[0]

        assert pick("BKT") == "bkt_k0.1_r0.9_skill"
        assert pick("BKT without recency") == "bkt_k1_r1_fluid_lo-2_hi1"

    def test_run_record_gate_on_a_bkt_tag(self, six):
        expected = six.FAMILIES["BKT"]["tags"]["bkt_skill_k0.1"]
        args = {**six.COMMON_ARGS, **expected, "models": [MODEL], "tag": f"six_bkt_skill_k0.1_{MODEL}"}
        record = {"args": args, "source_sha256": {"src/llm_kt/bkt.py": "abc"}}
        assert six.run_record_problems(record, MODEL, "bkt_skill_k0.1", expected) == []
        for change in ({"kappa": [1.0]}, {"rho": [0.9]}, {"anchor": ["fluid"]}, {"theta_lo": [-1.0]}):
            wrong = {**record, "args": {**args, **change}}
            problems = six.run_record_problems(wrong, MODEL, "bkt_skill_k0.1", expected)
            assert len(problems) == 1 and next(iter(change)) in problems[0]

    def test_procedure_gate_needs_the_run_record_and_no_diagnostics_file(self, six, tmp_path, monkeypatch):
        import json

        monkeypatch.setattr(six.ab, "PROC", tmp_path)
        monkeypatch.setattr(six, "FAMILIES", {k: six.FAMILIES[k] for k in ("BKT", "BKT without recency")})
        for tag, expected in six.FAMILIES["BKT"]["tags"].items():
            kappa, anchor = expected["kappa"][0], expected["anchor"][0]
            frame({six.bkt_name(kappa, rho, anchor): 0.4 for rho in six.BKT_RHO}).to_parquet(
                six.result_file(tag, MODEL))
            args = {**six.COMMON_ARGS, **expected, "models": [MODEL], "tag": f"six_{tag}_{MODEL}"}
            six.result_file(tag, MODEL, "_run.json").write_text(
                json.dumps({"args": args, "source_sha256": {"src/llm_kt/bkt.py": "abc"}}))
        records: dict = {}
        assert six.procedure_problems(MODEL, N_CKPT, records) == []
        assert len(records["bkt"]) == 4 and six.source_identity_problems(records) == []

        six.result_file("bkt_fluid_k1", MODEL, "_run.json").unlink()
        problems = six.procedure_problems(MODEL, N_CKPT)
        assert len(problems) == 1 and "models_six_bkt_fluid_k1_m_h1_run.json" in problems[0]


class TestDriftExactGate:
    N = 6   # checkpoints 0..5, so checkpoints 0..4 are filtered

    def updates(self, names=("d1", "d2")):
        return pd.DataFrame([{"predictor": n, "model": MODEL, "update": "exact", "checkpoint_idx": c,
                              "max_joint_step_theta": 1e-9, "max_joint_step_delta": 2e-9}
                             for n in names for c in range(self.N - 1)])

    def check(self, six, record=None, updates=None):
        record = {"procedure": {"drift_irt_update": "exact"}} if record is None else record
        return six.drift_exact_problems(record, self.updates() if updates is None else updates, MODEL,
                                        ["d1", "d2"], self.N)

    def test_passes(self, six):
        assert self.check(six) == []

    def test_run_record_must_name_the_exact_update(self, six):
        assert any("run record" in p for p in self.check(six, record={"procedure": {"drift_irt_update": "fixed count"}}))
        assert any("run record" in p for p in self.check(six, record={}))

    def test_missing_checkpoint_or_predictor(self, six):
        u = self.updates()
        assert any("d2 has update diagnostics for 4" in p for p in
                   self.check(six, updates=u[~((u["predictor"] == "d2") & (u["checkpoint_idx"] == 3))]))
        assert any("d2 has update diagnostics for 0" in p for p in self.check(six, updates=self.updates(names=("d1",))))

    def test_not_exact_or_not_at_the_optimum(self, six):
        u = self.updates()
        u.loc[2, "update"] = "fixed count"
        assert any("not marked exact" in p for p in self.check(six, updates=u))
        u = self.updates()
        u.loc[2, "max_joint_step_delta"] = 0.05
        assert any("stopped 0.05" in p for p in self.check(six, updates=u))
        u = self.updates()
        u.loc[2, "max_joint_step_theta"] = float("nan")
        assert any("stopped" in p for p in self.check(six, updates=u))


class TestRecalibrationGate:
    N = 6   # origins 1..4

    def diag(self):
        rows = []
        for origin in range(1, self.N - 1):
            for name, hit in (("t_nu1", False), ("t_nu2", True)):   # the second predictor reuses the first one's fits
                rows.append({"predictor": name, "model": MODEL, "origin_idx": origin, "cache_hit": hit,
                             "fit_key": f"k{origin}", "converged": True, "residual_diag": 3e-5, "residual_joint": 4e-5})
        return pd.DataFrame(rows)

    def check(self, six, diag):
        return six.recalibration_problems(diag, MODEL, ["t_nu1", "t_nu2"], self.N)

    def test_passes(self, six):
        assert self.check(six, self.diag()) == []

    def test_an_origin_missing_for_one_predictor(self, six):
        d = self.diag()
        out = self.check(six, d[~((d["predictor"] == "t_nu2") & (d["origin_idx"] == 3))])
        assert any("t_nu2 has recalibration diagnostics for 3 origins, expected 4" in p for p in out)

    def test_every_available_row_accepted_is_not_enough(self, six):
        # all rows present say converged, but one origin is missing for both predictors
        d = self.diag()
        assert len(self.check(six, d[d["origin_idx"] != 2])) == 2

    def test_unaccepted_fit_and_residuals(self, six):
        d = self.diag()
        d.loc[0, "converged"] = False
        assert any("not accepted" in p for p in self.check(six, d))
        d = self.diag()
        d.loc[0, "residual_joint"] = 2e-4
        assert any("residual above" in p for p in self.check(six, d))
        d = self.diag()
        d.loc[0, "residual_diag"] = float("nan")
        assert any("residual above" in p for p in self.check(six, d))

    def test_a_reused_fit_must_be_one_that_was_run_and_accepted(self, six):
        d = self.diag()
        d.loc[(d["predictor"] == "t_nu2") & (d["origin_idx"] == 2), "fit_key"] = "unknown"
        assert any("reuses 1 fits" in p for p in self.check(six, d))
        d = self.diag()
        d.loc[(d["predictor"] == "t_nu1") & (d["origin_idx"] == 2), "converged"] = False   # the originating fit failed
        out = self.check(six, d)
        assert any("t_nu2 reuses 1 fits" in p for p in out) and any("t_nu1 has a fit that was not accepted" in p for p in out)


class TestRunRecordGate:
    TAG = "tskirt_fixed"

    def record(self, six, **changes):
        expected = six.FAMILIES["T-SKIRT"]["tags"][self.TAG]
        args = {**six.COMMON_ARGS, **expected, "models": [MODEL], "tag": f"six_{self.TAG}_{MODEL}", "kappa": [5.0]}
        return {"args": {**args, **changes}, "source_sha256": {"src/llm_kt/tskirt.py": "abc"}}

    def check(self, six, record):
        return six.run_record_problems(record, MODEL, self.TAG, six.FAMILIES["T-SKIRT"]["tags"][self.TAG])

    def test_the_frozen_arguments_pass(self, six):
        assert self.check(six, self.record(six)) == []

    @pytest.mark.parametrize("change", [
        {"tau": [4.0, 8.0]},            # a grid value missing
        {"tau_a": 0.5},                 # the learned-discrimination run under the fixed-discrimination tag
        {"recalibrate": False},
        {"nu": [0.5]},
        {"horizon": 5},
        {"blocks": ["train", "val"]},   # a development run that never scored the test block
        {"models": ["another-model"]},
        {"tag": "six_tskirt_fixed_another-model"},
        {"min_history": 1},
    ])
    def test_any_other_argument_is_reported(self, six, change):
        problems = self.check(six, self.record(six, **change))
        assert len(problems) == 1 and next(iter(change)) in problems[0]

    def test_missing_arguments_or_source_digests(self, six):
        assert len(self.check(six, {"source_sha256": {"f": "x"}})) > 1
        record = self.record(six)
        record["source_sha256"] = {}
        assert any("no source digests" in p for p in self.check(six, record))

    def test_every_frozen_tag_has_expected_arguments(self, six):
        for family in six.FAMILIES.values():
            for tag, expected in family["tags"].items():
                assert expected["predictors"], tag
        learned = six.FAMILIES["T-SKIRT, learned discrimination"]["tags"]
        assert learned["tskirt_learned_tau2"]["tau"] == [2.0] and learned["tskirt_learned_tau4"]["tau"] == [4.0]
        assert six.FAMILIES["DriftIRT"]["tags"]["driftx"]["drift_exact"] is True


class TestSourceIdentityGate:
    def test_one_source_state_per_procedure_passes(self, six):
        records = {"recalibration": {"a.json": {"source_sha256": {"f": "1"}}, "b.json": {"source_sha256": {"f": "1"}}},
                   "drift exact": {"c.json": {"source_sha256": {"f": "0"}}}}   # another day, another state: allowed
        assert six.source_identity_problems(records) == []

    def test_two_source_states_in_one_procedure(self, six):
        records = {"recalibration": {"a.json": {"source_sha256": {"f": "1"}}, "b.json": {"source_sha256": {"f": "1"}},
                                     "stale.json": {"source_sha256": {"f": "2"}}}}
        problems = six.source_identity_problems(records)
        assert len(problems) == 1 and "stale.json" in problems[0] and "2 different" in problems[0]

    def test_a_record_without_digests_differs_from_one_with(self, six):
        records = {"recalibration": {"a.json": {"source_sha256": {"f": "1"}}, "b.json": {}}}
        assert len(six.source_identity_problems(records)) == 1
