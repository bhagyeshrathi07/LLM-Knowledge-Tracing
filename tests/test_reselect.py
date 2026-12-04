import importlib.util
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_reselect():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("reselect", REPO_ROOT / "scripts" / "reselect.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(name, losses):
    """One slice per target 30..59 for a predictor, log-loss given per target by `losses(t)`."""
    return [{"predictor": name, "model": "olmo2-7b", "origin_idx": t - 1, "target_idx": t, "skill": "s",
             "n": 10, "log_loss": losses(t), "brier": 0.2, "accuracy": 0.6, "auc": 0.7} for t in range(30, 60)]


class TestReselect:
    def test_window_uses_only_its_targets(self):
        mod = load_reselect()
        # "late" is better only after the cutoff; the window must not see that
        df = pd.DataFrame(rows("early", lambda t: 0.3 if t <= 54 else 0.9) + rows("late", lambda t: 0.5 if t <= 54 else 0.1))
        t = mod.window_table(df, 36, 54)
        assert t.iloc[0]["predictor"] == "early" and set(t["n"]) == {19 * 10}
        assert mod.window_table(df, 56, 59).iloc[0]["predictor"] == "late"

    def test_tie_keeps_the_current_setting(self):
        mod = load_reselect()
        t = pd.DataFrame({"predictor": ["a", "b", "c"], "log_loss": [0.3, 0.3, 0.4]})
        assert mod.choose(t, "b") == "b"
        assert mod.choose(t, "c") == "a"

    def test_edges_count_only_scale_parameters(self):
        mod = load_reselect()
        grid = [f"drift_irt_qt{q}_qd0.01_pv{p}_fv{f}_zres" for q in (0.01, 0.05) for p in (0.5, 1) for f in (0, 1)]
        assert mod.edges("drift_irt_qt0.01_qd0.01_pv0.5_fv0_zres", grid) == "qt at lower edge (0.01); pv at lower edge (0.5)"
        wider = grid + ["drift_irt_qt0.002_qd0.01_pv0.25_fv0_zres"]
        assert mod.edges("drift_irt_qt0.01_qd0.01_pv0.5_fv0_zres", wider) == ""
        assert mod.numbers("bkt_k0.3_r0.9_fluid_lo-2_hi1") == {"k": 0.3, "r": 0.9, "lo": -2.0, "hi": 1.0}
        assert mod.numbers("tskirt_nu1_checkpoint_idx_recal_tau2_taua0.5") == {"nu": 1.0, "tau": 2.0, "taua": 0.5}
