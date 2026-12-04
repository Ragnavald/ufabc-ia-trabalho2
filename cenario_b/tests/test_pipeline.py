"""Testes de sanidade do pipeline do Cenário B. Executar dentro de cenario_b/:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import baseline_predictions  # noqa: E402
from src.config import FEATURES, RAW_CSV, SPLITS, TASKS, TEST_START, TRAIN_START, VAL_START  # noqa: E402
from src.data import build_dataset, load_dataset, make_bundle, origin_indices, realized_vol  # noqa: E402
from src.models import MLP, build_model, count_params  # noqa: E402
from src.train import TrainConfig, lag_saliency, train_run  # noqa: E402


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()

    def test_dates_and_splits(self):
        d = self.df["date"]
        self.assertTrue(d.is_monotonic_increasing and not d.duplicated().any())
        order = {"historico": 0, "treino": 1, "validacao": 2, "teste": 3}
        codes = self.df["divisao"].map(order).to_numpy()
        self.assertTrue((np.diff(codes) >= 0).all(), "divisões fora da ordem cronológica")
        first = self.df.groupby("divisao")["date"].min()
        self.assertGreaterEqual(first["treino"], TRAIN_START)
        self.assertGreaterEqual(first["validacao"], VAL_START)
        self.assertGreaterEqual(first["teste"], TEST_START)
        self.assertTrue(np.isfinite(self.df[list(FEATURES)].to_numpy()).all())

    def test_features_from_prices(self):
        c = self.df["close"].to_numpy()
        np.testing.assert_allclose(self.df["ret"].to_numpy()[1:], 100 * np.log(c[1:] / c[:-1]), atol=1e-4)
        amp = 100 * np.log(self.df["high"] / self.df["low"]).to_numpy()
        np.testing.assert_allclose(self.df["log_amp"], np.log(np.maximum(amp, 0.01)), atol=1e-4)

    def test_targets_use_only_future(self):
        r = self.df["ret"].to_numpy()
        rng = np.random.default_rng(0)
        for t in rng.integers(0, len(r) - 6, size=50):
            self.assertAlmostEqual(self.df["alvo_vol5"].iloc[t], np.log(realized_vol(r, t + 1, t + 6)), places=4)
            self.assertAlmostEqual(self.df["alvo_ret1"].iloc[t], r[t + 1], places=4)
        self.assertTrue(self.df["alvo_vol5"].iloc[-5:].isna().all())

    def test_rebuild_from_raw(self):
        rebuilt = build_dataset(pd.read_csv(RAW_CSV, dtype={"date": str}))
        self.assertEqual(len(rebuilt), len(self.df))
        cols = ["ret", "log_amp", "alvo_vol5", "alvo_ret1"]
        np.testing.assert_allclose(rebuilt[cols].to_numpy(), self.df[cols].to_numpy(), atol=1e-5)


class TestBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()
        cls.b = make_bundle("vol", 60)

    def test_shapes(self):
        for s in SPLITS:
            self.assertEqual(tuple(self.b.x[s].shape[1:]), (60, 2))
            self.assertEqual(len(self.b.x[s]), len(self.b.y[s]))
        self.assertGreater(len(self.b.idx["treino"]), 4000)

    def test_window_alignment_no_future(self):
        feats = self.df[list(FEATURES)].to_numpy()
        z = (feats - self.b.feat_mean) / self.b.feat_std
        for s in SPLITS:
            for i in (0, len(self.b.idx[s]) // 2, -1):
                t = self.b.idx[s][i]
                np.testing.assert_allclose(self.b.x[s][i].numpy(), z[t - 59:t + 1], atol=1e-5)

    def test_purge_between_splits(self):
        dates = self.df["date"].to_numpy()
        for task, spec in TASKS.items():
            idx = origin_indices(self.df, 60, spec["horizon"])
            last_train_target = dates[idx["treino"][-1] + spec["horizon"]]
            last_val_target = dates[idx["validacao"][-1] + spec["horizon"]]
            self.assertLess(last_train_target, VAL_START)
            self.assertLess(last_val_target, TEST_START)
            self.assertGreaterEqual(dates[idx["validacao"][0]], VAL_START)

    def test_same_samples_for_all_windows(self):
        b5, b250 = make_bundle("vol", 5), make_bundle("vol", 250)
        for s in SPLITS:
            np.testing.assert_array_equal(b5.idx[s], b250.idx[s])

    def test_standardization_uses_train_only(self):
        train_rows = (self.df["divisao"] == "treino").to_numpy()
        z = (self.df[list(FEATURES)].to_numpy()[train_rows] - self.b.feat_mean) / self.b.feat_std
        np.testing.assert_allclose(z.mean(0), 0, atol=1e-8)
        np.testing.assert_allclose(z.std(0), 1, atol=1e-8)
        self.assertAlmostEqual(float(self.b.y["treino"].mean()), 0.0, places=4)
        np.testing.assert_allclose(self.b.inverse(self.b.y["teste"]), self.b.y_raw["teste"], atol=1e-4)

    def test_permutation(self):
        bp = make_bundle("vol", 60, permute_steps=True)
        np.testing.assert_array_equal(bp.x["teste"].numpy(), self.b.x["teste"][:, bp.perm].numpy())
        self.assertFalse(np.array_equal(bp.perm, np.arange(60)))

    def test_naive_forecasts(self):
        r = self.df["ret"].to_numpy()
        t = self.b.idx["teste"][10]
        self.assertAlmostEqual(self.b.naive_raw["teste"][10], np.log(realized_vol(r, t - 4, t + 1)), places=8)
        br = make_bundle("ret", 20)
        self.assertTrue((br.naive_raw["teste"] == 0).all())
        np.testing.assert_allclose(100 * np.log(br.close_next["teste"] / br.close["teste"]), br.y_raw["teste"],
                                   atol=1e-3)


class TestModels(unittest.TestCase):
    def test_output_shapes(self):
        x = torch.randn(7, 60, 2)
        for kind, cell in (("mlp", "lstm"), ("rnn", "rnn"), ("rnn", "lstm"), ("rnn", "gru")):
            self.assertEqual(tuple(build_model(kind, 60, 2, cell=cell)(x).shape), (7,))
        self.assertEqual(tuple(build_model("rnn", 60, 2, rnn_layers=2)(x).shape), (7,))

    def test_param_scaling_with_window(self):
        rnn = [count_params(build_model("rnn", w, 2)) for w in (5, 60, 250)]
        self.assertEqual(len(set(rnn)), 1, "parâmetros da RNN não podem depender de L")
        mlp = [count_params(build_model("mlp", w, 2, hidden=(128, 64))) for w in (5, 60, 250)]
        self.assertEqual(mlp[1] - mlp[0], 55 * 2 * 128)  # só a 1ª camada cresce: (ΔL * F) * 128
        self.assertEqual(count_params(build_model("rnn", 60, 2)), 4 * 64 * (2 + 64 + 2) + 65)

    def test_mlp_is_blind_to_step_order(self):
        """Permutar os passos equivale a permutar colunas da 1ª camada: a MLP não tem noção de ordem."""
        torch.manual_seed(0)
        m = MLP(10, 2, (16,), dropout=0.0).eval()
        perm = torch.randperm(10)
        m2 = MLP(10, 2, (16,), dropout=0.0).eval()
        m2.load_state_dict(m.state_dict())
        with torch.no_grad():
            w = m.net[1].weight.view(16, 10, 2)  # colunas na ordem (passo, atributo) do Flatten
            m2.net[1].weight.copy_(w[:, perm, :].reshape(16, 20))
        x = torch.randn(5, 10, 2)
        torch.testing.assert_close(m(x), m2(x[:, perm]))

    def test_rnn_is_order_sensitive(self):
        torch.manual_seed(0)
        m = build_model("rnn", 10, 2, dropout=0.0).eval()
        x = torch.randn(5, 10, 2)
        self.assertFalse(torch.allclose(m(x), m(x.flip(1))))


class _LastStep(nn.Module):
    def __init__(self, pos: int):
        super().__init__()
        self.pos = pos

    def forward(self, x):
        return 3.0 * x[:, self.pos, 0]


class TestTraining(unittest.TestCase):
    def test_config_key(self):
        a = TrainConfig(model="mlp")
        self.assertEqual(a.key(), replace(a, cell="gru", rnn_hidden=8).key())  # campos irrelevantes
        self.assertNotEqual(a.key(), replace(a, window=20).key())
        self.assertNotEqual(a.key(), replace(a, seed=1).key())
        self.assertEqual(TrainConfig(optimizer="sgd").canonical()["lr"], 1e-2)

    def test_saliency_lags(self):
        b = make_bundle("vol", 20)
        sal = lag_saliency(_LastStep(19), b)
        self.assertEqual(len(sal), 20)
        self.assertAlmostEqual(sal[0], 3.0, places=5)
        self.assertAlmostEqual(sum(sal[1:]), 0.0, places=6)
        bp = make_bundle("vol", 20, permute_steps=True)
        pos = int(np.where(bp.perm == 19)[0][0])  # onde o pregão mais recente foi parar
        self.assertAlmostEqual(lag_saliency(_LastStep(pos), bp)[0], 3.0, places=5)

    def test_smoke_train(self):
        for model, task in (("mlp", "vol"), ("rnn", "vol"), ("rnn", "ret"), ("mlp", "ret")):
            cfg = TrainConfig(model=model, task=task, window=20, epochs=2, rnn_hidden=8, hidden=(16,))
            b = make_bundle(task, 20)
            res = train_run(cfg, b)
            json.dumps(res)
            self.assertEqual(len(res["history"]["val_loss"]), 2)
            self.assertEqual(len(res["test_pred"]), len(b.idx["teste"]))
            self.assertEqual(len(res["saliency"]), 20)
            self.assertTrue(np.isfinite([res["test"]["mse"], res["test"]["mae"]]).all())
            # O modelo restaurado é o da melhor época de validação.
            self.assertAlmostEqual(res["val"]["mse"] / b.y_std ** 2, min(res["history"]["val_loss"]), places=4)
            if task == "ret":
                self.assertIn("dir_acc", res["test"])

    def test_baselines(self):
        b = make_bundle("vol", 60)
        preds = baseline_predictions(b, splits=("treino", "teste"))
        y = b.y_raw["treino"]
        mse = {k: float(np.mean((p["treino"] - y) ** 2)) for k, p in preds.items()}
        self.assertLess(mse["HAR-RV (linear)"], mse["Média do treino"])
        self.assertLessEqual(mse["HAR-RV + amplitude (linear)"], mse["HAR-RV (linear)"] + 1e-12)
        np.testing.assert_allclose(preds["Persistência (vol. últimos 5 pregões)"]["teste"], b.naive_raw["teste"])


if __name__ == "__main__":
    unittest.main()
