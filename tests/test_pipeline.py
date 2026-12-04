"""Testes de sanidade do pipeline. Executar na raiz do projeto:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CLASSES, N_CLASSES  # noqa: E402
from src.data import (apply_permutation, augment_batch, image_hash, load_dataset, make_bundle,  # noqa: E402
                      pixel_permutation, shift_images, to_rgb)
from src.models import build_model, count_params  # noqa: E402
from src.train import TrainConfig, class_weight_tensor, train_run  # noqa: E402


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load_dataset(64)
        cls.b = make_bundle(64)

    def test_counts_and_labels(self):
        self.assertEqual(self.d["train_X"].shape, (240, 64, 64, 3))
        self.assertEqual(self.d["test_X"].shape, (60, 64, 64, 3))
        self.assertEqual(self.d["train_X"].dtype, np.uint8)
        for split in ("train", "test"):
            y, files = self.d[f"{split}_y"], self.d[f"{split}_files"]
            self.assertEqual(set(y.tolist()), set(range(N_CLASSES)))
            for yi, f in zip(y, files):
                self.assertTrue(f.startswith(CLASSES[yi] + "_"))

    def test_no_train_test_leakage(self):
        self.assertFalse(set(self.d["train_files"]) & set(self.d["test_files"]))
        h_train = {image_hash(x) for x in self.d["train_X"]}
        dup = [f for x, f in zip(self.d["test_X"], self.d["test_files"]) if image_hash(x) in h_train]
        self.assertEqual(dup, [], f"imagens de teste duplicadas no treino: {dup}")

    def test_split_is_disjoint_stratified(self):
        b = self.b
        self.assertFalse(set(b.files_train) & set(b.files_val))
        self.assertEqual(len(b.files_train) + len(b.files_val), 240)
        self.assertEqual(len(b.files_val), 48)
        tr = np.bincount(b.y_train.numpy(), minlength=N_CLASSES) / len(b.y_train)
        va = np.bincount(b.y_val.numpy(), minlength=N_CLASSES) / len(b.y_val)
        np.testing.assert_allclose(tr, va, atol=0.03)
        self.assertTrue((np.bincount(b.y_val.numpy(), minlength=N_CLASSES) > 0).all())

    def test_split_is_reproducible(self):
        self.assertEqual(make_bundle(64).files_val, self.b.files_val)

    def test_train_fraction_keeps_val_and_test(self):
        small = make_bundle(64, train_fraction=0.25, fraction_seed=0)
        self.assertEqual(small.files_val, self.b.files_val)
        self.assertEqual(small.files_test, self.b.files_test)
        self.assertTrue(set(small.files_train) < set(self.b.files_train))
        self.assertEqual(len(small.files_train), 48)

    def test_normalization_uses_train_stats(self):
        z = self.b.normalize(self.b.x_train)
        np.testing.assert_allclose(z.mean(dim=(0, 2, 3)).numpy(), 0, atol=1e-4)
        np.testing.assert_allclose(z.std(dim=(0, 2, 3)).numpy(), 1, atol=1e-3)
        self.assertEqual(self.b.x_train.shape[1:], (3, 64, 64))
        self.assertTrue(0.0 <= float(self.b.x_train.min()) and float(self.b.x_train.max()) <= 1.0)

    def test_rgba_transparent_becomes_white(self):
        im = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        self.assertEqual(np.asarray(to_rgb(im)).tolist(), [[[255, 255, 255]] * 4] * 4)

    def test_class_weights(self):
        w = class_weight_tensor(self.b.y_train)
        counts = torch.bincount(self.b.y_train, minlength=N_CLASSES).float()
        self.assertAlmostEqual(float((w * counts).sum()), len(self.b.y_train), places=3)
        self.assertEqual(int(w.argmax()), CLASSES.index("mixed"))


class TestTransforms(unittest.TestCase):
    def test_augment_shape_range_determinism(self):
        x = torch.rand(8, 3, 64, 64)
        a1 = augment_batch(x, torch.Generator().manual_seed(0))
        a2 = augment_batch(x, torch.Generator().manual_seed(0))
        self.assertEqual(a1.shape, x.shape)
        self.assertTrue(torch.equal(a1, a2))
        self.assertTrue(0.0 <= float(a1.min()) and float(a1.max()) <= 1.0)

    def test_shift_images(self):
        x = torch.rand(2, 3, 16, 16)
        s = shift_images(x, 3, 0)
        self.assertTrue(torch.equal(s[..., 3:], x[..., :-3]))
        s = shift_images(x, 0, -2)
        self.assertTrue(torch.equal(s[..., :-2, :], x[..., 2:, :]))
        self.assertTrue(torch.equal(shift_images(x, 0, 0), x))

    def test_permutation_is_bijection(self):
        perm = pixel_permutation(8, seed=1)
        self.assertEqual(sorted(perm.tolist()), list(range(64)))
        x = torch.rand(2, 3, 8, 8)
        xp = apply_permutation(x, perm)
        inv = torch.argsort(perm)
        self.assertTrue(torch.equal(apply_permutation(xp, inv), x))
        # Os 3 canais de um pixel continuam juntos.
        self.assertTrue(torch.equal(xp[:, :, 0, 0], x.reshape(2, 3, -1)[:, :, perm[0]]))


class TestModels(unittest.TestCase):
    def test_output_shapes_and_param_scaling(self):
        cnn_params = set()
        for size in (32, 64, 96):
            x = torch.rand(4, 3, size, size)
            mlp = build_model("mlp", size, N_CLASSES, hidden=(512, 256)).eval()
            cnn = build_model("cnn", size, N_CLASSES, filters=(32, 64, 128)).eval()
            self.assertEqual(mlp(x).shape, (4, N_CLASSES))
            self.assertEqual(cnn(x).shape, (4, N_CLASSES))
            d = 3 * size * size
            # Linear(d,512)+BN(512)+Linear(512,256)+BN(256)+Linear(256,4)
            expected = (d * 512 + 512) + 2 * 512 + (512 * 256 + 256) + 2 * 256 + (256 * 4 + 4)
            self.assertEqual(count_params(mlp), expected)
            cnn_params.add(count_params(cnn))
        self.assertEqual(len(cnn_params), 1, "parâmetros da CNN não devem depender da resolução")

    def test_linear_mlp(self):
        m = build_model("mlp", 32, N_CLASSES, hidden=())
        self.assertEqual(count_params(m), 3 * 32 * 32 * N_CLASSES + N_CLASSES)

    def test_can_overfit_tiny_subset(self):
        """Sanidade do fluxo de gradiente: memorizar 16 imagens."""
        b = make_bundle(32)
        x, y = b.normalize(b.x_train[:16]), b.y_train[:16]
        for kind in ("mlp", "cnn"):
            torch.manual_seed(0)
            m = build_model(kind, 32, N_CLASSES, dropout=0.0)
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            for _ in range(150):
                m.train()
                loss = torch.nn.functional.cross_entropy(m(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            acc = float((m(x).argmax(1) == y).float().mean())
            self.assertEqual(acc, 1.0, f"{kind} não memorizou 16 imagens (acc={acc})")


class TestTraining(unittest.TestCase):
    def test_config_key(self):
        a = TrainConfig(model="mlp")
        self.assertEqual(a.key(), TrainConfig(model="mlp").key())
        self.assertNotEqual(a.key(), replace(a, seed=1).key())
        self.assertEqual(a.key(), replace(a, filters=(8,)).key(), "campo irrelevante à MLP mudou a chave")
        self.assertEqual(a.key(), replace(a, lr=1e-3).key(), "lr explícito igual ao padrão mudou a chave")

    def test_train_run_smoke(self):
        b = make_bundle(32)
        for kind in ("mlp", "cnn"):
            for perm in (False, True):
                cfg = TrainConfig(model=kind, img_size=32, epochs=2, permute_pixels=perm)
                r = train_run(cfg, b)
                self.assertEqual(len(r["history"]["val_loss"]), 2)
                self.assertIn(r["best_epoch"], (1, 2))
                self.assertEqual(r["history"]["val_loss"][r["best_epoch"] - 1], min(r["history"]["val_loss"]))
                self.assertEqual(len(r["test"]["y_pred"]), 60)
                self.assertAlmostEqual(r["val"]["loss"], min(r["history"]["val_loss"]), places=4)
                self.assertEqual(set(r["shift_acc"]), {"0.00", "0.05", "0.10", "0.15", "0.20", "0.25"})

    def test_train_run_is_deterministic(self):
        b = make_bundle(32)
        cfg = TrainConfig(model="cnn", img_size=32, epochs=2, filters=(8, 16))
        r1, r2 = train_run(cfg, b), train_run(cfg, b)
        self.assertEqual(r1["history"]["val_loss"], r2["history"]["val_loss"])
        self.assertEqual(r1["test"]["y_pred"], r2["test"]["y_pred"])


if __name__ == "__main__":
    unittest.main()
