"""Independent checks of shape, axis semantics, formulas, and the usual CLI workflow."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from epic_inv import EPICInv, ModelConfig
from epic_inv.data import CaseDataset, prepare_case, roi_from_corners
from epic_inv.losses import LossConfig, loss_terms, wave_residual
from epic_inv.metrics import difference_heatmap, local_metrics
from epic_inv.model import AntennaAttention, coordinates
from prepare import COUNTS, paper_split


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(21)

    def test_coords_and_physical_antenna_axis(self):
        x = torch.arange(7.).view(1, 1, 1, 1, 7).expand(2, 4, 3, 5, 7)
        grid = coordinates(x)
        for k, length in enumerate((3, 5, 7)):
            index = [0, k, 0, 0, 0]
            index[k + 2] = slice(None)
            torch.testing.assert_close(grid[tuple(index)], torch.linspace(-1, 1, length))
        attention = AntennaAttention(3)
        with torch.no_grad():
            attention.conv.weight.copy_(torch.tensor([[[0., 1., 0.]]]))
        torch.testing.assert_close(attention(x), x * x.sigmoid())

    def test_topologies_and_skip_resolutions(self):
        for topology, expected in (("figure1", 4), ("section3.3", 3)):
            net = EPICInv(ModelConfig(topology=topology))
            stages, tokens = [], []
            for block in net.encoders:
                block.register_forward_hook(lambda _, args, out: stages.append(tuple(out.shape[1:])))
            net.bridge.register_forward_pre_hook(lambda _, args: tokens.append(tuple(args[0].shape)))
            x = torch.randn(1, 1, 35, 23, 17)
            prediction = net(x)
            self.assertEqual(prediction.shape, x.shape)
            self.assertEqual(len(net.decoders), expected)
            self.assertEqual(stages, [(3*c, 35//2**i, 23//2**i, 17//2**i)
                                      for i, c in enumerate(net.config.widths)])
            self.assertEqual(tokens, [(1, np.prod([n//2**expected for n in (35, 23, 17)]), 144)])
            prediction.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in net.parameters()))

    def test_damped_wave_polynomial_and_observation_gradient(self):
        coords = [torch.arange(n, dtype=torch.float64) * h
                  for n, h in zip((7, 8, 6), (0.25, 0.5, 2.0))]
        t, x, y = torch.meshgrid(*coords, indexing="ij")
        e = (3*t*t + 4*t + 5*x*x + 7*y*y)[None, None].requires_grad_()
        eps = torch.full_like(e, 8., requires_grad=True)
        cfg = LossConfig(sigma=0.5)
        r = wave_residual(eps, e, (0.25, 0.5, 2.), cfg)
        answer = 6 - 24 / 8 + 0.5 * (6*t + 4) / 8
        torch.testing.assert_close(r, answer[None, None, 1:-1, 1:-1, 1:-1])
        r.sum().backward()
        self.assertIsNone(e.grad)
        self.assertTrue(eps.grad[:, :, 1:-1, 1:-1, 1:-1].ne(0).all())
        self.assertEqual(eps.grad[:, :, 0].count_nonzero(), 0)

    def test_two_states_and_distinct_masks(self):
        rng = np.random.default_rng(13)
        arrays = rng.normal(size=(2, 1, 4, 4, 4)) + np.array([1., 81.])[:, None, None, None, None]
        pred = torch.tensor(arrays, requires_grad=True)
        field = torch.zeros_like(pred)
        roi = torch.zeros_like(pred, dtype=torch.bool)
        roi[..., :2, :, :] = True
        target = torch.full_like(pred, 5.)
        target[0, :, 2:, :, :] = 1
        target[1, :, 2:, :, :] = 81
        terms = loss_terms(pred, field, target, roi, [1, 81], (1, 1, 1), LossConfig(tau=2))
        expected_geo, expected_num = [], []
        for i, center in enumerate((1, 81)):
            p = 1 / (1 + ((arrays[i] - center) / 2)**2)
            m = roi[i].numpy()
            expected_geo.append(p[~m].sum() / (p.sum() + 1e-8)
                                + (1-p[m]).sum() / (m.sum() + 1e-8))
            expected_num.append(np.abs(arrays[i][~m] - center).mean())
        self.assertAlmostEqual(terms["geometry"].item(), np.mean(expected_geo), places=10)
        self.assertAlmostEqual(terms["numerical"].item(), np.mean(expected_num), places=10)
        self.assertEqual(terms["physics"].item(), 0)
        grad = torch.autograd.grad(terms["numerical"], pred)[0]
        self.assertEqual(grad[roi].count_nonzero(), 0)

    def test_local_windows_and_heatmap(self):
        shape = (49, 31, 7)
        roi = np.ones(shape, dtype=bool)
        target = np.full(shape, 3., dtype=np.float32)
        score = local_metrics(target + 2, target, roi)
        self.assertEqual(score["windows"], 8)
        self.assertEqual(score["LRMSE"], 2)
        self.assertAlmostEqual(score["LSSIM"], (30 + .64) / (34 + .64))
        self.assertEqual(local_metrics(target, target, roi)["LSSIM"], 1)
        roi[:] = False
        roi[5:8, 6:10, 3] = True
        with self.assertRaisesRegex(ValueError, "5%"):
            local_metrics(target, target, roi)
        error, origin = difference_heatmap(target+2, target, roi)
        np.testing.assert_equal(error, np.full((3, 4), 2))
        self.assertEqual(origin, (5, 6, 3))

    def test_stratified_independent_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / "all.csv"
            with catalog.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("path", "size", "state"))
                for (size, state), counts in COUNTS.items():
                    for i in range(sum(counts)):
                        path = root / f"{size}_{state}_{i}.npz"
                        path.touch()
                        writer.writerow((path.name, size, state))
            path = root / "split.csv"
            paper_split(catalog, 21, path)
            sets = [set(CaseDataset(path, s).paths) for s in ("train", "val", "test")]
            self.assertEqual([len(s) for s in sets], [120, 40, 40])
            self.assertEqual(len(set.union(*sets)), 200)
            for (size, state), counts in COUNTS.items():
                self.assertEqual(tuple(sum(p.stem.startswith(f"{size}_{state}_") for p in s)
                                       for s in sets), counts)

    def test_prepare_train_evaluate_predict(self):
        source = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(*args):
                return subprocess.run([sys.executable, *map(str, args)], cwd=source, check=True,
                                      env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
                                      capture_output=True, text=True).stdout

            shape = (33, 23, 17)
            corners = np.tile([[3, 2], [10, 2], [10, 12], [3, 12]], (17, 1, 1)).astype(float)
            corners[-1] = np.nan
            roi = roi_from_corners(corners, shape)
            self.assertEqual(roi.sum(), 8*11*16)
            rng = np.random.default_rng(42)
            for i, (split, state) in enumerate((("train", "dry"), ("val", "saturated"), ("test", "dry"))):
                field = rng.normal(size=shape).astype("f")
                raw = dict(field=field, direct_wave=field[:, 0, :], corners=corners,
                           base_layer=np.indices(shape)[0] > 16, spacing=np.array([.5, 1, 2]))
                case = prepare_case(raw, state, i)
                self.assertTrue((case["target"][roi] == (1 if state == "dry" else 81)).all())
                np.testing.assert_allclose(case["field"][:, 0], 0)
                np.testing.assert_allclose(abs(case["field"]).max(axis=(0, 1)), 1.)
                np.savez(root / "raw.npz", **raw)
                run("prepare.py", "case", root / "raw.npz", root / f"{split}.npz",
                    "--state", state, "--seed", i)
            manifest = root / "split.csv"
            manifest.write_text("path,split\ntrain.npz,train\nval.npz,val\ntest.npz,test\n")
            output = root / "fit"
            log = run("run.py", "train", manifest, output, "--epochs", 2, "--device", "cpu")
            self.assertIn("validation_gradient_norms", log)
            ckpt = output / "best.pt"
            metrics = json.loads(run("run.py", "evaluate", ckpt, manifest, "--device", "cpu",
                                     "--heatmaps", root / "maps"))
            np.save(root / "field.npy", case["field"])
            run("run.py", "predict", ckpt, root / "field.npy", root / "pred.npy", "--device", "cpu")
            pred = np.load(root / "pred.npy")
            self.assertEqual(pred.shape, shape)
            score = local_metrics(pred, case["target"], case["roi"])
            self.assertEqual(metrics["LRMSE"]["mean"], score["LRMSE"])
            self.assertEqual(metrics["LSSIM"]["mean"], score["LSSIM"])
            with np.load(next((root / "maps").glob("*.npz"))) as result:
                np.testing.assert_allclose(result["absolute_error"],
                                           difference_heatmap(pred, case["target"], case["roi"])[0])


if __name__ == "__main__":
    unittest.main()
