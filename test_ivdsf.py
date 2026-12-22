import unittest
import numpy as np
import torch
from main import arguments, dataset
from data import Truck, peak
from park import Park
from train import gae, labels, rollout
from model import IVDSF, windows, conflict


class Checks(unittest.TestCase):
    def setUp(self):
        self.c = arguments(["--small", "--device", "cpu"])
        torch.set_num_threads(2)

    def test_split(self):
        parts = dataset(self.c)
        self.assertEqual(list(map(len, parts)), [7, 1, 2])
        self.assertEqual([k for part in parts for k, _ in part], list(range(10)))

    def test_conflict(self):
        p = Park(self.c, 1, [Truck(0, 6, 0), Truck(0, 6, 0, priority=1)])
        p.step([1, 1], [1] * 4)
        self.assertEqual(p.conflicts, 1)
        self.assertIn(1, p.res)
        self.assertFalse(p.observe()["vm"][:, 1].any())

    def test_generation(self):
        ids = torch.tensor([[1]] * 7 + [[2]])
        self.assertEqual(windows(torch.ones(8, 1, 1), ids).sum(), 1)

    def test_graph(self):
        near = torch.ones(1, 4, 4, dtype=torch.bool)
        near[0, 0, 2] = near[0, 2, 0] = False
        a = conflict(torch.tensor([[0, 1, 0, -1]]), near)
        self.assertEqual(a[0, 0].tolist(), [True, True, False, False])

    def test_labels(self):
        y = labels(Park(self.c, 0, [Truck(0, 10, 1), Truck(5, 10, 2)]))
        self.assertEqual(y[0, 2, 0], 1)
        self.assertEqual(y.sum(), 1)

    def test_advantage(self):
        a, _ = gae([1, 2], torch.zeros(2))
        self.assertAlmostEqual(float(a[0]), 1 + 0.99 * 0.95 * 2, places=5)

    def test_peak(self):
        jobs = [Truck(0, 10, 1)] + [Truck(i + 100, 10, 1) for i in range(60)]
        self.assertEqual(peak(jobs)[-1].arrival, 59)

    def test_full_size_causal(self):
        c = arguments(["--device", "cpu", "--steps", "16", "--csv", "fixture.csv"])
        net = IVDSF(c)
        jobs = [Truck(0, 10, 0), Truck(25, 10, 1)]
        _, b, _, _ = rollout(c, net, (0, jobs), np.random.default_rng(0), "pre")
        v, d, val, pred = net(b)
        self.assertEqual(pred.shape, (16, 12, 5))
        self.assertTrue((v.probs[~b["vm"][14:]] == 0).all())
        (v.logits[0, 0, 0] + val.mean() + pred.mean()).backward()
        self.assertGreater(net.intent[0].weight.grad.abs().sum(), 0)
        b["x"][19:] += 10
        with torch.no_grad():
            v2, _, _, p2 = net(b)
            torch.testing.assert_close(pred[:5], p2[:5])
            torch.testing.assert_close(v.probs[:5], v2.probs[:5])


if __name__ == "__main__":
    unittest.main()
