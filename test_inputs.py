import json, unittest, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from prepare import cross, ocel
from main import arguments, dataset
from train import rollout


class Inputs(unittest.TestCase):
    def test_cross(self):
        with tempfile.TemporaryDirectory() as tmp:
            t, p = Path(tmp) / "t.csv", Path(tmp) / "p.csv"
            t.write_text("episode,truck,arrival,zone,role\n1,a,0,2,0\n")
            p.write_text(
                "episode,truck,cargo,due,destination\n1,a,A,40,2\n1,a,B,10,3\n"
            )
            _, j = next(cross(SimpleNamespace(source=t, pallets=p, minutes=2)))
            self.assertEqual((j.service, j.destination, j.due), (4, 3, 10))

    def test_ocel(self):
        events = [
            dict(
                type=k,
                time=f"2023-01-01T00:{m}:00Z",
                relationships=[dict(objectId="v")],
            )
            for k, m in zip("ASE", ["00", "10", "25"])
        ]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.json"
            f.write_text(
                json.dumps(dict(objects=[dict(type="Truck", id="v")], events=events))
            )
            _, j = next(
                ocel(
                    SimpleNamespace(
                        source=f, truck="Truck", arrive="A", start="S", end="E", n=12
                    )
                )
            )
            self.assertEqual(j.service, 15)

    def test_batch(self):
        c = arguments(["--csv", "example.csv", "--mode", "fcfs", "--device", "cpu"])
        ep = dataset(c)[2][0]
        r = rollout(c, None, ep, np.random.default_rng(0), batch=True)
        self.assertEqual(r["unfinished"], 0)
        self.assertGreater(r["MS"], 60)
