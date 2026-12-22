"""CPU smoke test of every training path."""

from main import arguments, run, dataset
from tempfile import TemporaryDirectory
from pathlib import Path
import torch

if __name__ == "__main__":
    torch.set_num_threads(2)
    for (
        mode
    ) in "full scratch no_ste no_dpm no_cag no_comm mappo mappo_dpm fcfs spt ga ddpg".split():
        c = arguments(
            ["--small", "--cross", "--mode", mode, "--device", "cpu", "--noise", "0.1"]
        )
        with TemporaryDirectory() as path:
            print(mode, run(c, dataset(c), Path(path), 42), flush=True)
