import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from channel_estimation.model import NeuralEstimator
from common.link import Link


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    link = Link()
    model = NeuralEstimator()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    start = time.time()

    for step in range(1, args.steps + 1):
        ebno = float(torch.empty(1).uniform_(0.0, 24.0))
        bits, y, h, no = link.transmit(args.batch, ebno)
        h_ls, err = link.estimate_ls(y, no)
        h_nn = model(h_ls, no)
        loss = (h_nn - h).abs().pow(2).mean() / h.abs().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  nmse {10 * torch.log10(loss).item():6.2f} dB  {time.time() - start:5.0f}s")

    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/channel_estimator.pt")
    print("saved results/channel_estimator.pt")


if __name__ == "__main__":
    main()
