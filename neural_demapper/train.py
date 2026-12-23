import argparse
import os
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.link import Link, iq_impair
from neural_demapper.model import NeuralDemapper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    link = Link()
    model = NeuralDemapper(link.nb)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    loss_fn = nn.BCEWithLogitsLoss()
    start = time.time()

    for step in range(1, args.steps + 1):
        ebno = float(torch.empty(1).uniform_(2.0, 22.0))
        bits, y, h, no = link.transmit(args.batch, ebno)
        h_hat, err = link.estimate_ls(y, no)
        x_hat, no_eff = link.equalize(y, h_hat, err, no)
        x_hat = iq_impair(x_hat)
        logits = model(x_hat, no_eff)
        target = bits.reshape(args.batch, 1, 1, link.num_data, link.nb)
        loss = loss_fn(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  {time.time() - start:5.0f}s")

    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/neural_demapper.pt")
    print("saved results/neural_demapper.pt")


if __name__ == "__main__":
    main()
