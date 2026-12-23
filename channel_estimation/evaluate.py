import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from channel_estimation.model import NeuralEstimator
from common.link import Link


def nmse_db(est, true):
    return 10 * torch.log10((est - true).abs().pow(2).mean() / true.abs().pow(2).mean()).item()


def main():
    torch.manual_seed(321)
    link = Link()
    model = NeuralEstimator()
    model.load_state_dict(torch.load("results/channel_estimator.pt"))
    model.eval()

    points = list(range(0, 26, 3))
    nmse = {"LS + linear interpolation": [], "neural refinement": []}
    ber = {"LS + linear interpolation": [], "neural refinement": [], "perfect channel knowledge": []}

    with torch.no_grad():
        for ebno in points:
            acc_ls, acc_nn = 0.0, 0.0
            errors = {k: 0.0 for k in ber}
            total = 0
            runs = 5
            for _ in range(runs):
                bits, y, h, no = link.transmit(128, float(ebno))
                h_ls, ev_ls = link.estimate_ls(y, no)
                h_nn = model(h_ls, no)
                acc_ls += nmse_db(h_ls, h)
                acc_nn += nmse_db(h_nn, h)
                ev_nn = torch.full_like(ev_ls, (h_nn - h).abs().pow(2).mean().item())
                for name, hh, ev in (
                    ("LS + linear interpolation", h_ls, ev_ls),
                    ("neural refinement", h_nn, ev_nn),
                    ("perfect channel knowledge", h, torch.zeros_like(ev_ls)),
                ):
                    x_hat, no_eff = link.equalize(y, hh, ev, no)
                    e, n = link.bit_errors(link.classical_llr(x_hat, no_eff), bits)
                    errors[name] += e
                total += n
            nmse["LS + linear interpolation"].append(acc_ls / runs)
            nmse["neural refinement"].append(acc_nn / runs)
            for k in ber:
                ber[k].append(max(errors[k] / total, 1e-6))
            print(ebno, {k: round(v[-1], 2) for k, v in nmse.items()}, {k: round(v[-1], 5) for k, v in ber.items()})

    os.makedirs("results", exist_ok=True)
    with open("results/channel_estimation.json", "w") as f:
        json.dump({"ebno_db": points, "nmse_db": nmse, "ber": ber}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, v in nmse.items():
        ax[0].plot(points, v, "-o", label=k)
    ax[0].set_xlabel("Eb/N0 (dB)")
    ax[0].set_ylabel("Channel estimation NMSE (dB)")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend()
    ax[0].set_title("Estimation error (lower is better)")
    for k, v in ber.items():
        ax[1].semilogy(points, v, "-s", label=k)
    ax[1].set_xlabel("Eb/N0 (dB)")
    ax[1].set_ylabel("Bit error rate")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend()
    ax[1].set_title("Effect on the link")
    plt.tight_layout()
    plt.savefig("results/channel_estimation.png", dpi=150)
    print("saved results/channel_estimation.png")


if __name__ == "__main__":
    main()
