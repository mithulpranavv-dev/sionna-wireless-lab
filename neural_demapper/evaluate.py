import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.link import Link, iq_impair
from neural_demapper.model import NeuralDemapper


def main():
    torch.manual_seed(123)
    link = Link()
    model = NeuralDemapper(link.nb)
    model.load_state_dict(torch.load("results/neural_demapper.pt"))
    model.eval()

    ebno_points = list(range(0, 24, 2))
    curves = {"classical, ideal radio": [], "classical, IQ imbalance": [], "neural, IQ imbalance": []}

    with torch.no_grad():
        for ebno in ebno_points:
            err = {k: 0.0 for k in curves}
            total = 0
            for _ in range(6):
                bits, y, h, no = link.transmit(128, float(ebno))
                h_hat, ev = link.estimate_ls(y, no)
                x_hat, no_eff = link.equalize(y, h_hat, ev, no)
                e, n = link.bit_errors(link.classical_llr(x_hat, no_eff), bits)
                err["classical, ideal radio"] += e
                x_imp = iq_impair(x_hat)
                e, _ = link.bit_errors(link.classical_llr(x_imp, no_eff), bits)
                err["classical, IQ imbalance"] += e
                logits = model(x_imp, no_eff).reshape(bits.shape)
                e, _ = link.bit_errors(logits, bits)
                err["neural, IQ imbalance"] += e
                total += n
            for k in curves:
                curves[k].append(max(err[k] / total, 1e-6))
            print(ebno, {k: round(v[-1], 5) for k, v in curves.items()})

    os.makedirs("results", exist_ok=True)
    with open("results/neural_demapper.json", "w") as f:
        json.dump({"ebno_db": ebno_points, "ber": curves}, f, indent=2)

    plt.figure(figsize=(7, 4.5))
    styles = {"classical, ideal radio": "k--", "classical, IQ imbalance": "r-o", "neural, IQ imbalance": "g-s"}
    for k, v in curves.items():
        plt.semilogy(ebno_points, v, styles[k], label=k)
    plt.grid(True, which="both", alpha=0.3)
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Bit error rate")
    plt.title("16-QAM OFDM link, TDL-A channel: classical vs neural demapper")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/neural_demapper_ber.png", dpi=150)
    print("saved results/neural_demapper_ber.png")


if __name__ == "__main__":
    main()
