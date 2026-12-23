import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tower_placement"))
from placement import anneal, brute_force, build_qubo, coverage_matrix, covered_fraction, greedy

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

st.set_page_config(page_title="Sionna wireless lab", layout="wide")
st.title("Sionna wireless lab")
st.write("Three small projects on 5G/6G radio links and network planning, built with NVIDIA Sionna and PyTorch.")

tab1, tab2, tab3 = st.tabs(["Neural demapper", "Channel estimation", "Tower placement"])


def show(name, caption):
    path = os.path.join(RES, name)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Run the project first to create results/{name}.")


with tab1:
    st.subheader("A neural network that reads symbols a classical receiver gets wrong")
    st.write(
        "16-QAM over an OFDM link with a TDL-A fading channel. The receiver has an I/Q imbalance, "
        "which the classical demapper does not model. A small neural demapper learns the distortion from data."
    )
    show("neural_demapper_ber.png", "Bit error rate against Eb/N0")

with tab2:
    st.subheader("Cleaning up the channel estimate with a small CNN")
    st.write("A convolutional network refines the least-squares channel estimate. The right plot shows how the estimate changes the bit error rate.")
    show("channel_estimation.png", "Estimation error and its effect on the link")

with tab3:
    st.subheader("Where should the base stations go?")
    st.write(
        "Radio coverage comes from Sionna ray tracing on the built-in Munich scene (3.5 GHz, 23 dBm, 30 m masts). "
        "Pick how many sites to build and how strong the signal must be, and compare three ways of choosing them."
    )
    maps_path = os.path.join(RES, "radio_maps.npz")
    if not os.path.exists(maps_path):
        st.info("Run tower_placement/radio_maps.py first.")
    else:
        data = np.load(maps_path)
        rss, sites, centers = data["rss_dbm"], data["sites"], data["centers"]
        c1, c2 = st.columns(2)
        k = c1.slider("Number of sites to build", 2, 5, 3)
        thr = c2.select_slider("Minimum signal level (dBm)", options=[-80, -70, -60], value=-70)
        cov = coverage_matrix(rss, float(thr))

        @st.cache_data(show_spinner="Searching...")
        def solve(k, thr):
            cv = coverage_matrix(rss, float(thr))
            return {
                "Exhaustive search": brute_force(cv, k),
                "Greedy": greedy(cv, k),
                "QUBO + simulated annealing": anneal(build_qubo(cv, k), k, restarts=15, sweeps=200),
            }

        picks = solve(k, thr)
        cols = st.columns(3)
        ny, nx = rss.shape[1], rss.shape[2]
        extent = [centers[:, :, 0].min(), centers[:, :, 0].max(), centers[:, :, 1].min(), centers[:, :, 1].max()]
        for col, (name, sel) in zip(cols, picks.items()):
            frac = covered_fraction(cov, sel)
            fig, ax = plt.subplots(figsize=(4.2, 4.2))
            ax.imshow(cov[sel].any(axis=0).reshape(ny, nx), origin="lower", extent=extent, cmap="Greens", vmin=0, vmax=1.4)
            ax.scatter(sites[:, 0], sites[:, 1], s=10, c="lightgray", edgecolors="gray")
            ax.scatter(sites[sel, 0], sites[sel, 1], s=80, c="red", marker="^", edgecolors="black")
            ax.set_title(f"{name}\n{100 * frac:.1f}% covered", fontsize=10)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            col.pyplot(fig)
            plt.close(fig)
        st.caption(
            "Coverage means the strongest signal in a map cell is above the chosen level. "
            "The QUBO is a second-order approximation of the true coverage, so it does not always find the best answer."
        )
        sweep = os.path.join(RES, "tower_sweep.json")
        if os.path.exists(sweep):
            with open(sweep) as f:
                rows = json.load(f)
            st.dataframe(
                [
                    {
                        "threshold (dBm)": r["threshold_dbm"],
                        "sites": r["k"],
                        "exhaustive %": round(100 * r["exhaustive"], 1),
                        "greedy %": round(100 * r["greedy"], 1),
                        "QUBO+SA %": round(100 * r["qubo_sa"], 1),
                    }
                    for r in rows
                ],
                use_container_width=True,
            )
