# Sionna wireless lab


## Dashboard

![Neural demapper](docs/dashboard-neural-demapper.png)
![Channel estimation](docs/dashboard-channel-estimation.png)
![Tower placement](docs/dashboard-tower-placement.png)

Three small projects on 5G/6G radio links and network planning, built with [NVIDIA Sionna](https://github.com/NVlabs/sionna) 2.x (PyTorch). They run on a normal laptop CPU, with no GPU and no radio hardware.

| Project | Question | Result |
|---|---|---|
| Neural demapper | Can a small network undo a radio impairment that a classical receiver ignores? | With I/Q imbalance, the classical demapper's error rate is about 7x higher at 22 dB. The neural demapper matches an ideal radio. |
| Channel estimation | Can a CNN clean up a least-squares channel estimate? | About 7 to 9 dB lower estimation error, and a bit error rate close to perfect channel knowledge. |
| Tower placement | Which sites should get base stations to cover the most area? | Ray-traced coverage on the Munich scene, with exhaustive search, greedy, and a QUBO solved by simulated annealing. |

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Neural demapper (about 4 minutes of training on a laptop):

```
python neural_demapper/train.py --steps 3000
python neural_demapper/evaluate.py
```

Channel estimation (about 2 minutes of training):

```
python channel_estimation/train.py --steps 2500
python channel_estimation/evaluate.py
```

Tower placement (about 30 seconds of ray tracing, then a few seconds of search):

```
python tower_placement/radio_maps.py
python tower_placement/optimize.py --k 3 --threshold -70
python tower_placement/sweep.py
```

Dashboard that shows all three:

```
streamlit run app.py
```

Run the commands from the repository root. Results are written to `results/`.

## How it works

**Link.** `common/link.py` builds one OFDM link: 14 symbols by 64 subcarriers, 16-QAM, a 3GPP TDL-A fading channel at 3.5 GHz, pilots on two symbols, least-squares channel estimation with linear interpolation, and an LMMSE equaliser. Every project reuses it.

**Neural demapper.** After equalisation, a three-layer network takes the real part, imaginary part and noise level of each symbol and outputs four soft bits. It is trained with binary cross-entropy. The impairment is a receiver I/Q imbalance model (25% gain mismatch, 10 degree phase error) applied after equalisation, which is a simplification of where it happens in real hardware. The comparison is against Sionna's classical soft demapper, which assumes plain Gaussian noise.

**Channel estimation.** A four-layer CNN takes the least-squares estimate as a real and imaginary image plus the noise level, and learns a correction. It is trained to minimise the error against the true channel. The baseline is least squares with linear interpolation, which is simple. A stronger classical baseline such as an LMMSE estimator would narrow the gap, so treat the numbers as a comparison with the simple baseline.

**Tower placement.** `radio_maps.py` places a transmitter at each of 16 candidate sites on a 30 m mast (23 dBm, 3.5 GHz) in the Munich scene, and Sionna's ray tracer computes the received signal on a 5 m grid. A map cell counts as covered when the strongest signal is above a threshold. Choosing k sites to cover the most cells is then solved three ways:

- exhaustive search over every combination (the true best answer for 16 sites),
- a greedy method that keeps adding the site that covers the most new cells,
- a QUBO that uses each site's coverage and the pairwise overlap, solved by simulated annealing.

The QUBO only approximates coverage up to pairs of sites, so it does not always find the best answer. Across the 12 settings in `results/tower_sweep.json` (k from 2 to 5, thresholds of -80, -70 and -60 dBm), it reached the best possible coverage 7 times and greedy reached it 5 times. Neither is always best.

**Limits.** Coverage uses signal strength only, with no interference between sites, no traffic and no cost. The neural models are trained on simulated data from one channel model, and they have not been tested on real measurements.

## Next steps

- Replace the demapper network with a full neural receiver (the Sionna documentation has a tutorial).
- Compare the CNN against an LMMSE channel estimator.
- Solve the placement QUBO on a quantum simulator with QAOA in Qiskit.
- Add interference and a per-site cost to the placement objective.
