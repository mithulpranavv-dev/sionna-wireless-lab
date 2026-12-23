import os
import time

import numpy as np
import sionna.rt as rt

FREQUENCY = 3.5e9
TX_POWER_DBM = 23.0
HEIGHT = 30.0
GRID = 4
SPAN = 200.0
AREA = 500.0
CELL = 5.0


def candidate_sites():
    axis = np.linspace(-SPAN, SPAN, GRID)
    return np.array([[x, y, HEIGHT] for y in axis for x in axis])


def main():
    scene = rt.load_scene(rt.scene.munich, merge_shapes=True)
    scene.frequency = FREQUENCY
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="iso", polarization="V")
    scene.rx_array = scene.tx_array
    solver = rt.RadioMapSolver()
    sites = candidate_sites()

    maps = []
    centers = None
    start = time.time()
    for i, pos in enumerate(sites):
        for name in list(scene.transmitters):
            scene.remove(name)
        scene.add(rt.Transmitter("tx", position=pos.tolist(), power_dbm=TX_POWER_DBM))
        rm = solver(scene, center=[0, 0, 1.5], orientation=[0, 0, 0], size=[AREA, AREA], cell_size=(CELL, CELL), samples_per_tx=2_000_000, max_depth=6)
        rss = np.array(rm.rss)[0]
        maps.append(10 * np.log10(np.maximum(rss, 1e-20)) + 30)
        if centers is None:
            centers = np.array(rm.cell_centers)
        print(f"site {i + 1:2d}/{len(sites)}  {pos}  {time.time() - start:5.0f}s")

    os.makedirs("results", exist_ok=True)
    np.savez_compressed("results/radio_maps.npz", rss_dbm=np.array(maps, dtype=np.float32), sites=sites, centers=centers.astype(np.float32))
    print("saved results/radio_maps.npz")


if __name__ == "__main__":
    main()
