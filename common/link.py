import numpy as np
import torch
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper, LSChannelEstimator, LMMSEEqualizer
from sionna.phy.mimo import StreamManagement
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
from sionna.phy.mapping import Mapper, Demapper, BinarySource
from sionna.phy.utils import ebnodb2no


def iq_impair(x, gain_ratio=1.25, phase_deg=10.0):
    phi = np.deg2rad(phase_deg)
    mu = (1 + gain_ratio * np.exp(-1j * phi)) / 2
    nu = (1 - gain_ratio * np.exp(1j * phi)) / 2
    return mu * x + nu * torch.conj(x)


class Link:
    def __init__(self, bits_per_symbol=4, fft_size=64, num_symbols=14, delay_spread=100e-9, carrier=3.5e9, max_speed=3.0):
        self.nb = bits_per_symbol
        self.rg = ResourceGrid(
            num_ofdm_symbols=num_symbols,
            fft_size=fft_size,
            subcarrier_spacing=30e3,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=6,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=[2, 11],
        )
        self.sm = StreamManagement(np.array([[1]]), 1)
        self.source = BinarySource()
        self.mapper = Mapper("qam", self.nb)
        self.rg_mapper = ResourceGridMapper(self.rg)
        tdl = TDL("A", delay_spread, carrier, min_speed=0.0, max_speed=max_speed)
        self.channel = OFDMChannel(tdl, self.rg, add_awgn=True, normalize_channel=True, return_channel=True)
        self.ls = LSChannelEstimator(self.rg, interpolation_type="lin")
        self.eq = LMMSEEqualizer(self.rg, self.sm)
        self.demapper = Demapper("app", "qam", self.nb)
        self.num_data = self.rg.num_data_symbols

    def transmit(self, batch, ebno_db):
        bits = self.source([batch, 1, 1, self.num_data * self.nb])
        x = self.rg_mapper(self.mapper(bits))
        no = ebnodb2no(ebno_db, self.nb, 1.0, self.rg)
        y, h = self.channel(x, no)
        return bits, y, h, no

    def estimate_ls(self, y, no):
        return self.ls(y, no)

    def equalize(self, y, h_hat, err_var, no):
        return self.eq(y, h_hat, err_var, no)

    def classical_llr(self, x_hat, no_eff):
        return self.demapper(x_hat, no_eff)

    def bit_errors(self, llr, bits):
        hard = (llr > 0).to(bits.dtype)
        return (hard != bits).float().sum().item(), bits.numel()
