
from dataclasses import dataclass

import numpy as np

C = 300_000_000.0
K_B = 1.380649e-23

@dataclass
class RadarConfig:
    wavelength: float = 0.03 # X-band
    power: float = 40_000 # W peak
    pulseWidth: float = 10e-6 # s
    prf: float = 1000 # Hz
    pulsesPerDwell: int = 32
    sampleRate: float = 1e6 # Hz
    temperature: float = 290
    noiseFigureDb: float = 3.0

    chirpBandwidth: float = 1e6

    azBeamwidthDeg: float = 3.0
    elBeamwidthDeg: float = 3.0

    systemLossDb: float = 6.0

    azDegreeLimit: float = 30
    barElevations: tuple = (-1.5, 0, 1.5)

    @property
    def systemLoss(self): return 10 ** (self.systemLossDb / 10)
    @property
    def pri(self): return 1/self.prf
    @property
    def rangeBinSize(self): return C / (2 * self.sampleRate)
    @property
    def maxUnambiguousRange(self): return C / (2 * self.prf)
    @property
    def rangeResolution(self): return (C * self.pulseWidth) / 2
    @property
    def blindSpeed(self): return (self.wavelength * self.prf) / 2
    @property
    def peakGain(self): return 26000 / (self.azBeamwidthDeg * self.elBeamwidthDeg)
    @property
    def noisePower(self): return K_B * self.temperature * self.sampleRate * 10**(self.noiseFigureDb / 10)
    @property
    def dutyCycle(self): return self.pulseWidth * self.prf
    @property
    def averagePower(self): return self.power * self.dutyCycle

    @property
    def transmittedWaveform(self):
        numberOfSamples = int(self.pulseWidth * self.sampleRate)

        sampleTimes = np.arange(numberOfSamples) / self.sampleRate

        centredTimes = sampleTimes - self.pulseWidth / 2

        chirpRate = self.chirpBandwidth / self.pulseWidth

        phase = np.pi * chirpRate * centredTimes**2
        return np.exp(1j * phase)
