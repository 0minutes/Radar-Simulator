
from RadarConfig import RadarConfig, C
from Positions import relativePosition
from Antenna import beamGain

import numpy as np

def addReceiverNoise(cfg: RadarConfig, numberOfRangeBins, randomGenerator):
    shape = (cfg.pulsesPerDwell, numberOfRangeBins)

    # I + iQ ** 2 * 2averages to noisePower.
    standardDeviation = np.sqrt(cfg.noisePower / 2)

    inPhase = randomGenerator.standard_normal(shape)
    quadrature = randomGenerator.standard_normal(shape)

    return standardDeviation * (inPhase + 1j * quadrature)

def receivedPower(cfg: RadarConfig, gain, rcs, slantRange):
    numerator = cfg.power * gain**2 * cfg.wavelength**2 * rcs
    denominator = (4 * np.pi)**3 * slantRange**4 * cfg.systemLoss

    return numerator/denominator

def addEcho(buffer, cfg: RadarConfig, slantRangePerPulse, echoPower):
    numberOfPulses, numberOfRangeBins = buffer.shape
    pulseLengthInBins = int(cfg.pulseWidth * cfg.sampleRate)

    amplitude = np.sqrt(echoPower)

    chirp = cfg.transmittedWaveform

    for pulseIdx in range(numberOfPulses):
        slantRange = slantRangePerPulse[pulseIdx]

        startBin = int(slantRange / cfg.rangeBinSize) % numberOfRangeBins

        endBin = min(startBin + pulseLengthInBins, numberOfRangeBins)

        numberOfSamples = endBin - startBin

        phase = 4 * np.pi * slantRange / cfg.wavelength

        buffer[pulseIdx, startBin:endBin] += amplitude * chirp[:numberOfSamples] * np.exp(-1j * phase)

    return buffer

def addClutter(buffer, cfg:RadarConfig, ownPosition, ownVelocity, beamAz, beamEl, randomGenerator, terrainRCS):
    numberOfPulses,numberOfRangeBins = buffer.shape

    pulseIdx = np.arange(numberOfPulses)

    azBeamWidthRad = np.radians(cfg.azBeamwidthDeg)

    for binIdx in range(numberOfRangeBins):
        slantRange = binIdx * cfg.rangeBinSize

        if slantRange <= ownPosition[2]: continue

        groundEl = -np.arcsin(ownPosition[2]/slantRange)

        gain = beamGain(cfg, 0, groundEl - beamEl)

        patchArea = slantRange * azBeamWidthRad * cfg.rangeBinSize
        clutterRCS = patchArea * terrainRCS

        clutterPower = receivedPower(cfg, gain, clutterRCS, slantRange)

        randomPhase = randomGenerator.uniform(0, 2*np.pi, numberOfRangeBins)
        randomGroundPowerFluctuations = randomGenerator.exponential(clutterPower) + randomGenerator.uniform(0, clutterPower)

        buffer[:, binIdx] += np.sqrt(clutterPower + randomGroundPowerFluctuations) * np.exp(1j * (randomPhase[binIdx]))

    return buffer
