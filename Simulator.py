
import numpy as np
from RadarConfig import RadarConfig
from Receiver import addReceiverNoise, addEcho, addClutter, receivedPower
from Antenna import SectorScan, beamGain
from Positions import relativePosition
from SignalProcessing import matchedFilter, mtiCanceller, integrate


def simulateDwell(cfg: RadarConfig, scan: SectorScan, ownship, targets, dwellIndex, randomGenerator, settings):
    dwellStartTime = dwellIndex * scan.dwellTime
    beamAz, beamEl = scan.beamPointingAt(dwellIndex)

    pulseTimes = dwellStartTime + np.arange(cfg.pulsesPerDwell) * cfg.pri

    numberOfRangeBins = int(cfg.sampleRate * cfg.pri)

    buffer = addReceiverNoise(cfg, numberOfRangeBins, randomGenerator)

    for target in targets:
        slantRangePerPulse = []
        for t in pulseTimes:
            R, az, el = relativePosition(ownship.positionAt(t), target.positionAt(t))
            slantRangePerPulse.append(R)

        R, az, el = relativePosition(ownship.positionAt(dwellStartTime), target.positionAt(dwellStartTime))

        gain = beamGain(cfg, az - beamAz, el - beamEl)

        echoPower = receivedPower(cfg, gain, target.rcs, R)

        buffer = addEcho(buffer, cfg, slantRangePerPulse, echoPower)

    ownAltitude = ownship.positionAt(dwellStartTime)[2]

    if (settings["Clutter"]): buffer = addClutter(buffer, cfg, ownAltitude, beamEl, randomGenerator, 0.1)
    if (settings["Matched Filter"]): buffer = matchedFilter(buffer, cfg.transmittedWaveform)
    if (settings["MTI"]): buffer = mtiCanceller(buffer)

    profile = integrate(buffer)

    return beamAz, beamEl, profile
