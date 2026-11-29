
import numpy as np
from RadarConfig import RadarConfig
from Receiver import addReceiverNoise, addEcho, addClutter, receivedPower
from Antenna import SectorScan, beamGain
from Positions import Target, chaffCloud, ownShip, relativePosition
from SignalProcessing import matchedFilter, mtiCanceller, integrate


def simulateDwell(cfg: RadarConfig, scan: SectorScan, ownship: ownShip, targets: list[Target], chaffSources: list[chaffCloud], dwellIndex, randomGenerator, settings):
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

    for chaff in chaffSources:
        if (chaff.isFaded): continue
        randomOffset = randomGenerator.normal(0, chaff.radius, (3))

        slantRangePerPulse = []
        for t in pulseTimes:
            R, az, el = relativePosition(ownship.positionAt(t), chaff.positionAt(t)+randomOffset)
            slantRangePerPulse.append(R)

        R, az, el = relativePosition(ownship.positionAt(dwellStartTime), chaff.positionAt(dwellStartTime)+randomOffset)

        gain = beamGain(cfg, az - beamAz, el- beamEl)


        echoPower = receivedPower(cfg, gain, chaff.rcsAtT(dwellStartTime), R)

        buffer = addEcho(buffer, cfg, slantRangePerPulse, echoPower)

    if (settings["Clutter"]): buffer = addClutter(buffer, cfg, ownship.positionAt(dwellStartTime), ownship.velocityxyz, beamAz, beamEl, randomGenerator, 0.1)
    if (settings["Matched Filter"]): buffer = matchedFilter(buffer, cfg.transmittedWaveform)
    if (settings["MTI"]): buffer = mtiCanceller(buffer)

    profile = integrate(buffer)

    return beamAz, beamEl, profile
