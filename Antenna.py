
from RadarConfig import RadarConfig

import numpy as np


def beamGain(cfg: RadarConfig, offsetAz, offsetEl):
    azBeamWidth = np.radians(cfg.azBeamwidthDeg)
    elBeamWidth = np.radians(cfg.elBeamwidthDeg)

    #how many beamwidths offcenter target is
    azTargetOverlap = (offsetAz/azBeamWidth)
    elTargetOverlap = (offsetEl/elBeamWidth)

    # -4 * ln2 is about 3dB loss of gain for half a beamwidth off-centre
    azGain = np.exp(-4 * np.log(2) * (azTargetOverlap)**2)
    elGain = np.exp(-4 * np.log(2) * (elTargetOverlap)**2)

    #gain based on how much of the target is within
    return cfg.peakGain * azGain * elGain

class SectorScan:
    def __init__(self, cfg: RadarConfig):
        self.cfg = cfg

        self.azStepRad = np.radians(cfg.azBeamwidthDeg)/2
        self.azSteps = int(np.round(np.radians(cfg.azDegreeLimit*2) / self.azStepRad)) + 1
        self.azPositions = np.linspace(-np.radians(cfg.azDegreeLimit), np.radians(cfg.azDegreeLimit), self.azSteps)

        self.barElevations = np.radians(cfg.barElevations)

        self.dwellTime = cfg.pulsesPerDwell * cfg.pri

    def beamPointingAt(self, beamDwellIndex):
        numberOfAzimuthScans = self.azSteps
        numberOfBars = len(self.barElevations)

        dwellIndex = beamDwellIndex % (numberOfAzimuthScans * numberOfBars) #where in the cycle

        azIndex = dwellIndex % numberOfAzimuthScans #which azimuth

        barIndex = dwellIndex // numberOfAzimuthScans #which bar 11 // 10

        #on odd bars sweep back other way
        if barIndex % 2 == 1:
            azIndex = numberOfAzimuthScans - 1 - azIndex

        return self.azPositions[azIndex], self.barElevations[barIndex]

    @property
    def scanTime(self): return self.dwellTime * len(self.azPositions) * len(self.barElevations)
