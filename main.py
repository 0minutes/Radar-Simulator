
from Positions import ownShip, createTarget
from RadarConfig import RadarConfig
from Antenna import SectorScan
from Display import runDisplay

import matplotlib.pyplot as plt
import numpy as np


if __name__ == '__main__':
    cfg = RadarConfig(prf=1000)

    ownship = ownShip(positionxyz=np.array([0,0,3000]), velocityxyz=np.array([0,250,0]))

    targets = [
        createTarget('drone',  10, 0, 3000, 180, 180, 2),
        createTarget('Bomber', 60, 0, 3000, 180, 180, 20),   # inside the clutter hump
    ]

    scan = SectorScan(cfg)
    anim = runDisplay(cfg, scan, ownship, targets, 42)
