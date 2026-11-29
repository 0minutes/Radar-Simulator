
from Positions import ownShip, createTarget
from RadarConfig import RadarConfig
from Antenna import SectorScan
from Display import runDisplay

import numpy as np


if __name__ == '__main__':
    cfg = RadarConfig(power=6500)

    ownship = ownShip(positionxyz=np.array([0,0,9000]), velocityxyz=np.array([0,200,0]))

    targets = [
        createTarget('drone',  10, 0, 1000, 180, 0, 5),
        createTarget('Fighter',  50, 15, 1200, 250, 195, 15),
        createTarget('Bomber', 60, -20, 900, 130, 160, 100),   # inside the clutter hump
    ]

    scan = SectorScan(cfg)
    anim = runDisplay(cfg, scan, ownship, targets, 42)
