
from Positions import ownShip, createTarget, createChaffSource
from RadarConfig import RadarConfig
from Antenna import SectorScan
from Display import runDisplay

import numpy as np


if __name__ == '__main__':
    cfg = RadarConfig()

    ownship = ownShip(positionxyz=np.array([0,0,1000]), velocityxyz=np.array([0,200,0]))

    targets = [
        # createTarget('drone',  10, 0, 9000, 20, 90, 5),
        createTarget('Fighter',  50, 0, 9200, 10, 90, 15),
        createTarget('Bomber', 60, -20, 8900, 130, 160, 100),   # inside the clutter hump
    ]

    chaffSources = [
        createChaffSource('Chaff', 15, 0, 2000, 0, 0, 40, 5, 5)
    ]

    infernoOrGreen = ('inferno' if input('Display (R/G)') == 'R' else 'Greens_r')

    scan = SectorScan(cfg)
    anim = runDisplay(infernoOrGreen, cfg, scan, ownship, targets, chaffSources, 42)
