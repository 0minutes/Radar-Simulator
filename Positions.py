from dataclasses import dataclass

import numpy as np


@dataclass
class chaffCloud:
    name: 'str'
    positionxyz: np.ndarray
    velocityxyz: np.ndarray

    rcs: float = 50
    radius: float = 5

    halfLife: float = 5 # seconds


    def positionAt(self, t):
        return self.positionxyz + (self.velocityxyz * t)

    def rcsAtT(self, t):
        return self.rcs * np.exp(-t * self.decayConstant) # use physics equation X = Xo * e^(-t * dc)

    @property
    def decayConstant(self):
        return np.log(2) / self.halfLife

    @property
    def isFaded(self):
        return self.rcs <= 1

@dataclass
class Target:
    name: str
    positionxyz: np.ndarray # [x y z] at t=0 EAST NORTH UP
    velocityxyz: np.ndarray # [xv yv zv] m/s

    rcs: float

    def positionAt(self, t):
        return self.positionxyz + (self.velocityxyz * t)

@dataclass
class ownShip:
    positionxyz: np.ndarray # [x y z] at t=0 EAST NORTH UP
    velocityxyz: np.ndarray # [xv yv zv] m/s

    def positionAt(self, t): return self.positionxyz + (self.velocityxyz * t)

def closingSpeed(t, ownship: ownShip, target: Target):
    Displacement = target.positionAt(t) - ownship.positionAt(t)

    LOSRange = np.sqrt((Displacement[0] ** 2) + (Displacement[1] ** 2) + (Displacement[2] ** 2))

    u = Displacement / LOSRange

    vRel = target.velocityxyz - ownship.velocityxyz

    return -np.dot(vRel, u)

def createChaffSource(name, horizontalRange, azimuth, altitude, velocity, heading, rcs, halfLife, radius):
    azimuth = np.radians(azimuth)
    heading = np.radians(heading)
    horizontalRange = horizontalRange * 1000

    yPosition = horizontalRange * np.cos(azimuth)
    xPosition = horizontalRange * np.sin(azimuth)
    zPosition = altitude

    yVelocity = velocity * np.cos(heading)
    xVelocity = velocity * np.sin(heading)
    zVelocity = 0

    return chaffCloud(name=name, positionxyz=np.array([xPosition, yPosition, zPosition]), velocityxyz=np.array([xVelocity, yVelocity, zVelocity]), rcs=rcs, halfLife=halfLife, radius=radius)

def createTarget(name, horizontalRange, azimuth, altitude, velocity, heading, rcs):
    #relative to (0,0,0)

    azimuth = np.radians(azimuth)
    heading = np.radians(heading)
    horizontalRange = horizontalRange * 1000

    yPosition = horizontalRange * np.cos(azimuth)
    xPosition = horizontalRange * np.sin(azimuth)
    zPosition = altitude

    yVelocity = velocity * np.cos(heading)
    xVelocity = velocity * np.sin(heading)
    zVelocity = 0

    return Target(name=name, positionxyz=np.array([xPosition, yPosition, zPosition]), velocityxyz=np.array([xVelocity, yVelocity, zVelocity]), rcs=rcs)

def relativePosition(ownXYZ, targetXYZ):

    displacements = targetXYZ - ownXYZ

    horizontalDistance = np.sqrt((displacements[0]) ** 2 + (displacements[1]) ** 2)

    verticalDistance = displacements[2]

    #pythagoras theorem
    R = np.sqrt((verticalDistance)**2 + (horizontalDistance)**2)

    #arctan(xDistance/yDistance)
    azimuth = np.arctan2(displacements[0], displacements[1])

    #elevation degrees = arctan(verticalDistance/horizontalDistance)
    elevation = np.arctan2(displacements[2], horizontalDistance)


    return R, azimuth, elevation
