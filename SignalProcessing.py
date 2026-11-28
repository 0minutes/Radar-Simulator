import numpy as np


def myMatchedFilter(buffer, chirp):
    stream = buffer.reshape(-1)
    streamLen = len(stream)
    pulseLength = len(chirp)

    out = np.zeros_like(stream)

    for k in range(streamLen):
        total = 0

        for j in range(pulseLength):

            if k + j < streamLen:
                total+=stream[k+j] * np.conj(chirp[j]) #multiply stream[idx] by each waveform index to

        out[k]+=total #sum

    return out.reshape(buffer.shape)

def matchedFilter(buffer, chirp):
    pulseLength = len(chirp)
    numberOfPulses, numberOfRangeBins = buffer.shape

    template = np.conj(chirp[::-1]) # reverse the phase and chirp

    out = np.zeros_like(buffer)

    for pulseIdx in range(numberOfPulses): # one row (pulse) at a time
        full = np.convolve(buffer[pulseIdx], template)
        out[pulseIdx] = full[pulseLength - 1 : pulseLength - 1 + numberOfRangeBins]
    return out

def mtiCanceller(buffer):
    top = buffer[1:]
    bottom = buffer[:-1]

    return top - bottom #pulse1 - pulse 0, pulse2 - pulse1

def integrate(buffer):
    numberOfPulses, numberOfRangeBins = buffer.shape

    out = np.zeros(numberOfRangeBins)

    for binIdx in range(numberOfRangeBins):
        totalForBin = 0
        for pulseIdx in range(numberOfPulses):
            totalForBin += np.abs(buffer[pulseIdx][binIdx]) ** 2 #adds up all the range bins
        out[binIdx] += totalForBin

    return out

def CFAR(buffer):
    pass
