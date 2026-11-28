import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib .widgets import CheckButtons
from Antenna import SectorScan
from RadarConfig import RadarConfig
from Simulator import simulateDwell

def runDisplay(cfg: RadarConfig, scan: SectorScan, ownship, targets, rng):
    randomGenerator = np.random.default_rng(rng)

    numberOfRangeBins = int(cfg.sampleRate * cfg.pri)

    rangeKm = np.arange(numberOfRangeBins) * cfg.rangeBinSize / 1000
    maxRange = rangeKm[-1]
    fullRange = rangeKm[-1] + cfg.rangeBinSize/1000

    azPositions = np.asarray(scan.azPositions)

    numberOfAz = len(azPositions)

    picture = np.zeros((numberOfRangeBins, numberOfAz)) #row = range column = azimuth

    fig = plt.figure()

    #PPI / b scope

    Bscope = fig.add_subplot(1, 2, 1, projection='polar')
    Bscope.set_theta_zero_location('N')
    Bscope.set_theta_direction(-1)
    Bscope.set_thetamin(-cfg.azDegreeLimit)
    Bscope.set_thetamax(cfg.azDegreeLimit)
    Bscope.set_ylim(0, maxRange)

    #format grids on the Bs cope
    rings = np.round(np.linspace(fullRange/5, fullRange, 5), 0)
    Bscope.set_rgrids(rings, labels=[f'{int(r)} km' for r in rings])
    Bscope.grid(color='white', alpha=0.2, linewidth=0.5)   # thin and see-through

    Bscope.set_thetagrids(range(-60, 61, 30))        # spokes only every 30°: −60, −30, 0, 30, 60


    azStep = azPositions[1] - azPositions[0]
    azBorders = np.append(azPositions - azStep/2, azPositions[-1] + azStep/2) #sweep of radar azimuth
    rangeBorders = np.append(rangeKm, fullRange) # from 0 to maxrange + 1 extra

    Az, Rg = np.meshgrid(azBorders, rangeBorders)

    mesh = Bscope.pcolormesh(Az, Rg, picture, vmin=0, vmax=30, shading='flat', cmap='Greens_r')

    fig.colorbar(mesh, ax=Bscope, label='dB above noise')

    #A scope
    #
    Ascope = fig.add_subplot(1,2,2)
    (line, ) = Ascope.plot(rangeKm, np.zeros(numberOfRangeBins)) #plot returns a list, so unpack it
    Ascope.set_xlim(0, maxRange)
    Ascope.set_ylim(-40, 40)

    Ascope.set_xlabel('Range (km)')
    Ascope.set_ylabel('dB above noise')
    Ascope.set_title('A-scope')

    settings = {"Clutter": True, "Matched Filter": True, "MTI": True}

    # a small box in the bottom-left corner of the window: [left, bottom, width, height] as fractions
    checkAx = fig.add_axes([0.01, 0.02, 0.12, 0.15])
    checks = CheckButtons(checkAx, list(settings.keys()), list(settings.values()))

    def onClick(label):
        settings[label] = not settings[label]     # flip True ↔ False

    checks.on_clicked(onClick)


    state = {'dwell': 0}

    def update(frame):
        beamAz, beamEl, stream = simulateDwell(cfg, scan, ownship, targets, state['dwell'], randomGenerator, settings)

        streamDb = 10 * np.log10(stream / np.median(stream)) # decimbels above noise floor

        column = np.argmin(np.abs(azPositions - beamAz)) # azPositions - beamAz gives 0 at the column its in

        picture[:, column] = streamDb

        mesh.set_array(picture.ravel())

        line.set_ydata(streamDb)

        Ascope.set_title(f'A-scope \naz {np.degrees(beamAz):+.1f}° bar {np.degrees(beamEl):+.1f}°')

        state['dwell'] += 1

        return mesh, line

    animation = FuncAnimation(fig, update, interval=500, cache_frame_data=False)

    plt.tight_layout()
    plt.show()

    return animation
