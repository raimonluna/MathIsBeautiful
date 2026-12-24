import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from queue import Queue

class Circle:
    def __init__(self, center, radius, curvature = None):
        self.center = center
        self.radius = radius
        self.curvature = 1 / radius if curvature is None else curvature

    def plot(self, ax, color = 'b'):
        theta = np.linspace(0, 2*np.pi, 100)
        x, y   = self.center[0] +       self.radius * np.cos(theta), self.center[1] +                           self.radius * np.sin(theta)
        x1, y1 = self.center[0] + 0.4 * self.radius * np.cos(theta), self.center[1] + 0.6 * self.radius + 0.2 * self.radius * np.sin(theta)
        ax.plot(x, y, color = 'k', lw = 0.75)
        ax.fill(x, y, color = color)
        ax.fill(x1, y1, color = 'w')

def find_tangent(circles):
    k    = np.array([c.curvature for c in circles])
    z    = np.array([c.center[0] + 1j * c.center[1] for c in circles])
    k4   = np.sum(k) + 2 * np.sqrt(max(0, k[0]*k[1] + k[1]*k[2] + k[2]*k[0]))
    root = 2 * np.sqrt(k[0]*k[1]*z[0]*z[1] + k[1]*k[2]*z[1]*z[2] + k[2]*k[0]*z[2]*z[0])
    candidates = [(np.sum(k * z) + root) / k4, (np.sum(k * z) - root) / k4]
    errors     = [np.sum((np.abs(z4 - z) - np.abs(1 / k4 + 1 / k))**2) for z4 in candidates]
    z4 = candidates[np.argmin(errors)]
    return Circle(np.array([z4.real, z4.imag]), 1 / k4)

R3   =  2 * np.sqrt(3) - 3
phi3 = (2 * np.arange(3) - 1 / 2) * np.pi / 3
circles = np.array([Circle(np.array([0, 0]), 1, curvature = -1)] + [Circle((1 - R3) * np.array([np.cos(p), np.sin(p)]), R3) for p in phi3])

#########################################################################3

fig, ax = plt.subplots(1, 1, figsize = (10, 10) )
fig.patch.set_facecolor('darkgreen')
ax.set_xlim(-1.05,1.05)
ax.set_ylim(-1.05,1.05)
ax.axis('off')

cmap = mpl.colormaps['pink']
circles[0].plot(ax, color = cmap(0))
[circles[i].plot(ax, color = cmap(230)) for i in range(1, 4)]

to_fill = Queue()
for indices in [[0,1,2], [0,2,3], [0,1,3], [1,2,3]]:
    to_fill.put(tuple(circles[indices]))

while not to_fill.empty():
    old = to_fill.get()
    new = find_tangent(old)
    new.plot(ax, color = cmap( int( 255 * (new.radius / R3)**0.3)))
    if new.radius > 0.005:
        to_fill.put((old[0], old[1], new))
        to_fill.put((old[1], old[2], new))
        to_fill.put((old[2], old[0], new))

plt.savefig('MIB0053_ApollonianGasket.png', dpi = 1000, bbox_inches='tight', pad_inches = 0)
