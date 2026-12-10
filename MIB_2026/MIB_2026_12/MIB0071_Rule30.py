import numpy as np
import matplotlib.pyplot as plt

rows = 300
rule = 30

grid = np.zeros((rows, 2*rows + 1), dtype = np.int64)
mask = np.ones( 2*rows + 1, dtype = bool)
grid[0, rows] = 1
clrs = grid.copy()

for r in range(rows - 1):
    row    = grid[r, :]
    keys   = 4 * np.roll(row, +1) + 2 * row + np.roll(row, -1)
    values = (rule >> keys) & 1
    grid[r + 1, :] = values
    clrs[r + 1, :] = values * keys

for r in range(rows - 9):
    mask &= (clrs[r, :] == np.roll(clrs[r + 8, :], 8))
    clrs[r, mask] += 2 * (clrs[r, mask] > 0)

fig, ax = plt.subplots(figsize = (10, 10))
fig.patch.set_facecolor('black')
ax.axis('off')
ax.set_xlim(rows//2, 3*rows//2)
ax.set_ylim(rows - 10, - 10)

ax.imshow(clrs, cmap = 'CMRmap')
plt.savefig('MIB0071_Rule30.png', dpi = fig.dpi, bbox_inches='tight', pad_inches = 0)
