import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

shape  = (401, 401)
sand   = 4**9

SAND_KERNEL = np.array([[0,1,0],[1,0,1],[0,1,0]])

board = np.zeros(shape, dtype = np.int32)
board[shape[0]//2 , shape[1]//2 ] = sand

while board.max() >= 4:
    topples, remainder = np.divmod(board, 4)
    board  = remainder + convolve(topples, SAND_KERNEL, mode="constant", cval=0)

plt.axis('off')
plt.imshow(board.T, cmap = 'BrBG', origin = 'lower', vmin = -0.5)
plt.savefig('MIB0074_AbelianSandpile.png', dpi = 1000, bbox_inches='tight', pad_inches = 0)
