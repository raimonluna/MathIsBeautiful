import numpy as np
import matplotlib.pyplot as plt

degree = 18
shape  = (2000, 2000)
xrange = (-1.7, 1.7)
yrange = (-1.7, 1.7)
batch  = 2**14

board = 0.1
for start in range(0, 2**degree, batch):
    poly_idx  = np.arange(start, min(start + batch, 2**degree))
    coefs     = 2 * ((poly_idx[:, None] >> np.arange(degree)) & 1) - 1
    companion = np.zeros((len(poly_idx), degree, degree))
    companion[:, 0, :]    = -coefs[:, ::-1]
    companion[:, 1:, :-1] = np.eye(degree - 1)
    roots = np.linalg.eigvals(companion).ravel()
    board += np.histogram2d(roots.real, roots.imag, bins=shape, range=[xrange, yrange])[0]

plt.imshow(board.T, norm = 'log', cmap = 'magma', origin = 'lower', extent = xrange + yrange)
plt.axis('off')
plt.savefig('MIB0073_LittlewoodPolynomials.png', dpi = 1000, bbox_inches='tight', pad_inches = 0)
