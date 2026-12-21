import numpy as np
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
np.random.seed(42)

N      = 17
a0, a1 = np.pi / 4, np.pi / 4 + 0.1
cx = [0.5, 0.5, 0.5, 1.5, 3.5, 4.5, 4.5, 4.5, 4.5, 2.5, 3.4, 3.5, 1.6, 0.8, 1.5, 2.3, 2.5]
cy = [0.5, 3.5, 4.5, 4.5, 4.5, 4.5, 3.5, 2.2, 0.5, 0.5, 2.8, 1.3, 1.3, 2.0, 2.8, 2.1, 3.5]
ta = [0.0] * 10 + [a1, a0, a1, a1, a1, a1, a1]

xy   = torch.tensor(np.stack([cx, cy], axis = 1), requires_grad = True)
t    = torch.tensor(ta,  requires_grad = True)
side = torch.tensor(5.0, requires_grad = True)
i, j = torch.triu_indices(N, N, 1) # All pairs of squares (136,) pairs

# Returns (17 squares, 2 directions, 2 coords)
def edges(t):
    c, s = torch.cos(t), torch.sin(t)
    return torch.stack([torch.stack([ c, s], axis = -1), 
                        torch.stack([-s, c], axis = -1)], axis = 1)

# Returns (17 squares, 4 vertices, 2 coords)
def vertices(xy, t):
    signs = torch.tensor([[+1., +1.], [-1., +1.], 
                          [-1., -1.], [+1., -1.]]) # (4 vertices, 2 directions)
    return xy[:, None, :] + 0.5 * signs @ edges(t)

def penalty(xy, t, side):

    # Separating axis theorem
    E    = edges(t)                                                            # (17 squares, 2 directions, 2 coords)
    axes = torch.cat([E[i], E[j]], 1)                                          # (136 pairs, 4 axes, 2 coords)
    dist = (axes @ (xy[i] - xy[j])[:, :, None])[..., 0].abs()                  # (136 pairs, 4 axes)
    
    half  = lambda k: 0.5 * (axes @ E[k].transpose(1, 2)).abs().sum(axis = 2)  # k: (136,) square indices -> (136 pairs, 4 axes)
    depth = torch.relu((half(i) + half(j) - dist).min(axis = 1).values)        # (136 pairs)

    # Corners sticking out of [0, s]^2 domain.
    v   = vertices(xy, t)
    out = torch.relu(-v) + torch.relu(v - side)
    
    total = (depth ** 2).sum() + (out ** 2).sum()
    return total

# Optimization steps, raising weight of overlap penalty.
params = [xy, t, side]
for w in torch.logspace(1, 7, 7):
    opt = torch.optim.LBFGS(params, max_iter = 5000,  tolerance_grad = 1e-12,
                            tolerance_change = 1e-15, line_search_fn = "strong_wolfe")
    
    def closure():
        opt.zero_grad()
        loss = side + w * penalty(xy, t, side)
        loss.backward()
        return loss
    
    opt.step(closure)
    
    with torch.no_grad():
        print(f"w = {w:7.0e}   side = {side.item():.6f}   penalty = {penalty(xy, t, side).item():.2e}")

# Place the squares in a [0, s]^2 domain.
with torch.no_grad():
    V = vertices(xy, t).numpy()
V -= np.min(V.reshape(-1, 2), axis = 0)
s  = V.max()

print(f"\nContainer side: {s}   (best known: 4.67553009360455)")

# Do the plotting
fig, ax = plt.subplots(figsize = (10, 10))
fig.patch.set_facecolor('black')
ax.axis('off')

for v in V:
    ax.fill(v[:, 0], v[:, 1], alpha = 0.7, edgecolor = "black")
ax.plot([0, s, s, 0, 0], [0, 0, s, s, 0], "w")

plt.savefig('MIB0072_SquarePacking.png', dpi = fig.dpi, bbox_inches='tight', pad_inches = 0)
