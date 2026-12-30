"""Find every papyrus sheet inside one cube of a surface prediction.

A seed is placed where the surface prediction peaks, then a small grid of nodes is grown outwards from it, one ring at a
time. Each new node is predicted by a local plane fitted to its neighbours and then moved along the sheet normal onto the
nearest peak of the surface prediction. Growth stops where the prediction ends, so touching sheets are not bridged.

All coordinates are (z, y, x) in voxels of the cube. Grid nodes are NODE voxels apart.
"""
import numba as nb
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates

NODE = 6                 # distance between neighbouring nodes, voxels
FIT_RADIUS = 3           # a plane is fitted to the nodes within this many steps
CELL = 96                # side of the node grid reserved for one seed
SEED_RADIUS = 3          # half size of the first patch of a seed, nodes

_di, _dj = [a.ravel() for a in np.mgrid[-FIT_RADIUS:FIT_RADIUS + 1, -FIT_RADIUS:FIT_RADIUS + 1]]
_FIT_WEIGHTS = np.exp(-(_di ** 2 + _dj ** 2) / 8.0)
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
_NEIGHBOURS = ((0, 1), (0, -1), (1, 0), (-1, 0))


# ---------------------------------------------------------------- sampling

@nb.njit(nogil=True, parallel=True, fastmath=True, cache=True)
def _trilinear(volume, points, clamp):
    size = np.array(volume.shape)
    out = np.zeros(len(points), np.float32)
    for i in nb.prange(len(points)):
        z, y, x = points[i, 0], points[i, 1], points[i, 2]
        outside = z < 0 or y < 0 or x < 0 or z > size[0] - 1 or y > size[1] - 1 or x > size[2] - 1
        if outside and not clamp:
            continue
        z = min(max(z, 0), size[0] - 1.001)
        y = min(max(y, 0), size[1] - 1.001)
        x = min(max(x, 0), size[2] - 1.001)
        a, b, c = int(z), int(y), int(x)
        u, v, w = z - a, y - b, x - c
        near = (volume[a, b, c] * (1 - w) + volume[a, b, c + 1] * w) * (1 - v) \
            + (volume[a, b + 1, c] * (1 - w) + volume[a, b + 1, c + 1] * w) * v
        far = (volume[a + 1, b, c] * (1 - w) + volume[a + 1, b, c + 1] * w) * (1 - v) \
            + (volume[a + 1, b + 1, c] * (1 - w) + volume[a + 1, b + 1, c + 1] * w) * v
        out[i] = near * (1 - u) + far * u
    return out


def sample(volume, points, clamp=False):
    """Trilinear values at points (..., 3). Outside the cube: 0, or the nearest inside value with clamp=True."""
    return _trilinear(volume, points.reshape(-1, 3).astype(np.float32), clamp).reshape(points.shape[:-1])


@nb.njit(nogil=True, cache=True)
def _mark(mask, points, radius):
    """Set every voxel within radius (a box) of the points."""
    for i in range(len(points)):
        a, b, c = int(points[i, 0]), int(points[i, 1]), int(points[i, 2])
        mask[max(a - radius, 0):a + radius + 1, max(b - radius, 0):b + radius + 1, max(c - radius, 0):c + radius + 1] = True


# ---------------------------------------------------------------- local planes

@nb.njit(nogil=True, parallel=True, fastmath=True, cache=True)
def _fit_planes(P, ok, rows, cols, weights):
    """Weighted plane through the filled nodes around each (row, col).

    Returns the fitted point, the unit normal, the number of supporting nodes, and the column and row steps."""
    count = len(rows)
    point, normal = np.zeros((count, 3)), np.zeros((count, 3))
    step_col, step_row = np.zeros((count, 3)), np.zeros((count, 3))
    support = np.zeros(count, np.int64)
    for k in nb.prange(count):
        s0 = s1 = s2 = s11 = s12 = s22 = 0.0
        rhs = np.zeros((3, 3))
        filled = 0
        for a in range(-3, 4):
            for b in range(-3, 4):
                i, j = rows[k] + a, cols[k] + b
                if not ok[i, j]:
                    continue
                w = weights[(a + 3) * 7 + b + 3]
                filled += 1
                s0 += w; s1 += w * a; s2 += w * b; s11 += w * a * a; s12 += w * a * b; s22 += w * b * b
                for q in range(3):
                    v = w * P[i, j, q]
                    rhs[0, q] += v; rhs[1, q] += v * a; rhs[2, q] += v * b
        support[k] = filled
        s0 += 1e-9; s11 += 1e-3; s22 += 1e-3
        c00, c01, c02 = s11 * s22 - s12 * s12, s12 * s2 - s1 * s22, s1 * s12 - s11 * s2
        det = s0 * c00 + s1 * c01 + s2 * c02
        if filled < 3 or abs(det) < 1e-12:
            continue
        c11, c12, c22 = s0 * s22 - s2 * s2, s1 * s2 - s0 * s12, s0 * s11 - s1 * s1
        for q in range(3):
            point[k, q] = (c00 * rhs[0, q] + c01 * rhs[1, q] + c02 * rhs[2, q]) / det
            step_row[k, q] = (c01 * rhs[0, q] + c11 * rhs[1, q] + c12 * rhs[2, q]) / det
            step_col[k, q] = (c02 * rhs[0, q] + c12 * rhs[1, q] + c22 * rhs[2, q]) / det
        uz, uy, ux = step_col[k]
        vz, vy, vx = step_row[k]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        length = max(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
        normal[k, 0] = nz / length; normal[k, 1] = ny / length; normal[k, 2] = nx / length
    return point, normal, support, step_col, step_row


def fit_planes(P, ok, rows, cols):
    return _fit_planes(P, ok, rows, cols, _FIT_WEIGHTS)


# ---------------------------------------------------------------- sheet direction

def structure_tensor(surface, device, sigma=3.0):
    """Structure tensor (zz, zy, zx, yy, yx, xx) of the surface prediction at half resolution."""
    k = torch.arange(-8, 9, device=device, dtype=torch.float32)

    def blur(x, s):
        kernel = torch.exp(-k ** 2 / 2 / s ** 2)
        kernel = kernel / kernel.sum()
        for axis in range(3):
            shape = [1, 1, 1, 1, 1]; shape[2 + axis] = 17
            pad = [0] * 6; pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = 8
            x = F.conv3d(F.pad(x, pad, mode='replicate'), kernel.view(shape))
        return x

    x = blur(F.avg_pool3d(torch.from_numpy(surface)[None, None].to(device).float() / 255, 2), 1.0)
    g = [torch.gradient(x, dim=2 + a)[0] for a in range(3)]
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    return torch.stack([blur(g[a] * g[b], sigma)[0, 0] for a, b in pairs], -1).cpu().numpy()


def normal_at(tensor, points):
    """Sheet normal at points: the direction in which the surface prediction changes most."""
    i = np.clip((points / 2).astype(int), 0, np.array(tensor.shape[:3]) - 1)
    t = tensor[i[:, 0], i[:, 1], i[:, 2]]
    matrix = np.stack([t[:, [0, 1, 2]], t[:, [1, 3, 4]], t[:, [2, 4, 5]]], 1)
    return np.linalg.eigh(matrix)[1][:, :, 2]


# ---------------------------------------------------------------- growing

def _first_patch(surface, seed, normal, threshold):
    """A flat patch across the seed, moved onto the surface."""
    up = np.array([1.0, 0, 0])
    u = np.cross(up[::-1], normal[::-1])[::-1]
    if np.linalg.norm(u) < 0.2:
        u = np.cross(np.array([1.0, 0, 0]), normal[::-1])[::-1]
    u /= np.linalg.norm(u)
    v = np.cross(normal[::-1], u[::-1])[::-1]
    a, b = np.mgrid[-SEED_RADIUS:SEED_RADIUS + 1, -SEED_RADIUS:SEED_RADIUS + 1]
    patch = seed + NODE * (a[..., None] * v + b[..., None] * u)
    d = np.arange(-4, 4.1, 0.5)
    value = sample(surface, patch[:, :, None] + d[:, None] * normal) / 255 - 0.02 * abs(d)
    offset = gaussian_filter(d[value.argmax(2)] * (value.max(2) > threshold / 2), 1.0)
    return patch + offset[..., None] * normal


def grow(surface, seeds, normals, rings=46, reach=2.0, max_gap=1, threshold=0.6, max_stretch=1.5, freeze=10):
    """Grow all seeds together. Returns (points, filled, ring) for each, on its own CELL x CELL grid of nodes."""
    count, centre, r0 = len(seeds), CELL // 2, SEED_RADIUS
    P = np.zeros((count * CELL, CELL, 3))
    ok = np.zeros((count * CELL, CELL), bool)
    inside = np.zeros_like(ok)
    margin = FIT_RADIUS + 1
    for k, (seed, normal) in enumerate(zip(seeds, normals)):
        inside[k * CELL + margin:(k + 1) * CELL - margin, margin:-margin] = True
        s = np.s_[k * CELL + centre - r0:k * CELL + centre + r0 + 1, centre - r0:centre + r0 + 1]
        P[s] = _first_patch(surface, seed, normal, threshold)
        ok[s] = True
    gap = np.zeros(ok.shape, np.int16)            # steps since the last node that lay on a surface
    ring = gap.copy()
    d = np.arange(-reach, reach + 0.1, 0.5)
    limit = np.array(surface.shape) - 1
    for r in range(1, rings + 1):
        i, j = np.nonzero(binary_dilation(ok, _CROSS) & ~ok & inside)
        if not len(i):
            break
        Q, n, support, u, v = fit_planes(P, ok, i, j)
        k = support >= 9
        i, j, Q, n, u, v = [a[k] for a in (i, j, Q, n, u, v)]
        if not len(i):
            break
        # look for the surface along the normal, averaged over five points around the new node
        spots = np.stack([Q + a * u + b * v for a, b in ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6))], 1)
        value = sample(surface, spots[:, :, None] + d[None, None, :, None] * n[:, None, None]).mean(1) / 255
        best = (value - 0.03 * abs(d)).argmax(1)
        found = value[np.arange(len(best)), best] > threshold
        # neighbours agree on the correction
        shift, weight = np.zeros(ok.shape, np.float32), np.zeros(ok.shape, np.float32)
        shift[i, j] = np.where(found, d[best], 0)
        weight[i, j] = found + 0.05
        offset = (gaussian_filter(shift * weight, 1.2) / np.maximum(gaussian_filter(weight, 1.2), 1e-6))[i, j]
        new = Q + offset[:, None] * n
        steps = np.where(found, 0, 1 + np.stack([np.where(ok[i + a, j + b], gap[i + a, j + b], 99) for a, b in _NEIGHBOURS]).min(0))
        stretch = np.stack([np.where(ok[i + a, j + b], abs(np.linalg.norm(new - P[i + a, j + b], axis=1) - NODE), 0)
                            for a, b in _NEIGHBOURS]).max(0)
        k = (steps <= max_gap) & (stretch < max_stretch) & ((new >= 0) & (new <= limit)).all(1)
        i, j = i[k], j[k]
        if not len(i):
            break
        P[i, j] = new[k]; ok[i, j] = True; gap[i, j] = steps[k]; ring[i, j] = r
        if r % 5 == 0:                            # even out the newest rings
            y, x = np.nonzero(ok & inside & (ring > max(r - freeze, 0)))
            Q, n, support, _, _ = fit_planes(P, ok, y, x)
            k = support >= 20
            P[y[k], x[k]] = 0.6 * P[y[k], x[k]] + 0.4 * Q[k]
    cells = [np.s_[k * CELL:(k + 1) * CELL] for k in range(count)]
    return [(P[c], ok[c], ring[c]) for c in cells]


# ---------------------------------------------------------------- all sheets of a cube

def find_sheets(surface, axis, device='cpu', rounds=3, threshold=75, min_nodes=60, max_seeds=24):
    """All sheet pieces in a surface prediction (uint8), each oriented so that its normal points away from the scroll axis.

    axis: (y, x) of the scroll axis in cube coordinates; it may lie outside the cube.
    Returns a list of (points, filled, ring) node grids."""
    tensor = structure_tensor(surface, device)
    covered = np.zeros(surface.shape, bool)
    middle = np.array(surface.shape) / 2.0
    outward = middle[1:] - axis
    outward = np.r_[0, outward / max(np.linalg.norm(outward), 1e-6)]
    found = []
    for r in range(rounds):
        if r == 0:                                # one seed for every sheet crossed by the line through the middle
            t = np.arange(-0.5 * min(surface.shape), 0.5 * min(surface.shape), 1.0)
            line = middle + t[:, None] * outward
            y = gaussian_filter(sample(surface, line), 1.0)
            seeds = line[np.nonzero((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] > threshold * 0.6))[0] + 1]
        else:                                     # then wherever a surface is not covered yet, nearest to the middle first
            s = np.s_[4:-4:4, 4:-4:4, 4:-4:4]
            z = np.argwhere((surface[s] > threshold) & ~covered[s]) * 4 + 4
            if len(z) < 40:
                break
            z = z[np.argsort(np.abs(z - middle).max(1), kind='stable')]
            seeds = []
            for q in z:
                if len(seeds) >= max_seeds:
                    break
                if all(abs(q - p).max() > 40 or abs((q - p) @ normal_at(tensor, p[None].astype(float))[0]) > 9 for p in seeds):
                    seeds.append(q)
            seeds = np.array(seeds, float)
        if not len(seeds):
            continue
        normals = normal_at(tensor, seeds)
        normals *= np.where((normals @ outward) < 0, -1, 1)[:, None]
        for P, ok, ring in grow(surface, seeds, normals, threshold=0.3):
            if ok.sum() < min_nodes:
                _mark(covered, P[ok], 4)
                continue
            i = np.clip(P[ok].astype(int), 0, np.array(surface.shape) - 1)
            if covered[i[:, 0], i[:, 1], i[:, 2]].mean() > 0.9:       # already found from another seed
                continue
            y, x = np.nonzero(ok)
            s = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
            P, ok, ring = P[s], ok[s], ring[s]
            found.append((P, ok, ring))
            _mark(covered, _refine(P, ok), 4)
    return found


def _refine(P, ok):
    """Points between the nodes, three per step, for marking what a sheet covers."""
    grid = np.meshgrid(*[np.arange((k - 1) * 3 + 1) / 3 for k in ok.shape], indexing='ij')
    nearest = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    dense = np.stack([map_coordinates(P[nearest[0], nearest[1], a], grid, order=1) for a in range(3)], -1)
    return dense[map_coordinates(ok.astype(np.float32), grid, order=1) > 0.99]


# ---------------------------------------------------------------- one pixel per voxel

@nb.njit(nogil=True, parallel=True, fastmath=True, cache=True)
def _upsample(grid, step, height, width):
    channels = grid.shape[2]
    out = np.empty((height, width, channels), np.float32)
    for y in nb.prange(height):
        r = min(y // step, grid.shape[0] - 2)
        u = (y - r * step) / step
        for x in range(width):
            c = min(x // step, grid.shape[1] - 2)
            v = (x - c * step) / step
            for q in range(channels):
                out[y, x, q] = (grid[r, c, q] * (1 - v) + grid[r, c + 1, q] * v) * (1 - u) \
                    + (grid[r + 1, c, q] * (1 - v) + grid[r + 1, c + 1, q] * v) * u
    return out


def flatten(P, ok, step=NODE):
    """Node grid to one pixel per voxel: points, unit normals, mask."""
    height, width = ok.shape
    nearest = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    filled = P[nearest[0], nearest[1]]
    smooth = np.stack([gaussian_filter(filled[..., a], 1.0) for a in range(3)], -1)
    n = np.cross(np.gradient(smooth, axis=1)[..., ::-1], np.gradient(smooth, axis=0)[..., ::-1])[..., ::-1]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    packed = np.concatenate([filled, n, ok[..., None]], -1).astype(np.float64)
    out = _upsample(packed, step, (height - 1) * step + 1, (width - 1) * step + 1)
    n = out[..., 3:6]
    return out[..., :3], n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6), out[..., 6] > 0.99
