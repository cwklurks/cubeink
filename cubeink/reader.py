"""One cube of CT in, ink probability for the same cube out."""
import numba as nb
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .models import LAYERS
from .sheets import find_sheets, flatten, sample

SHIFT = -3.0             # centre of the 17 layers relative to the surface found by m7, voxels along the outward normal
THICKNESS = 3            # ink is written back this many voxels to each side of the sheet
BORDER = 24              # weights fall to zero over this many pixels towards the edge of a sheet piece


@nb.njit(nogil=True, fastmath=True, cache=True)
def _write_back(total, weight, points, normals, ink, w, thickness):
    size = total.shape
    for i in range(len(points)):
        for d in range(-thickness, thickness + 1):
            a = int(round(points[i, 0] + d * normals[i, 0]))
            b = int(round(points[i, 1] + d * normals[i, 1]))
            c = int(round(points[i, 2] + d * normals[i, 2]))
            if 0 <= a < size[0] and 0 <= b < size[1] and 0 <= c < size[2]:
                total[a, b, c] += w[i] * ink[i]
                weight[a, b, c] += w[i]


def flat_sheets(ct, surface, axis, device):
    """Find the sheets of a cube and flatten each one. Needs no ink model.

    Gives for each sheet: 17 layers (uint8), its points and normals in the cube, where it is papyrus, and its weight."""
    depth = np.arange(-(LAYERS // 2), LAYERS // 2 + 1)[::-1]           # from the written side inwards, as in the readers' training
    for nodes, filled, _ in find_sheets(surface, np.asarray(axis, float), device):
        points, normals, mask = flatten(nodes, filled)
        layers = sample(ct, points[None] + (depth + SHIFT)[:, None, None, None] * normals[None], clamp=True)
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        layers = np.clip(np.rint(layers[:, nearest[0], nearest[1]]), 0, 255).astype(np.uint8)
        border = np.minimum(distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] / BORDER, 1) * mask
        yield layers, points, normals, mask, border.astype(np.float32)


def average(pages):
    """Mean of several readers in log odds, so that a sure reader counts for more than a hesitant one."""
    if len(pages) == 1:
        return pages[0]
    p = np.clip(np.stack(pages), 0.01, 0.99)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)).mean(0)))


class CubeReader:
    """reader = CubeReader(surface_model, [ink_model, ...]); total, weight = reader(ct, axis)

    ct: uint8 cube, at most 2.5 mm a side. axis: (y, x) of the scroll axis in cube coordinates, used only to tell which side
    of a sheet is written. Ink probability is total / weight where weight > 0. Several ink models are averaged sheet by sheet."""

    def __init__(self, surface_model, ink_models):
        self.surface_model, self.ink_models = surface_model, ink_models
        self.device = ink_models[0].device

    @torch.inference_mode()
    def __call__(self, ct, axis):
        surface = self.surface_model(ct)
        if self.device == 'cuda':
            torch.cuda.empty_cache()                       # the two steps need very different block sizes
        result = self.read(ct, flat_sheets(ct, surface, axis, self.device))
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        return result

    def read(self, ct, sheets):
        total, weight = np.zeros(ct.shape, np.float32), np.zeros(ct.shape, np.float32)
        for layers, points, normals, mask, border in sheets:
            pages, read = zip(*[model.page(layers, mask) for model in self.ink_models])
            m = mask & np.all(read, axis=0)
            if m.any():
                _write_back(total, weight, points[m], normals[m], average(pages)[m], border[m], THICKNESS)
        return total, weight
