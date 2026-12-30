"""Draw a result of read_scroll.py along a surface, as a flat picture.

    python picture.py OUT SURFACE PICTURE.png

OUT        the folder written by read_scroll.py
SURFACE    a segment in the public tifxyz format: a folder with x.tif, y.tif, z.tif and meta.json
PICTURE    brighter means more ink; dark red is paper that was not read

The tool itself never sees the surface. It is only used here to choose which voxels to show."""
import argparse
import json
import os

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, median_filter

BLOCK = 128
STAY = 0.004             # how strongly the shown depth stays near the surface, a voxel


def load_surface(folder, every):
    """Points (z, y, x), unit normals and a mask, one pixel for every EVERY voxels."""
    grid = [tifffile.imread(os.path.join(folder, f'{k}.tif')).astype(np.float32) for k in 'zyx']
    step = 1 / json.load(open(os.path.join(folder, 'meta.json')))['scale'][0]
    valid = np.all([g > 0 for g in grid], axis=0)
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    at = np.meshgrid(*(np.arange(0, (n - 1) * step + 1e-6, every) / step for n in valid.shape), indexing='ij')
    points = np.stack([map_coordinates(g[tuple(nearest)], at, order=1) for g in grid], -1)
    mask = map_coordinates(valid.astype(np.float32), at, order=1) > 0.999
    smooth = np.stack([gaussian_filter(points[..., k], step / every) for k in range(3)], -1)
    normals = np.cross(np.gradient(smooth, axis=1), np.gradient(smooth, axis=0))
    return points, normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6), mask


class Result:
    """Nearest-voxel lookup in the ink volume; 0 where nothing was read."""

    def __init__(self, folder):
        self.folder, self.blocks = os.path.join(folder, '0'), {}

    def block(self, key):
        if key not in self.blocks:
            path = os.path.join(self.folder, *map(str, key))
            self.blocks[key] = np.fromfile(path, np.uint8).reshape([BLOCK] * 3) if os.path.exists(path) else None
        return self.blocks[key]

    def __call__(self, points):
        voxel = np.rint(points).astype(np.int64)
        keys, which = np.unique(voxel // BLOCK, axis=0, return_inverse=True)
        order = np.argsort(which.ravel(), kind='stable')
        ends = np.cumsum(np.bincount(which.ravel(), minlength=len(keys)))
        out = np.zeros(len(voxel), np.uint8)
        for key, index in zip(keys, np.split(order, ends[:-1])):
            block = self.block(tuple(int(k) for k in key))
            if block is not None:
                out[index] = block[tuple((voxel[index] - key * BLOCK).T)]
        return out


def draw(result, points, normals, mask, reach, every):
    """Ink probability and what was read. The depth shown is where the result holds a sheet, smooth over the surface."""
    depths = np.arange(-reach, reach + 1)
    values = np.zeros((len(depths),) + mask.shape, np.uint8)
    for layer, d in zip(values, depths):
        layer[mask] = result(points[mask] + d * normals[mask])
    found = np.stack([gaussian_filter((v > 0).astype(np.float32), 16 / every) - STAY * abs(d) for v, d in zip(values, depths)])
    best = found.argmax(0)
    best = np.rint(gaussian_filter(median_filter(best, 9 * 4 // every).astype(np.float32), 16 / every)).astype(int)
    best = np.clip(best, 1, len(depths) - 2)
    near = np.stack([np.take_along_axis(values, (best + k)[None], 0)[0] for k in (-1, 0, 1)]).astype(np.float32)
    count = (near > 0).sum(0)
    return near.sum(0) / np.maximum(count, 1) / 255, count > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out')
    parser.add_argument('surface')
    parser.add_argument('picture')
    parser.add_argument('--every', type=int, default=4, help='voxels a pixel')
    parser.add_argument('--reach', type=int, default=8, help='voxels to look on either side of the surface')
    parser.add_argument('--turn', type=int, default=0, help='quarter turns, counterclockwise')
    args = parser.parse_args()
    points, normals, mask = load_surface(args.surface, args.every)
    ink, read = draw(Result(args.out), points, normals, mask, args.reach, args.every)
    grey = 0.1 + 0.9 * np.clip((ink - 0.2) / 0.5, 0, 1)
    picture = np.where(read[..., None], grey[..., None], np.where(mask[..., None], [0.25, 0.12, 0.12], 0.0))
    Image.fromarray((np.rot90(picture, args.turn) * 255).astype(np.uint8)).save(args.picture)
    print(f'{args.picture}: {picture.shape[1]} x {picture.shape[0]} pixels, {read[mask].mean():.1%} of the surface was read')


if __name__ == '__main__':
    main()
