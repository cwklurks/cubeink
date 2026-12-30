"""The scroll axis of a scan for which none is published, estimated from public data.

    python make_axis.py OUT                       PHerc 0191, 0257, 1218, 1447, 1545 as used in regions/, and 0268 (see below)
    python make_axis.py OUT PHerc0268             only this one

Every 160th slice of the published m7 surface prediction holds the outlines of the sheets. Each short piece of outline votes
for the points its layer curls round: a layer that lies across the line to a point speaks for it, one that points at it speaks
against. The votes of all slices are joined along the height, so that the axis moves smoothly. The settings are the same for
every scroll. They were chosen by comparing with the published axes of eight scrolls (0343, 0211, 0358, 1203, 0125, 0800, 0813,
0826), including their highest thirds. For PHerc 0268 the estimate is wrong in the upper part of the judged region, so regions/ holds an axis placed by
hand there (see the README). No ink is used. Needs no graphics card, about 1 GB of memory and 15 seconds a scroll."""
import concurrent.futures as cf
import json
import os
import struct
import sys

import numpy as np
import urllib3
from numba import njit
from scipy import ndimage
from scipy.signal import fftconvolve

BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
SCANS = {
    'PHerc0191': '20250821151635-9.362um-1.2m-113keV-masked.zarr',
    'PHerc0257': '20250821151750-9.362um-1.2m-113keV-masked.zarr',
    'PHerc0268': '20251110183117-8.640um-1.2m-116keV-masked.zarr',
    'PHerc1218': '20250521120456-8.640um-1.2m-116keV-masked.zarr',
    'PHerc1447': '20250521151220-8.640um-1.2m-116keV-masked.zarr',
    'PHerc1545': '20250821151648-9.362um-1.2m-113keV-masked.zarr',
}
OUTLINES = '{}-surface-20260413222639-surface-m7-L0-th0.2.normal-grids'
STEP = 160               # height between two slices, voxels
CELL = 32                # the scan mask is level 5 of the scan: one cell is 32 voxels; votes are kept at half of that
PAPYRUS = 12             # brightness above which a cell counts as papyrus
RADII = (10, 22, 40)     # reach of the votes, cells
RADIUS_WEIGHTS = (1.0, 1.0, 0.3)
GAIN = 19.0              # weight of the votes
PRIOR = 18.0             # pull towards the middle of the outlines, cells
SMOOTH = 1.8             # how far the axis may move from slice to slice, vote cells
ENDS = 0.65              # slices with less papyrus than this share of a full one count less

http = urllib3.PoolManager(maxsize=16, block=True, timeout=60, retries=urllib3.Retry(6, backoff_factor=0.4, status_forcelist=[500, 502, 503, 504]))


def fetch(url, missing_ok=False):
    answer = http.request('GET', url)
    if missing_ok and answer.status in (403, 404):
        return None
    if answer.status != 200:
        raise OSError(f'{url}: status {answer.status}')
    return answer.data


def coarse_scan(url):
    """Level 5 of the scan as one array."""
    meta = json.loads(fetch(f'{url}/5/.zarray'))
    shape, chunks, separator = meta['shape'], meta['chunks'], meta.get('dimension_separator', '.')
    out = np.zeros(shape, np.uint8)

    def load(key):
        raw = fetch(f'{url}/5/' + separator.join(map(str, key)), missing_ok=True)
        if raw is not None:
            at = out[tuple(slice(k * c, k * c + c) for k, c in zip(key, chunks))]
            at[:] = np.frombuffer(raw, np.uint8).reshape(chunks)[tuple(slice(0, n) for n in at.shape)]

    with cf.ThreadPoolExecutor(16) as pool:
        list(pool.map(load, np.ndindex(*[-(-n // c) for n, c in zip(shape, chunks)])))
    return out


@njit(cache=True)
def _decode(raw, at, count, end):
    points, starts, q = np.empty(((end - at - 12 * count) // 2 + count, 2), np.int32), np.empty(count + 1, np.int32), 0
    number = lambda j: (int(raw[j]) << 24) + (int(raw[j + 1]) << 16) + (int(raw[j + 2]) << 8) + int(raw[j + 3])
    for i in range(count):
        starts[i] = q
        x, y, size = number(at), number(at + 4), number(at + 8)
        at += 12
        points[q] = x, y
        q += 1
        for j in range(at, at + size, 2):
            x += np.int8(raw[j])
            y += np.int8(raw[j + 1])
            points[q] = x, y
            q += 1
        at += size
    starts[count] = q
    if at != end or q != len(points):
        raise ValueError('damaged outline file')
    return points, starts


def outlines(url, z):
    """Points (x, y) of all outlines in one slice, and where each outline starts."""
    raw = fetch(f'{url}/xy/{z:06d}.grid')
    if not raw:
        return np.empty((0, 2), np.int32), np.zeros(1, np.int32)
    head = struct.unpack_from('>13I', raw)
    if head[0] != 0x56434753 or head[1] != 3 or head[11] + head[12] != len(raw):
        raise ValueError(f'unknown outline file at z {z}')
    return _decode(np.frombuffer(raw, np.uint8), head[10], head[8], head[11])


def directions(points, starts, shape):
    """Mean direction across the layers in every cell, as a complex number of twice its angle."""
    inner = np.ones(len(points), bool)
    inner[starts[1:] - 1] = False
    start = points[inner]
    step = points[np.flatnonzero(inner) + 1] - start
    u = step[:, 0] + 1j * step[:, 1]
    across = -(u * u) / (abs(u) ** 2 + 1e-9)
    cell = np.floor((start + 0.5 * step + 0.5) / CELL).astype(int)
    h, w = shape
    flat = cell[:, 0].clip(0, w - 1) + w * cell[:, 1].clip(0, h - 1)
    total = np.bincount(flat, across.real, minlength=h * w) + 1j * np.bincount(flat, across.imag, minlength=h * w)
    return (total / (0.5 + np.bincount(flat, minlength=h * w))).astype(np.complex64).reshape(h, w)


def vote_kernel(radius):
    w = round(radius * 2.6)
    y, x = np.mgrid[-w:w + 1, -w:w + 1].astype(np.float32)
    d2 = x * x + y * y
    weight = np.exp(-d2 / (2.0 * radius * radius)) / (1 + np.sqrt(d2) / radius)
    return ((x - 1j * y) ** 2 / (d2 + 1.0) * (weight / weight.sum())).astype(np.complex64)


def make_axis(scan, outline_url, height_of_scan):
    """Points (z, x, y) of the axis, in voxels of the full scan. scan: level 5 of it."""
    slices = np.arange(16, height_of_scan - 1, STEP)
    papyrus = (scan[slices // CELL] > PAPYRUS).sum((1, 2))
    slices = slices[papyrus >= max(650, 0.16 * papyrus.max())]
    kernels = [vote_kernel(float(r)) for r in RADII]
    with cf.ThreadPoolExecutor(8) as pool:
        lines = list(pool.map(lambda z: outlines(outline_url, int(z)), slices))
    height, middle, count, depth, votes = [], [], [], [], []
    for z, (points, starts) in zip(slices, lines):
        mask = scan[z // CELL] > PAPYRUS
        if len(points) < 500:
            continue
        cell = np.clip((points + 0.5).astype(int) // CELL, 0, np.array(mask.shape[::-1]) - 1)
        inside = mask[cell[:, 1], cell[:, 0]]
        if inside.sum() < 500:
            continue
        field = directions(points, starts, mask.shape)
        height.append(z)
        middle.append(np.median(points[inside], axis=0))
        count.append(mask.sum())
        depth.append(ndimage.distance_transform_edt(mask)[::2, ::2])
        votes.append([fftconvolve(field, k, mode='same').real[::2, ::2] for k in kernels])
    height, middle, count = np.array(height, float), np.array(middle), np.array(count, float)
    depth, votes = np.array(depth, np.float16).astype(np.float32), np.array(votes, np.float16).astype(np.float32)

    middle = ndimage.gaussian_filter1d(middle, 2.1, axis=0, mode='nearest')
    full_slice = np.clip(count / np.percentile(count, 70), 0.001, 1)
    y, x = np.mgrid[:votes.shape[2], :votes.shape[3]].astype(np.float32) * 2 * CELL + 15.5
    weights = np.array(RADIUS_WEIGHTS, np.float32)
    score = GAIN * np.einsum('ijkl,j->ikl', votes, weights / weights.sum())
    score -= ((middle[:, 0, None, None] - x) ** 2 + (middle[:, 1, None, None] - y) ** 2) / (2 * (PRIOR * CELL) ** 2)
    score -= np.clip((8 - depth) / 5, 0, 2) ** 2 * 1.2                         # not at the very edge of the papyrus
    score *= np.minimum(full_slice / ENDS, 1.0)[:, None, None] ** 2
    score[score < -40] = -40
    score -= score.max(axis=(1, 2), keepdims=True)
    here, joint = np.exp(score).astype(np.float32), score.copy()
    for order in (range(len(score)), range(len(score) - 1, -1, -1)):          # what the slices below say, then those above
        before = None
        for i in order:
            if before is None:
                message = here[i].copy()
            else:
                reach = SMOOTH * np.sqrt(np.clip(abs(height[i] - height[before]) / STEP, 0.5, 15))
                message = ndimage.gaussian_filter(message, reach, mode='constant', truncate=3.5)
                message /= max(1e-12, message.max())
                joint[i] += np.log(np.maximum(message, 1e-26))
                message *= here[i]
            before = i
    chance = np.exp(joint - joint.max(axis=(1, 2), keepdims=True))
    chance /= chance.sum(axis=(1, 2), keepdims=True)
    return np.column_stack([height, np.einsum('ijk,jk->i', chance, x), np.einsum('ijk,jk->i', chance, y)])


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    out, names = sys.argv[1], sys.argv[2:] or list(SCANS)
    os.makedirs(out, exist_ok=True)
    for name in names:
        url = f'{BUCKET}/{name}/volumes/{SCANS[name]}'
        outline_url = f'{BUCKET}/{name}/representations/predictions/surfaces/' + OUTLINES.format(SCANS[name][:14])
        slices = json.loads(fetch(f'{url}/0/.zarray'))['shape'][0]
        path = make_axis(coarse_scan(url), outline_url, slices)
        points = [dict(z=int(z), y=round(float(y), 2), x=round(float(x), 2)) for z, x, y in path]
        json.dump(dict(scan=SCANS[name], control_points=points), open(os.path.join(out, name + '.json'), 'w'), indent=1)
        print(f'{name}: {len(points)} points, z {points[0]["z"]} to {points[-1]["z"]}', flush=True)


if __name__ == '__main__':
    main()
