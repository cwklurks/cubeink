"""Ink for a scan, or a part of it, cube by cube. Every cube is read alone; overlapping cubes are only averaged afterwards.

    python read_scroll.py VOLUME OUT --umbilicus FILE --z 8000 8800 --y 3000 3800 --x 2600 3400

VOLUME     url of a public scan (.zarr, uncompressed uint8)
OUT        folder for the result, an OME-Zarr of ink probability (1-255; 0 where nothing was read)
umbilicus  json with the scroll axis: a list of points {"z", "y", "x"}, or {"control_points": [...]}

Run the same command again to continue an interrupted job."""
import argparse
import collections
import concurrent.futures as cf
import json
import multiprocessing
import os
import sys
import time

import numpy as np

CUBE = 256               # voxels a side: 2.4 mm at 9.4 micrometres, 2.2 mm at 8.6
HERE = os.path.dirname(os.path.abspath(__file__))


def load_axis(path):
    """The scroll axis as a function of z."""
    points = json.load(open(path))
    points = points.get('control_points', points) if isinstance(points, dict) else points
    points = np.array(sorted((p['z'], p['y'], p['x']) for p in points), float)
    return lambda z: np.array([np.interp(z, points[:, 0], points[:, k]) for k in (1, 2)])


def cube_origins(low, high, shape, stride):
    starts = [sorted({min(max(p, 0), n - CUBE) for p in range(a, max(b - CUBE, a) + stride, stride)}) for a, b, n in zip(low, high, shape)]
    return [(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]]


def load_reader(options, number=None):
    """The models, ready to read cubes. A worker process gives its number, which also picks its graphics card."""
    import torch

    from cubeink.models import SurfaceModel, load_ink_model
    from cubeink.reader import CubeReader

    if number is not None:
        torch.cuda.set_device(number % torch.cuda.device_count())
    if options.gpu_gb:
        torch.cuda.set_per_process_memory_fraction(options.gpu_gb * 2 ** 30 / torch.cuda.get_device_properties(None).total_memory)
    return CubeReader(SurfaceModel(os.path.join(options.models, 'm7')), [load_ink_model(name, options.models, options.villa) for name in options.readers])


def start_worker(options, numbers):
    global worker_reader
    worker_reader = load_reader(options, numbers.get())


def read_in_worker(ct, axis):
    """Only the voxels that were read are sent back: most of a cube is not."""
    total, weight = worker_reader(ct, axis)
    read = weight > 0
    return np.packbits(read), total[read], weight[read]


def unpack(packed, total, weight):
    read = np.unpackbits(packed).astype(bool).reshape((CUBE,) * 3)
    out = np.zeros((2,) + read.shape, np.float32)
    out[0][read], out[1][read] = total, weight
    return out


def read_cubes(cubes, volume, axis, options):
    """Read cubes, several at a time, and give the results in the order of the cubes: (cube, None) outside the scroll, else (cube, (total, weight))."""
    if options.workers > 1:
        context = multiprocessing.get_context('spawn')
        numbers = context.Queue()
        for number in range(options.workers):
            numbers.put(number)
        readers = cf.ProcessPoolExecutor(options.workers, context, start_worker, (options, numbers))
        submit = lambda ct, centre: readers.submit(read_in_worker, ct, centre)
        finish = lambda result: unpack(*result)
    else:
        reader = load_reader(options)
        readers = cf.ThreadPoolExecutor(1)
        submit = lambda ct, centre: readers.submit(reader, ct, centre)
        finish = lambda result: result

    def read(cube):
        ct = volume.box(cube, CUBE)
        if (ct > 0).mean() < 0.05:
            return None
        return finish(submit(ct, axis(cube[0] + CUBE / 2) - np.array(cube[1:])).result())

    ahead = 2 * options.workers                              # half of them being read, the other half being fetched
    with readers, cf.ThreadPoolExecutor(ahead) as pool:
        waiting = collections.deque()
        for cube in cubes:
            waiting.append((cube, pool.submit(read, cube)))
            if len(waiting) > ahead:
                first, result = waiting.popleft()
                yield first, result.result()
        for first, result in waiting:
            yield first, result.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('volume')
    parser.add_argument('out')
    parser.add_argument('--umbilicus', required=True)
    for k in 'zyx':
        parser.add_argument(f'--{k}', type=int, nargs=2, metavar=('FROM', 'TO'))
    parser.add_argument('--stride', type=int, default=192)
    parser.add_argument('--models', default=os.path.join(HERE, 'models'))
    parser.add_argument('--villa', default=os.path.join(HERE, 'villa'))
    parser.add_argument('--readers', nargs='+', default=['argus-v3-rot', 'studio-softloss'], help='ink models to use, averaged: names of files in the models folder')
    parser.add_argument('--workers', type=int, default=1, help='cubes to read at the same time, each in its own process with its own copy of the models')
    parser.add_argument('--gpu-gb', type=float, default=0, help='use at most this much graphics memory for each worker (default: no limit)')
    args = parser.parse_args()

    from cubeink.volume import Blend, Volume

    volume = Volume(args.volume)
    low = [getattr(args, k)[0] if getattr(args, k) else 0 for k in 'zyx']
    high = [getattr(args, k)[1] if getattr(args, k) else n for k, n in zip('zyx', volume.shape)]
    job = dict(volume=args.volume, low=low, high=high, stride=args.stride, readers=args.readers)
    os.makedirs(args.out, exist_ok=True)
    job_file, log_file = os.path.join(args.out, 'job.json'), os.path.join(args.out, 'log.jsonl')
    if os.path.exists(job_file) and json.load(open(job_file)) != job:
        sys.exit(f'{args.out} holds a different job; use another folder')
    json.dump(job, open(job_file, 'w'))
    finished = []
    if os.path.exists(log_file):
        finished = sorted({tuple(json.loads(line)['cube']) for line in open(log_file) if line.endswith('\n')})

    cubes = cube_origins(low, high, volume.shape, args.stride)
    blend = Blend(args.out, volume.shape, cubes, CUBE, finished)
    print(f'{len(cubes)} cubes, {len(blend.todo)} to do', flush=True)
    if not blend.todo:
        return
    axis = load_axis(args.umbilicus)
    start = time.time()
    with open(log_file, 'a') as log:
        for i, (cube, result) in enumerate(read_cubes(blend.todo, volume, axis, args)):
            ink = 0.0
            if result is None:                               # outside the scroll
                blend.add(cube)
            else:
                total, weight = result
                blend.add(cube, total, weight)
                read = weight > 0
                ink = float((total[read] / weight[read] > 0.5).mean()) if read.any() else 0.0
            log.write(json.dumps(dict(cube=[int(v) for v in cube], ink=round(ink, 4))) + '\n')
            log.flush()
            if i < 3 or i % 25 == 24:
                print(f'{i + 1}/{len(blend.todo)} cubes, {(time.time() - start) / (i + 1):.1f} s each so far, ink on {ink:.1%} of this one', flush=True)


if __name__ == '__main__':
    main()
