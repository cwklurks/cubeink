"""Read cubes of a public scan over https, and blend finished cubes into a new OME-Zarr."""
import collections
import concurrent.futures as cf
import json
import os
import threading

import numpy as np
import urllib3


class Volume:
    """Level 0 of a public uint8 scan, fetched chunk by chunk into a bounded cache.

    Reads both kinds in the open data bucket: uncompressed OME-Zarr v2 (names ending in .zarr), and the compressed
    v3 copies (names ending in .vcd3d.zarr), which hold many small chunks in one file and are read by byte range."""

    def __init__(self, url, cache_mb=1500, threads=32):
        self.url = url.rstrip('/')
        if not self.url.endswith('/0'):
            self.url += '/0'
        retry = urllib3.Retry(6, backoff_factor=0.4, status_forcelist=[500, 502, 503, 504])
        self.http = urllib3.PoolManager(maxsize=threads, block=True, timeout=40, retries=retry)
        self.shard = None
        answer = self.http.request('GET', self.url + '/.zarray')
        if answer.status == 200:
            meta = json.loads(answer.data)
            if meta['compressor'] is not None or meta['dtype'] != '|u1':
                raise ValueError('only uncompressed uint8 volumes and vcd3d copies are supported')
            self.shape, self.chunks = tuple(meta['shape']), tuple(meta['chunks'])
            self.separator = meta.get('dimension_separator', '.')
        else:
            self._open_shards()
        self.cache, self.lock = collections.OrderedDict(), threading.Lock()
        self.capacity = max(cache_mb * 2 ** 20 // int(np.prod(self.chunks)), 1)
        self.pool = cf.ThreadPoolExecutor(threads)

    def _open_shards(self):
        answer = self.http.request('GET', self.url + '/zarr.json')
        if answer.status != 200:
            raise OSError(f'{self.url}: status {answer.status}')
        meta = json.loads(answer.data)
        shard = meta['codecs'][0]
        inner = shard['configuration']
        if (meta['data_type'] != 'uint8' or shard['name'] != 'sharding_indexed' or inner['index_location'] != 'end'
                or [c['name'] for c in inner['codecs']] != ['bytes', 'vc-delta3d']):
            raise ValueError('only uncompressed uint8 volumes and vcd3d copies are supported')
        self.shape, self.chunks = tuple(meta['shape']), tuple(inner['chunk_shape'])
        self.shard = tuple(n // c for n, c in zip(meta['chunk_grid']['configuration']['chunk_shape'], self.chunks))
        self.indexes, self.index_locks = {}, collections.defaultdict(threading.Lock)

    def _index(self, shard):
        """Offset and length of every chunk in one shard file, or None when the file does not exist."""
        with self.lock:
            lock = self.index_locks[shard]
        with lock:
            if shard not in self.indexes:
                size = 16 * int(np.prod(self.shard)) + 4       # two 8-byte numbers for each chunk, and a checksum
                answer = self.http.request('GET', '/'.join(map(str, (self.url, 'c') + shard)), headers={'Range': f'bytes=-{size}'})
                if answer.status in (403, 404):
                    self.indexes[shard] = None
                elif answer.status == 206 and len(answer.data) == size:
                    self.indexes[shard] = np.frombuffer(answer.data[:-4], '<u8').reshape(self.shard + (2,))
                else:
                    raise OSError(f'{self.url}: status {answer.status}')
        return self.indexes[shard]

    def _fetch(self, key):
        """The bytes of one chunk, decoded, or None when it is not stored (outside the scroll)."""
        if self.shard is None:
            answer = self.http.request('GET', self.url + '/' + self.separator.join(map(str, key)))
            if answer.status in (403, 404):
                return None
            if answer.status != 200:
                raise OSError(f'{self.url}: status {answer.status}')
            return answer.data
        import vc_delta3d

        shard = tuple(k // n for k, n in zip(key, self.shard))
        index = self._index(shard)
        if index is None:
            return None
        offset, length = (int(v) for v in index[tuple(k % n for k, n in zip(key, self.shard))])
        if offset == 2 ** 64 - 1:
            return None
        answer = self.http.request('GET', '/'.join(map(str, (self.url, 'c') + shard)), headers={'Range': f'bytes={offset}-{offset + length - 1}'})
        if answer.status != 206 or len(answer.data) != length:
            raise OSError(f'{self.url}: status {answer.status}')
        return vc_delta3d.decompress(bytes(answer.data), int(np.prod(self.chunks)))

    def _chunk(self, key):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        raw = self._fetch(key)
        data = np.zeros(self.chunks, np.uint8) if raw is None else np.frombuffer(raw, np.uint8).reshape(self.chunks)
        with self.lock:
            self.cache[key] = data
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return data

    def box(self, origin, size):
        """The cube of the given size at origin (z, y, x); zeros outside the volume."""
        out = np.zeros((size,) * 3, np.uint8)
        first = [max(o, 0) // c for o, c in zip(origin, self.chunks)]
        last = [(min(o + size, n) - 1) // c for o, n, c in zip(origin, self.shape, self.chunks)]
        keys = [(a, b, c) for a in range(first[0], last[0] + 1) for b in range(first[1], last[1] + 1) for c in range(first[2], last[2] + 1)]
        for key, data in zip(keys, self.pool.map(self._chunk, keys)):
            start = [k * c for k, c in zip(key, self.chunks)]
            lo = [max(s, o) for s, o in zip(start, origin)]
            hi = [min(s + c, o + size, n) for s, c, o, n in zip(start, self.chunks, origin, self.shape)]
            out[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, origin))] = data[tuple(slice(a - s, b - s) for a, b, s in zip(lo, hi, start))]
        return out


class Blend:
    """Weighted mean of overlapping cubes, written block by block to an OME-Zarr as soon as no more cubes touch a block.

    Voxels hold 1-255 for ink probability 0-1, and 0 where nothing was read. A restarted job skips finished blocks."""

    BLOCK = 128

    def __init__(self, folder, shape, cubes, size, finished=()):
        self.folder, self.shape, self.size = folder, shape, size
        self.sums, self.left = {}, collections.Counter()
        os.makedirs(os.path.join(folder, '0'), exist_ok=True)
        array = dict(chunks=[self.BLOCK] * 3, compressor=None, dtype='|u1', fill_value=0, filters=None, order='C',
                     shape=list(shape), zarr_format=2, dimension_separator='/')
        json.dump(array, open(os.path.join(folder, '0', '.zarray'), 'w'))
        json.dump(dict(zarr_format=2), open(os.path.join(folder, '.zgroup'), 'w'))
        for cube in cubes:
            self.left.update(self._blocks(cube))
        open_cubes = collections.Counter(self.left)
        for cube in finished:
            open_cubes.subtract(self._blocks(cube))
        self.left = {k: v for k, v in self.left.items() if open_cubes[k] > 0}
        self.todo = [cube for cube in cubes if any(k in self.left for k in self._blocks(cube))]

    def _blocks(self, cube):
        r = [range(a // self.BLOCK, (a + self.size - 1) // self.BLOCK + 1) for a in cube]
        return [(i, j, k) for i in r[0] for j in r[1] for k in r[2]]

    def add(self, cube, total=None, weight=None):
        """Add one read cube, or only count it when there was nothing to read in it."""
        n = self.BLOCK
        for block in self._blocks(cube):
            if block not in self.left:
                continue
            if total is not None:
                lo = [max(b * n, o) for b, o in zip(block, cube)]
                hi = [min((b + 1) * n, o + self.size) for b, o in zip(block, cube)]
                inside = tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, cube))
                if weight[inside].any():
                    at = tuple(slice(a - b * n, c - b * n) for a, c, b in zip(lo, hi, block))
                    sums = self.sums.setdefault(block, np.zeros((2, n, n, n), np.float32))
                    sums[(0,) + at] += total[inside]
                    sums[(1,) + at] += weight[inside]
            self.left[block] -= 1
            if not self.left[block] and block in self.sums:
                self._write(block, *self.sums.pop(block))

    def _write(self, block, total, weight):
        value = np.where(weight > 0, np.clip(np.rint(255 * total / np.maximum(weight, 1e-6)), 1, 255), 0).astype(np.uint8)
        path = os.path.join(self.folder, '0', *map(str, block))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        value.tofile(path + '.part')
        os.replace(path + '.part', path)
