"""Fetch the published models at fixed versions into models/ and check every file. About 2 GB."""
import hashlib
import os
import sys
import urllib.request

HUB = 'https://huggingface.co/{repo}/resolve/{version}/{name}'
M7 = ('scrollprize/surface_m7_nnunet', 'cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20')          # Apache-2.0
FILES = [
    (*M7, 'plans.json', 'm7/plans.json', '5358b6973982815b727384d8ed3d6ef86db047c07ff00d85f8ae390f07c49fbc'),
    (*M7, 'fold_0/checkpoint_best.pth', 'm7/fold_0/checkpoint_best.pth', '17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e'),
    ('sgoutteb/argus-v3-rot', '1bfce9584be35c6facbca9ba9c379af13e0f78bf', 'argus-v3-rot.pth', 'argus-v3-rot.pth',  # MIT
     '660e45888df894d680213d2d08d3d2caece81e0a9bfdbf40ebaff3114662e070'),
    ('domenicor046/reader-v3', 'aee1d64bced4eb35546348f3d276b9e2a0b99c46', 'reader-v3.pth', 'reader-v3.pth',      # MIT
     'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'),
    ('domenicor046/reader-v4', '56c942feb458384fc0c7848934f67f3c6d393aaf', 'reader-v4.pth', 'reader-v4.pth',      # MIT
     'd3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb'),
    ('https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023', None,      # CC BY-NC 4.0
     'studio-softloss-20261023-ema.safetensors', 'studio-softloss.safetensors', '96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90'),
]


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    for repo, version, name, target, expected in FILES:
        path = os.path.join(folder, target)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print('downloading', repo, name, flush=True)
            url = HUB.format(repo=repo, version=version, name=name) if version else f'{repo}/{name}'
            urllib.request.urlretrieve(url, path + '.part')
            if digest(path + '.part') != expected:
                sys.exit(f'{path}.part does not match the published file')
            os.replace(path + '.part', path)
        elif digest(path) != expected:
            sys.exit(f'{path} does not match the published file')
        print('ok', target, flush=True)


if __name__ == '__main__':
    main()
