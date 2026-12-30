"""Ink for the judged regions of the 3D Ink Detection Prize: the highest third of each scroll's original scan.

    python read_judged.py OUT                          all 13 scrolls, one after another
    python read_judged.py OUT PHerc0358 PHerc1447      only these

Options after the names go to read_scroll.py unchanged, for example --workers 4. The settings are the same for every scroll.
Each file in regions/ names the scan, the z range of the judged region and the scroll axis, both in the coordinates of that scan.
Run the same command again to continue an interrupted job."""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    out, rest = sys.argv[1], sys.argv[2:]
    names = []
    while rest and not rest[0].startswith('-'):
        names.append(rest.pop(0))
    files = {os.path.basename(f)[:-5]: f for f in sorted(glob.glob(os.path.join(HERE, 'regions', '*.json')))}
    unknown = [name for name in names if name not in files]
    if unknown:
        sys.exit(f'no region file for {", ".join(unknown)}; there are {", ".join(files)}')
    for name in names or files:
        region = json.load(open(files[name]))
        low, high = region['z']
        print(f'{name}: z {low} to {high} of {region["volume"]}, about {region["cubes"]} cubes hold papyrus', flush=True)
        done = subprocess.run([sys.executable, os.path.join(HERE, 'read_scroll.py'), region['volume'], os.path.join(out, name),
                               '--umbilicus', files[name], '--z', str(low), str(high), *rest])
        if done.returncode:
            sys.exit(done.returncode)


if __name__ == '__main__':
    main()
