# Cube reader: ink from one small cube of a scan

Give it a cube of a scroll scan, at most 2.4 mm a side, and it returns the ink inside it, in 3D. It needs no prepared surface of the papyrus. From outside the cube it uses only the position of the scroll's centre.

Its most readable result inside a judged region of the 3D Ink Detection Prize is on PHerc 257: AUC 0.933 on two lines read by papyrologists, on a page the author had seen before. On PHerc 1218, a page new to it, it gets AUC 0.922. A high score does not always mean readable text: on that second page only 5 of 13 letters are clear.

I built this because I'd seen discourse on Twitter about it, and I felt that through experimentation, I had a chance at preserving history.

Weights and settings are the same for every scroll. Not everything was automatic: most tests below used an existing surface to choose the cubes and to show the result, and the scroll axis of PHerc 268 was placed by hand.

## How it works

A scan is a 3D grid of voxels (volume pixels), here 8.6 or 9.4 µm wide. z counts the slices along the scroll. The judged region of a scroll is its highest third in z.

1. m7, the surface model of the Vesuvius Challenge team, marks the papyrus surface inside the cube.
2. `cubeink/sheets.py` grows separate sheets from it, each a small grid that stops where the prediction ends. This is meant to keep touching sheets apart, but can fail in crushed papyrus.
3. Each sheet is flattened into 17 layers, from the outside of the scroll inwards, the order in which the readers find known text. The scroll axis (or umbilicus), the scroll's centre in each slice, tells which side is outside.
4. Two published ink readers, Argus-v3-rot and Studio soft-loss, read the layers. Their ink probabilities p are averaged as log odds, log(p / (1 − p)).
5. The ink is written back to its place in the cube.

`read_scroll.py` runs this over any part of a public scan. Every cube is read alone; overlapping cubes are averaged afterwards. Nothing was trained for this: [TRAINING.md](TRAINING.md) lists what the published models were trained on.

## Results

- **AUC** compares ink with blank pixels: 1.000 is perfect, 0.500 is chance. **Near strokes** is the AUC with only the blank pixels within 0.6 mm of a stroke, which is harder.
- **Ink found** is the share of the ink that is marked when 1% of the blank papyrus is let through.
- **Pass marks** were written down before the runs on PHerc 257, 1218, 125 and the marks of 1545: AUC at least 0.850 and at least 25% of the ink found.
- **Most references are other models' maps, not independent truth.** Many come from relatives of the two readers used here, which makes the comparison kind; that of PHerc 1218 was made with one of the two. Only the labels of PHerc 1447 were drawn by hand.
- **In the pictures** white is ink, dark red was not read, and black is outside the page or a hole.

| Page | Judged region? | Area read | AUC | Ink found | What you can read |
|---|---|---|---|---|---|
| PHerc 257, two lines, known page | inside | 3.65 cm² | 0.933 | 46% | 5 of the 6 letters of ἀληθὲϲ |
| PHerc 1218, new page | below | 3.60 cm² | 0.922 | 41% | 5 of 13 letters, not the words |
| PHerc 1545, new page | below | 8.0 cm² | 0.895 | 38% | 1 of 9 letters, by AI models |
| PHerc 1545, unconfirmed marks | inside | 1.48 cm² | 0.935 | 52% | no confirmed text |
| PHerc 358, crushed sheet | inside | 4.2 cm² | 0.913 | 46% | some letters, not counted |
| PHerc 125, top of a page, **failed** | inside | 0.7 cm² | 0.840 | 22% | broken strokes, not counted |
| PHerc 1447, two windings, hand labels | below | 2.8 and 1.4 cm² | 0.853 and 0.834 | 35% and 34% | not counted |

A winding is one turn of the rolled sheet. PHerc 257, 1218 and 358 were read in the December 23 scans, the others in the original scans. Neither kind is clearly better: see [Which scan](#which-scan).

### Inside a judged region: PHerc 257

**Five of the six letters of ἀληθὲϲ ("true") are clear, but this is not a fresh test.** The author had traced the same sheet before and used it in choosing the two readers ([details](TRAINING.md#settings)). The letters were judged with the reading known.

The Vesuvius Challenge announced this text, found by Priyank Aranke, on December 28, 2026. The papyrologists read ταιϲ in one line and ἀληθ̣ὲϲ τ̣αϲ̣ in the next.

![PHerc 257](pictures/pherc257.png)

*This tool, PHerc 257, December 23 scan. White is ink, dark red was not read.*

| Run | Scan | Cubes | Area read | AUC | Near strokes | Ink found |
|---|---|---|---|---|---|---|
| The two lines, after the announcement | December 23 | 213 | 89.9%, 3.65 cm² | 0.933 | 0.922 | 46% |
| One block, three days before it, with no page given | original, z 12,600 to 13,624 | 125 | 95.5%, 1.06 cm² | 0.952 | 0.940 | 51% |

The first run met the pass marks, and nothing was changed afterwards. Aranke's published surface chose its cubes, and the voxels to show in both runs. The block holds only the second half of ἀληθὲϲ; with the tool's map moved sideways its AUC is 0.504.

Of the Θ only a short bar shows. In ταιϲ two letters are clear and two partial. After ἀληθὲϲ nothing can be made out. A forked mark at the bottom is in both maps but not in the announced reading.

### On a page that played no part in making this tool: PHerc 1218

**It passed the score rule with AUC 0.922, but you could not read the words from this output alone.** The papyrologists read ἐϲ̣τιν and λαμβαν̣ου. Of these 13 letters 5 are clear, 2 are partial and 6 cannot be read, judged with the reading known.

Aranke found this page too. It lies below the judged region (original scan: z 10,570 to 12,143, the region starts at 15,498), so it says little about it. The 227 cubes along the published surface were read once, and nothing was changed afterwards.

![PHerc 1218](pictures/pherc1218.png)

*This tool, PHerc 1218, December 23 scan. White is ink, dark red was not read. ἐϲ̣τιν is in the middle of the top line, λαμβαν̣ου in the middle line.*

90.8% of the page is read, and near strokes the AUC is 0.920.

- **Left edge:** 6% of the page's ink was read from the back, because the sheet runs along the line to the scroll's centre there. Only 2% of it is found, against 43% elsewhere.
- **Right quarter:** no letter can be made out, although the correct face was read. The reason is not known.

Read again from the original scan, the page gets AUC 0.929, near strokes 0.930, and 49% of the ink. By eye the letters look much the same.

### On other known text

**PHerc 1447, against labels drawn by hand.** This is the strictest test here. [YoussefMoNader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) published surfaces and labels for windings 58 and 60, below the judged region. In 304 cubes of the original scan the AUC is 0.853 and 0.834. The published reader v8-in, which was given the finished surface, gets 0.866 and 0.815 on the same pixels ([table](TRAINING.md#pherc-1447-against-hand-labels)), so the tool is about level with it.

Two limits: the labels were probably drawn with a model's reading in view, and the settings were chosen partly on small windows of these windings. In a [second, separate scan](TRAINING.md#pherc-1447-in-a-second-scan) less ink is found on both (32% and 28%), and most false marks come back.

**PHerc 1545, a page below the judged region** (original scan, z 5,500 to 8,350). 450 cubes, 85% read, AUC 0.895, near strokes 0.888, against [the winning reading by The Garden Variety](https://github.com/GreenTomato5/First-Letters-PHerc1545). The page played no part in choosing models or settings, but the slab recommended below was measured on it afterwards. A blind test asked two AI models to name five of nine letters. **It failed:** they named one on this tool's picture, and two on the winning team's own.

**PHerc 1545, inside the judged region** (original scan, z 13,974 and up). [rbourdon/pherc1545-cpu-search](https://github.com/rbourdon/pherc1545-cpu-search) shows marks that its author calls candidates; no papyrologist has read them. This tool agrees with the author's map: AUC 0.935 along the page, and 0.991 inside the one mark counted there as a letter. That proves little, because right below this page the tool also [marked a split in the papyrus as ink](#false-split).

**PHerc 358, a crushed sheet inside the judged region** (original scan, z 9,830 and up). 237 cubes, 88% read, against [the winning team's reading](https://github.com/l-pommeret/PHerc0358-first-letters) (Jules Deret, Thibault Wagret and Luc Pommeret). AUC, near strokes and ink found are 0.892, 0.841 and 43% in the original scan, and 0.913, 0.873 and 46% in the December 23 scan.

![PHerc 358](pictures/pherc358.png)

*Left: this tool, PHerc 358, original scan. White is ink, dark red was not read. Right: the winning team's reading.*

**PHerc 211, below the judged region.** The rows of letters appear at the same places as in a published reading by Argus V3, a relative of one reader used here (AUC 0.981). Against an older model that is not used here it is 0.794 ([details](TRAINING.md#pherc-211)).

![PHerc 211](pictures/pherc211.png)

*Top: this tool, PHerc 211, original scan. White is ink, dark red was not read. Bottom: the published Argus V3 reading.*

**PHerc 125.** Just below the judged region, a page published after the settings were fixed gets AUC 0.925. Higher up, inside the region, the tool **failed both pass marks** ([details](TRAINING.md#pherc-125)).

More: [single cubes](TRAINING.md#single-cubes) and [one cube at a time against the whole sheet](TRAINING.md#one-cube-at-a-time-against-the-whole-sheet).

### What it does not do well

- **Crushed papyrus.** Where sheets are pressed together, nothing is read or the tool follows a neighbouring sheet, as at the lower edge of PHerc 358.
- **It can miss whole letters.** In a small window of winding 60 of PHerc 1447 only 0.5% of the labelled strokes come out as more likely ink than not. Over the larger areas it is 33% there and 54% on winding 58.
- <a id="false-split"></a>**It marks ink where there is none, and a second check of this failed too.** Below the candidate page of PHerc 1545 the papyrus is split. The page's author lists this as a false shape (number 6.2), so it should stay mostly dark. The tool marked 39.5% of its area, more than the 36.3% of the one mark counted as a letter. The limit, set beforehand, was half of that: under 18%.
- **It can read a sheet from the back.** The direction to the scroll's centre decides the side. On seven known pages that is right for 97% of the ink. It is not reliable where a sheet runs almost along that direction (11% of the layers of a judged region on average, 23% in PHerc 826). Two other ways were [left out](TRAINING.md#choosing-the-side-of-a-sheet).
- **Writing on the outer face of a sheet is read from the back.** [josephycyeh/vesuvius-ink-sides](https://github.com/josephycyeh/vesuvius-ink-sides) reports that three of 14 sheets of PHerc 846A, not a judged scroll, seem to be written there.
- **The amount of ink proves nothing.** On a sheet of PHerc 1447, layers in the wrong order give as much ink (14% of the area against 15%), in other places.

## Speed

On an NVIDIA GB10 (DGX Spark) a cube takes 20 to 26 seconds on average in long runs. The 13 judged regions hold about 228,000 cubes with papyrus, or about 53 to 69 days for one GB10, so start with one scroll or part of its height.

`--workers N` reads N cubes at once, on all graphics cards it sees. On the GB10 this saves no time; on larger or several cards it was not measured. A faster way of running Studio was [left out](TRAINING.md#a-faster-studio-left-out), because it lost faint strokes.

## Use

You need Linux with Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), an NVIDIA graphics card (Turing, 2018, or newer) with about 5 GB of free memory for each worker, driver 580 or newer (for CUDA 13), and about 10 GB of disk space.

This example reads four cubes of the **original** scan of PHerc 211 in about 90 seconds on a GB10. A letter is known to be there:

```
mkdir -p out
curl -o umbilicus.json https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json
python3 download_models.py             # about 2 GB, fixed versions, checked by hash
docker build -t cubeink .
docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD/models:/app/models -v $PWD/out:/app/out -v $PWD/umbilicus.json:/app/umbilicus.json cubeink \
  https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr \
  out/211 --umbilicus umbilicus.json --z 8324 8772 --y 3304 3752 --x 3720 3976
```

For the judged regions there is one command. It takes the scan, height range and axis of each scroll from `regions/`. For ten scrolls, PHerc 211 among them, that is the **December 23** scan. Without a name it runs all 13. `--workers 4`, `--z FROM TO`, `--y FROM TO` and `--x FROM TO` can follow.

```
docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD/models:/app/models -v $PWD/out:/app/out --entrypoint python cubeink \
  read_judged.py out PHerc0358
```

It ran through on two random cubes of each region ([details](TRAINING.md#running-the-judged-regions)). That shows that every scan is read, not that there is text. An interrupted job continues when started again.

**Output.** An OME-Zarr (the 3D image format of the public scans) of ink probability: 1 to 255 where ink was looked for, 0 where nothing was read.

**Flat picture.** `picture.py` draws the result along any published segmentation (a traced surface) made for the same scan. It only decides which voxels are shown. For the example:

```
S=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz
mkdir -p segment && for f in x.tif y.tif z.tif meta.json; do curl -o segment/$f $S/$f; done
docker run --rm --user $(id -u):$(id -g) -v $PWD/out:/app/out -v $PWD/segment:/app/segment --entrypoint python cubeink \
  picture.py out/211 segment out/211.png
```

![The example](pictures/example.png)

*Left: the example, enlarged: most of a K, with a faint upper arm. Right: the published Argus V3 reading. In the larger run above that arm is strong, so results depend somewhat on where a cube is cut.*

**Preferred slab.** The slab is the thickness of scan around the written face (the recto) that makes the flat picture. Please average 8 voxels to each side of the recto (17 in all, 0.16 mm), leaving out the zeros. [Other slabs](TRAINING.md#slab-thickness) scored lower near strokes on two known pages.

**Scroll axis.** For 7 of the 13 judged scrolls it is the published one. For five it was estimated with `make_axis.py`. For PHerc 268 that estimate was wrong, so [Alexey Drobkov's hand-placed axis](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici) is used. In folded scrolls, layers near the axis can be read from the wrong side ([details](TRAINING.md#scroll-axis)).

### Which scan

**On the same pixels, the original scans did better on PHerc 257 and PHerc 1218 and the December 23 scans did better on PHerc 358, so neither is clearly better.** Ten of the 13 scrolls have such a newer reconstruction of the same X-ray exposure, and `regions/` uses it.

| Page | Area read in both | Original: near strokes | Original: ink found | December 23: near strokes | December 23: ink found |
|---|---|---|---|---|---|
| PHerc 257 | 0.84 cm² | **0.936** | **47%** | 0.921 | 42% |
| PHerc 1218 | 3.4 cm² | **0.933** | **51%** | 0.923 | 41% |
| PHerc 358 | 3.9 cm² | 0.849 | 44% | **0.891** | **48%** |

On average the original scans score 0.005 lower near strokes and find 4 points more ink. Neither is larger than chance (90% ranges: −0.017 to +0.007, −2 to +10 points).

This table counts only pixels that both runs read, so it differs a little from the whole-page scores above. PHerc 1218 (original) has 0.933 here and 0.930 there. PHerc 358 has 0.849 and 0.891 here, 0.841 and 0.873 there.

December 23 is the default because the clearest single difference is in its favour (PHerc 358), although all three references were made from the original scans. [samvsnvsn/straight-from-projections](https://github.com/samvsnvsn/straight-from-projections) also found it better on most labelled letters of PHerc 139. To try an original scan, copy its file from `regions/original/` to `regions/` and rebuild the container.

In both scans of PHerc 358 the outer half is slightly turned, so edges can appear twice in about a third of its judged blocks ([details](TRAINING.md#the-december-23-scans)).

## Related tools

Other tools released in December 2026 also read sheets inside a small cube with a published 2D reader: [Grudgeboy/incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink) and its faster fork [altock/incrop-3d-ink-fast](https://github.com/altock/incrop-3d-ink-fast), [ericnyt/vesuvius-3d-recto-stos](https://github.com/ericnyt/vesuvius-3d-recto-stos), [dzhou92/ink3d-9um](https://github.com/dzhou92/ink3d-9um), [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) (also finished ink volumes of five scrolls), [jwendyr/fast-mesh-free-ink](https://github.com/jwendyr/fast-mesh-free-ink) (built on it), [CodeFleck/vesuvius-3d-ink-crops](https://github.com/CodeFleck/vesuvius-3d-ink-crops), [puzzled-pancake/vesuvius-3d-ink-2027](https://github.com/puzzled-pancake/vesuvius-3d-ink-2027) and [andreaenea0/recto6-3d-ink](https://github.com/andreaenea0/recto6-3d-ink) (both need no scroll axis), [mtom123/ink-from-raw-ct](https://github.com/mtom123/ink-from-raw-ct) (with DINOvol instead of m7), [xThreeh/crushed-ink](https://github.com/xThreeh/crushed-ink) (made for crushed papyrus) and [Xtardy/incrop-fast](https://github.com/Xtardy/incrop-fast) (by its own account many times faster).

This tool was written separately and separates sheets in its own way (step 2). Averaging two readers is not unique: mtom123/ink-from-raw-ct averages the same two.

## Credits

The code here is under the MIT licence (`LICENSE`).

- Surface model [m7](https://huggingface.co/scrollprize/surface_m7_nnunet): Vesuvius Challenge, Apache-2.0
- Ink reader [Argus-v3-rot](https://huggingface.co/sgoutteb/argus-v3-rot), built on [Argus V3](https://huggingface.co/ruiconte/argus-v3) and [Reader V3](https://huggingface.co/domenicor046/reader-v3), all MIT
- Ink reader [Studio soft-loss](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt): Priyank Aranke, code MIT, weights CC BY-NC 4.0. `cubeink/studio_net.py` is copied from it
- Model code: [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/adbc99aab32a9b3c960b4da54c25d2ccc8247433), MIT, commit `adbc99a`
- Surfaces and references, for measuring and pictures only: YoussefMoNader (PHerc 1447) and Priyank Aranke (PHerc 257 and 1218), both CC BY-NC 4.0; the winning teams named above (PHerc 358 and 1545), MIT
- Map between the two scans of PHerc 1447: [VendorBloom/scroll-frame-maps](https://github.com/VendorBloom/scroll-frame-maps), MIT
- Scans and scroll axes: Vesuvius Challenge open data. Axis of PHerc 268: Alexey Drobkov, MIT (`regions/LICENSE-PHerc0268.txt`). Transforms to the December 23 scans: campbelltron1
