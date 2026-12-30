# Training data and settings

The rules of the 3D Ink Detection Prize ask for every volume used in training, so that nobody has to guess whether one overlaps a judged region. **We trained nothing.** All three models are published ones, unchanged. This list is copied from what their authors published and was checked on December 25, 2026 (model cards, the manifest of [reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels), the training configs of Reader v2 and V3, and Studio's data list).

The judged regions are the highest third in z of these 13 scrolls: PHerc 125, 191, 211, 257, 268, 358, 800, 813, 826, 1203, 1218, 1447 and 1545. **None of the 13 scrolls, at any z, is in the ink models' training lists below.** That is why scrolls and segments are named here instead of coordinates: a scroll that is not among the 13 cannot overlap a judged region.

Scroll numbers are written here without the zeros in front. The open data writes four digits, so PHerc 125 is `PHerc0125` there and PHerc 9B is `PHerc0009B`.

## Ink model 1: Argus-v3-rot (MIT)

[sgoutteb/argus-v3-rot](https://huggingface.co/sgoutteb/argus-v3-rot), version `1bfce95`. Three steps, each from the one before:

| Step | Data |
|---|---|
| [Reader V3](https://huggingface.co/domenicor046/reader-v3) | The labels of [reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels): PHerc 139 (20 segments), PHerc 814 (8), PHerc 500P2 (18), PHerc 9B (14), PHerc 343P (6), PHerc 172 (4). Also the corpus of the team's model [ink_9um](https://huggingface.co/scrollprize/ink_9um): PHerc 139, PHerc 1667, PHerc 814 and Paris 4 (`train_config.json` in the Reader V3 repository names every segment). It starts from the same author's [Reader v2](https://huggingface.co/domenicor046/reader-v2) and [ink9um-dense](https://huggingface.co/domenicor046/ink9um-dense), trained on the same data |
| [Argus V3](https://huggingface.co/ruiconte/argus-v3) | Fine-tuned on the same 70 segments, and on 2.4 µm renders of PHerc 139, PHerc 1667, PHerc 814 and Paris 4 |
| Argus-v3-rot | No labels. Learns to copy Argus V3 on turned renders of PHerc 306B, PHerc 175A, PHerc 483B (two) and PHerc 846B. A render of PHerc 826 was held out to measure it and was not trained on. These renders are not public and their author gives no coordinates, so the scrolls are named here as the author states them. The released file itself records that it started from Argus V3, with five training renders and one held out |

## Ink model 2: Studio soft-loss (code MIT, weights CC BY-NC 4.0)

[priyankaranke/vesuvius-studio-multiscroll-cpt](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), release [studio-softloss-20261023](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/tag/studio-softloss-20261023).

| Step | Data |
|---|---|
| Studio, epoch 9 | PHerc 814, PHerc 841 and PHerc 9B ([data](https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data)) |
| Continued training and soft-loss stage | The same three, plus [vesuvius-expanded9-training-data](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data): Paris 4 (29 rows), PHerc 172 (13), PHerc 139 (14), PHerc 1667 (6 and fragment 5), exposed fragments 1, 2, 3 and 6, PHerc 500P2 (1), MAN5 (1). Also 47 segments of [reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels): PHerc 139 (20), PHerc 500P2 (18), PHerc 343P (5), PHerc 172 (4) |

PHerc 211 appears in vesuvius-expanded9-training-data as an example of use. Its author states that no part of it was trained on.

## Surface model: m7 (Apache-2.0)

[scrollprize/surface_m7_nnunet](https://huggingface.co/scrollprize/surface_m7_nnunet), version `cd83ccf`, by the Vesuvius Challenge team: 786 training volumes, not listed by place. The prize rules name it as allowed.

## Settings

Two settings were chosen by looking at known text: averaging the two ink readers, and the depth of the layers. The depth is −3 voxels. This means that the middle of the 17 layers lies 3 voxels from the surface that m7 finds, measured along the sheet's normal (the direction at right angles to the sheet) and towards the centre of the scroll.

The depth was chosen on winding 58 of PHerc 1447. The average was chosen on six windows of known text: windings 58 and 60 of PHerc 1447, two letters of PHerc 358, one line of PHerc 211, and a page of PHerc 257 that we had traced ourselves. It is the page for which Priyank Aranke has since won the First Letters Prize. Compared with Argus-v3-rot alone, the average was better on four of the six. It was a little worse on PHerc 211, where the reference is a reading by Argus V3, and clearly worse on winding 60 (AUC 0.622 instead of 0.739).

So the page of PHerc 257 was used for more than checking the tool: it was one of the six on which the two readers were chosen. The faster Studio that was [left out](#a-faster-studio-left-out) was also tried on it. No model was trained on it.

Parts of these texts (PHerc 257 and PHerc 358) lie inside judged regions. The slab recommended in the README was measured on PHerc 358 and PHerc 1545. The rules allow looking there to choose settings.

---

# Further test details

This part is separate from the training disclosure above. It holds the details behind the short statements in the [README](README.md). The terms are explained there under [Results](README.md#results). "Ink found" is again the share of the ink that is marked when 1% of the blank papyrus is let through.

## Single cubes

Inside single cubes of 256 voxels a side, in the original scans, with every sheet of every cube:

| Known text | Reference | AUC | Near strokes |
|---|---|---|---|
| PHerc 1447, winding 58 | hand labels | 0.922 | 0.907 |
| PHerc 1447, winding 60 | hand labels | 0.615 | 0.582 |
| PHerc 211, second line | another model's reading | 0.997 | 0.994 |
| PHerc 358, "N" | the winning team's reading | 0.994 | 0.989 |
| PHerc 358, "A" | the winning team's reading | 0.995 | 0.991 |

These windows are small and were chosen where text is visible. They show whether the method can read ink, not how much of a scroll it can read. In the window of winding 60 the tool marks almost none of the labelled strokes: only 0.5% of them come out as more likely ink than not.

## One cube at a time against the whole sheet

![PHerc 1447](pictures/pherc1447.png)

*PHerc 1447, original scan, z 11,559 to about 14,500, part of a page with known large letters, along a sheet traced for this picture. Left: the scan. Middle: this tool, cube by cube. Right: the same two ink models reading the whole sheet at once. White is ink, dark red was not read, and the black lines are gaps in the traced sheet.*

304 cubes were read, 99% of the area. The two readings agree closely (correlation 0.93), so little is lost by seeing only one cube at a time. This compares the tool with its own models, not with the true text.

On the same sheet, reading the layers in the wrong order gives as much ink (14% of the area against 15%), but in other places (correlation −0.05) and mostly on the right half.

## PHerc 1447 against hand labels

304 cubes of the original scan. Every labelled pixel they cover counts. v8-in is the published model whose reading comes with the labels. It was not trained on this scroll either, and it was given the finished surface instead of single cubes. "At 5%" is the ink found when 5% of the blank papyrus is let through.

| Winding | Labelled area covered | Reading | AUC | Near strokes | Ink found | At 5% |
|---|---|---|---|---|---|---|
| 58 | 2.8 cm² (96%) | this tool, cube by cube | 0.853 | 0.832 | 35% | 53% |
| 58 | 2.8 cm² (96%) | v8-in, finished surface | 0.866 | 0.860 | 21% | 49% |
| 60 | 1.4 cm² (59%) | this tool, cube by cube | 0.834 | 0.794 | 34% | 54% |
| 60 | 1.4 cm² (59%) | v8-in, finished surface | 0.815 | 0.804 | 28% | 46% |

## PHerc 1447 in a second scan

PHerc 1447 was scanned again in December 2026 at another energy, distance and voxel size (`20261223111419`, 99 keV, 1.65 m, 8.139 µm). Nothing in the tool was changed. On the pixels that both runs read (2.7 cm² on winding 58, 1.4 cm² on winding 60):

| Winding | Scan | AUC | Near strokes | Ink found | At 5% |
|---|---|---|---|---|---|
| 58 | first | 0.855 | 0.834 | 35% | 54% |
| 58 | second | 0.872 | 0.846 | 32% | 59% |
| 60 | first | 0.834 | 0.795 | 34% | 54% |
| 60 | second | 0.818 | 0.794 | 28% | 46% |

The AUC rises on winding 58 and falls on winding 60. The ink found at 1% falls on both. On everything that the second run read of winding 60, a larger area (2.3 cm²), the AUC is 0.779 and 21% of the ink is found.

The false marks on blank papyrus are largely the same in both scans (correlation 0.67 on winding 58 and 0.45 on winding 60), so a second scan does not remove them. The surfaces were carried over with [VendorBloom/scroll-frame-maps](https://github.com/VendorBloom/scroll-frame-maps) (MIT).

## PHerc 211

Original scan, z 7,538 to 9,311, below the judged region, 251 cubes. 97% of the area was read. The same rows of letters appear at the same places as in the published Argus V3 reading along a hand-made surface: AUC 0.981, near strokes 0.978. That comparison is a kind one, since Argus V3 is related to one of the two readers used here. Against the published reading of ink9um, an older model that is not used here, the AUC is 0.794. The picture is in the README.

## PHerc 125

![PHerc 125](pictures/pherc125.png)

*PHerc 125, original scan, z 11,661 to 13,670. This tool's output. White is ink, dark red was not read, and black is outside the traced sheet or a gap in it.*

**Below the judged region.** 145 cubes, 2.5 cm² of a page that [Seth Stewart](https://github.com/StewartSethA/UrimAndThummim) published on December 27, 2026, after the models and settings of this tool were fixed. It has since won the First Letters Prize (team Urim and Thummim). 97% of the area is read, the AUC is 0.925, near strokes 0.901, and 32% of the ink is found. The strong strokes of Stewart's picture appear at the same places. The comparison is a kind one, since that map was made mostly with the Studio model used here.

The surface was not published. The page was found again in the scan by its fibre texture, starting from [the meshes by TAUIL-Abd-Elilah](https://github.com/TAUIL-Abd-Elilah/pherc0125-spiral-bands), and traced again. The traced sheet only chose which cubes to read and which voxels to show.

**Inside the judged region (z 13,893 and up): failed.** Higher up, the same page crosses a crack. There 0.72 cm² was read against the same map, 92% of it covered: AUC 0.840, near strokes 0.802, and 22% of the ink is found. The pass marks, written down beforehand, were 0.850 and 25%. Strokes break off along sharp edges, which suggests that the sheets are not followed well there.

## Choosing the side of a sheet

The tool takes the side that faces away from the scroll's centre as the outside. On seven known pages this points to the written face for 97% of the ink (94% to 100% a page). Where a sheet runs within 17 degrees of the line to the centre it is not reliable. That is 11% of the layers of a judged region on average, and 23% in PHerc 826.

**The scroll's outline instead of its centre: not used.** [xThreeh/crushed-ink](https://github.com/xThreeh/crushed-ink) uses the outline of the scroll. On the same seven pages that is right for 98% of the ink (88% to 100% a page). It mends the left end of the PHerc 1218 page and does worse on PHerc 358. The prize rules do not allow the outline as an input.

**Reading both sides and averaging: not used.** It was tried with three published readers (Reader V3, Reader V4 and Dense Native, not the two used here) on the labels of PHerc 1447. Read from the back, they do no better than chance there (AUC 0.466 to 0.512). On other scrolls some of the ink still shows from the back. Averaging both sides costs more ink where the side is right than it wins where it is wrong.

## A faster Studio, left out

The Studio reader takes about three quarters of the time of a cube. A block of 9.6 mm a side, 125 cubes, took 49 minutes on a GB10. Letting Studio skip the places where Argus sees nothing would take a third to a half off the time. It was tried on three known pages and left out, because it lost more of the faint strokes than the limit set beforehand.

## The December 23 scans

Ten of the 13 scrolls have a newer reconstruction of the same X-ray exposure, dated December 23, 2026. These scans have their own coordinates, so the judged region (the highest third of the original scan) and the scroll axis have to be moved into them. This is already done in `regions/`, with the [transforms measured by campbelltron1](https://github.com/ScrollPrize/villa/issues/3139).

`read_scroll.py` takes a scan as a plain OME-Zarr or as its compressed copy (names ending in `.vcd3d.zarr`), which is faster to fetch. The December 23 scans are read from these copies. For the original scans the copies hold exactly the same voxels as the plain files, checked on two 256-voxel cubes in each of the 13 judged regions.

In both scans of PHerc 358 the outer half-scan is still turned by about 0.1 degrees ([villa #3165](https://github.com/ScrollPrize/villa/issues/3165)), so edges can appear twice in about a third of its judged blocks.

## Running the judged regions

`read_judged.py` was tried in the container on two cubes of each of the 13 judged regions, drawn at random. All 26 ran through, and every one gave ink values on 10% to 39% of its papyrus voxels (ink is only written near a sheet's surface). This shows that every scan opens and is read. It does not show that there is text.

The 13 judged regions hold about 228,000 cubes with papyrus, 9,000 to 33,500 a scroll.

`--workers N` starts N processes, each with its own copy of the models, and shares the cubes out over all graphics cards it sees. The result is byte for byte the same as with one worker (checked with 1, 2 and 4 workers on 18 cubes). On the GB10 it saves no time, because one worker already fills the card. On larger or several cards it should help, but this has not been measured. How long a cube takes depends on how many sheets it holds.

## Slab thickness

The tool writes the ink 3 voxels to each side of the surface that m7 finds, and that surface can lie a few voxels off a hand-made or fitted recto (the written face). That is why the README asks for a slab of 8 voxels to each side. Taking the highest value also works, but a thick slab then lets in more false ink. Measured on the finished volumes of two known pages against the winning teams' readings, with unread papyrus counted as no ink:

| Slab, voxels to each side | PHerc 358: near strokes | PHerc 1545: near strokes | PHerc 358: ink found | PHerc 1545: ink found |
|---|---|---|---|---|
| 3, average | 0.699 | 0.821 | 35% | 40% |
| 5, average | 0.774 | 0.850 | 40% | 39% |
| **8, average** | **0.820** | **0.864** | **43%** | **36%** |
| 3, highest value | 0.698 | 0.817 | 30% | 39% |
| 5, highest value | 0.769 | 0.842 | 25% | 38% |
| 8, highest value | 0.811 | 0.846 | 20% | 32% |

The recommended slab is the best one near strokes on both pages. On PHerc 1545 it finds less ink than the thinner slabs.

## Scroll axis

The axis (`umbilicus.json`) is only used to tell the outside of a sheet from the inside.

- **Published in the open data** (under `representations/umbilicus/`): PHerc 125, 211, 358, 800, 813, 826 and 1203.
- **Estimated here:** PHerc 191, 257, 1218, 1447 and 1545, with `make_axis.py`, from the published m7 surface prediction and the scan's own outline, with the same settings for every scroll and without any ink.
- **Placed by hand by Alexey Drobkov** ([herculaneum-umbilici](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici), MIT): PHerc 268. Our estimate was wrong there. In the upper half of the judged region it lay up to 1,650 voxels (14 mm) from the centre of the innermost layers. That would have turned 4% of the layers of that region round, and 11% to 13% at the worst heights.

On the five estimated scrolls, Drobkov's hand-placed axes lie 90 to 440 voxels from ours (median inside the judged region), and 1% to 6% of the layers would change sides. On eight scrolls with a published axis, which were also used to choose the settings of the estimate, it lies 190 voxels (1.8 mm) from the published one on average, and 97% of the layers get the same outside.

This makes the five estimates again, and the one for PHerc 268 that is no longer used, in under a minute and without a graphics card:

```
docker run --rm --user $(id -u):$(id -g) -v $PWD/out:/app/out --entrypoint python cubeink make_axis.py out/axis
```

**Folded scrolls.** They have no single centre, so layers near the axis can be read from the wrong side. In PHerc 211 and PHerc 800 the published axis changes from one fold centre to another inside the judged region. Around that height about a fifth (PHerc 211) and a twelfth (PHerc 800) of the layers depend on which of the two is taken.
