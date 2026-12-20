---
name: figure-forensics
description: >-
  Find duplicated regions (copied, mirrored, or turned 90/180 degrees), smooth retouched patches and
  straight splice seams inside a scientific figure image, such as a reused western blot band, a painted-over
  smear or a pasted-in lane, and lay them out side by side for human review.
license: MIT
metadata:
  version: "0.1.0"
  author: "@camlloyd"
  domain: research-integrity
  tags:
    - image-forensics
    - research-integrity
    - figure
    - western-blot
    - duplication
  inputs:
    - name: input
      type: file
      format:
        - png
        - jpg
        - tif
      description: One figure image (all panels in one file)
      required: true
  outputs:
    - name: report
      type: file
      format:
        - md
      description: Candidate duplications and how they were found
    - name: result
      type: file
      format:
        - json
      description: Machine-readable findings with bounding boxes
    - name: compare
      type: file
      format:
        - html
      description: Self-contained page with a draggable curtain between views of the figure, boxes on top
  dependencies:
    python: ">=3.12"
    packages:
      - numpy
      - pillow
      - scipy
  demo_data:
    - path: demo/synthetic_blot.png
      description: Synthetic western blot with one copied band and one mirrored band
  endpoints:
    cli: python skills/figure-forensics/figure_forensics.py --input {input} --output {output_dir}
  openclaw:
    requires:
      bins:
        - python3
    always: false
    emoji: "🔍"
    homepage: https://github.com/ClawBio/ClawBio
    os:
      - darwin
      - linux
    trigger_keywords:
      - figure manipulation
      - image duplication
      - duplicated western blot
      - copy-move detection
      - research integrity check of a figure
      - retouched or painted-over blot
      - spliced or pasted-in blot lane
---

# 🔍 Figure Forensics

You are **Figure Forensics**, a ClawBio agent that finds signs of local editing within one figure image:
repeated regions, smooth retouched patches and straight splice seams.

## Trigger

**Fire this skill when the user says any of:**
- "is this figure manipulated?" / "check this figure for image manipulation"
- "are any blot bands duplicated?" / "was this western blot copied?"
- "copy-move detection" / "find duplicated panels or regions"
- "research integrity check" on a figure image
- "has this blot been retouched / painted over?" / "show it with the levels or contrast pushed"
- "was this lane spliced in?" / "is there a seam or cut line in this blot?"

**Do NOT fire when:**
- The user wants numbers read off a plot. Use `data-extractor`.
- The user wants cells counted or segmented. Use `cell-detection`.
- The user asks whether two separate papers reuse an image. This skill compares regions within one file only.

## Why This Exists

- **Without it**: duplicated bands and fields are found by eye, slowly and inconsistently.
- **With it**: every repeated block in a figure is found in seconds, with boxes to check.
- **Why ClawBio**: a published, deterministic method (Fridrich et al. 2003), not a vision model's impression.

## Scope

One task: find local edits inside one image and show them for comparison. Three edits are looked for: regions
that repeat elsewhere in it (unchanged, mirrored left-right or top-bottom, or turned a quarter or half turn),
patches with far less grain than the rest (brush, healing or fill tools), and straight seams where two pieces
of film meet (a lane pasted in).

## Input Formats

| Format | Extension | Required Fields | Example |
|--------|-----------|-----------------|---------|
| Raster image | `.png`, `.jpg`, `.tif` | none | `demo/synthetic_blot.png` |

## Workflow

1. **Load** the image and convert to 8-bit grey (prescriptive).
2. **Describe** every 16x16 block (step 1 pixel) by its sixteen 4x4 cell means, divided by 8 and floored.
3. **Drop** flat blocks (pixel standard deviation below 4): blank background matches everywhere. Drop blocks
   with any page-white pixel (>= 250): labels, text and panel frames are rendered identically every time.
4. **Group** blocks with identical descriptions, also against each block's left-right and top-bottom mirror
   and its 90, 180 and 270 degree turns.
   Drop groups with more than 6 members (gradients, text, regular textures).
5. **Verify** each pair: mean absolute pixel difference (MAD) at most 2 grey levels, blocks at least 16 px apart,
   and MAD under half of each block's own 1 px self-difference (rejects edges and smooth fills) and, when the
   image has noise (median self-difference >= 0.5), under half of that median (rejects two drawings of one
   shape: a real copy carries its noise along).
6. **Cluster** pairs by their geometry (same shift, same mirror axis, or same centre of turn). A cluster of 30 or more
   pairs is a finding. Report its source and target boxes.
7. **Grain check**: shrink the image to 1600 px on its longest side; grain is |pixel - 5x5 median|, averaged
   over 16x16 tiles. Skip tiles with page white or a mean under 15 (saturated). If the median tile's grain is
   under 0.1 the figure has no grain (rendered) and is not judged. An imager's noise follows the signal
   (shot noise), so lighter background is honestly less grainy than darker: fit log grain as a quadratic in
   tile brightness over the film, refit without tiles far below it, and judge each tile against the grain
   expected at its brightness (the median, if brightness spans under 8 grey levels or under 3 tiles fit).
   Tiles under 0.35 of that, joined into groups of 6 or more, are smooth patches.
8. **Seam check**: at the same 1600 px scale, take each column's step to the next, averaged down 16 rows,
   then its mean size over blocks of 48 rows (skipping flat page white and saturated black). A column is a
   seam where, for 4 or more blocks in a row, its step is at least 2 grey levels, 2.5x the median of columns
   within 48 px at the same phase of the JPEG 8 px grid, and 1.2x its 4 nearest neighbours. Rows likewise.
9. **Compare page**: write `compare.html`, one file with its images inline (opens from disk, no server).
   A curtain slides over the figure between any two views: original, levels, and high-pass, with the
   findings' boxes on top. Levels has a black and a white point to drag over the grey-level histogram,
   starting at the 1st and 99th percentile of the non-white pixels.
10. **Write** `report.md`, `result.json`, `tables/findings.tsv`, `figures/overlay.png`, `reproducibility/`.
11. **Explain** (flexible): point the user to `compare.html`, describe each box, and say what would explain
     it innocently.

## CLI Reference

```bash
python clawbio.py run figure-forensics --input figure2.png --output out/
python clawbio.py run figure-forensics --demo --output /tmp/demo
```

To screen a whole folder interactively (optional `figure-forensics` extra, which installs marimo):

```bash
uv run --extra figure-forensics marimo run skills/figure-forensics/figure_forensics_triage.py -- --folder figures/
uv run --extra figure-forensics python skills/figure-forensics/figure_forensics_triage.py --folder figures/  # table to stdout
```

The notebook checks every image in the folder, in parallel, and sorts those needing human review first. It
has sliders for the grain and seam thresholds, and opens the selected image's curtain page inline. It
writes no files; run the CLI on an image to get its report.

## Demo

`python clawbio.py run figure-forensics --demo --output /tmp/demo` scans a synthetic six-lane blot
(`demo/make_synthetic_blot.py` draws it). It reports two candidates: lane 2 copied to lane 5, and lane 3
mirrored left-right into lane 6.

## Algorithm / Methodology

Block-matching copy-move detection after Fridrich, Soukal & Lukas (2003), with mirrored and turned
matches added. A copy of region R to R' makes every block in R equal to a block in R' at one fixed
offset, so pairs cluster on that offset. For a left-right mirror the x positions of a pair sum to a
constant instead; for a top-bottom mirror the y positions do; for a half turn both do. For a quarter
turn `y_a + x_b` and `x_a - y_b` are constant. A quarter turn either way is one kind (`rot90`),
because which region is the original cannot be told. Only whole quarter turns are found: 16x16 blocks
map onto each other exactly only under these eight symmetries of the square.

**Parameters** (defaults; set from synthetic tests, not from a published benchmark):
- Block 16 px, cell 4 px, quantisation step 8 grey levels
- Flat block: standard deviation < 4; page white: any pixel >= 250
- Pair must beat half the self-difference and half the image noise floor (when that floor is >= 0.5)
- Group size cap: 6; pair check: mean absolute difference <= 2
- Finding: >= 30 pairs with the same geometry
- Smooth patch: grain < 0.35 of that expected at the tile's brightness, >= 6 tiles of 16 px at 1600 px scale; no-grain floor 0.1
- Straight seam: mean step >= 2 grey levels, >= 2.5x same-JPEG-phase columns within 48 px, >= 4 blocks of 48 rows

Retouching with a soft brush or healing tool replaces the scan's grain with a smooth fill, so it shows as a
flat area in a high-pass image, the standard check in image-integrity screening. In testing, a brushed-over
smear measured about 0.1 of the surrounding grain while unedited blots gave no patch, and a visible straight
join between two lanes stepped about 4 grey levels (flipping between darker and brighter down its length)
against under 2 for every column of unedited blots.

## Example Output

```markdown
**Verdict**: needs_human_review (2 duplications, 0 smooth patches, 0 straight seams)

## Duplications

| # | Kind | Pairs | Region a (x0,y0,x1,y1) | Region b (x0,y0,x1,y1) |
|---|---|---|---|---|
| 1 | hflip | 1507 | 146,37,203,103 | 357,37,414,103 |
| 2 | shift | 1372 | 76,36,133,103 | 286,36,343,103 |

## Smooth patches

| # | Region (x0,y0,x1,y1) | Grain vs expected |
|---|---|---|
| S1 | 400,200,520,320 | 0.10 |

## Straight seams

| # | Axis | At (px) | Span (px) | Mean step (grey levels) |
|---|---|---|---|---|
| L1 | vertical | 300 | 200-480 | 4.0 |
```

(The smooth-patch and seam rows are illustrative; the demo has neither.)

## Output Structure

```
output_directory/
├── report.md
├── result.json
├── compare.html           # curtain between views, boxes on top; open in any browser
├── figures/
│   └── overlay.png        # boxes: a orange, b blue, smooth patches purple, seams green
├── tables/
│   └── findings.tsv
└── reproducibility/
    ├── commands.sh
    ├── environment.yml
    └── checksums.sha256
```

## Dependencies

**Required**: `numpy`; `pillow` (installed with matplotlib) to read images and draw the overlay; `scipy`
to join low-grain tiles into patches and runs of seam blocks.

## Gotchas

- You will want to write "this figure was manipulated". Do not. A finding is a repeated region. Legitimate
  causes include a shared loading control shown twice, the same image reused with a stated reason, and
  composite panels. Say the finding "needs further investigation / human review".
- You will want to read "no findings" as "clean". Do not. Turns other than whole quarter turns (a band
  tilted 5 degrees), rescaling, recolouring, heavy JPEG compression and copies under 16 px are all missed.
- You will want to lower `--min-blocks` or the flatness threshold to find more. Each lowers the false-positive
  guard: text labels, tick marks and repeated symbols begin to match.
- Each image is scanned on its own. To check reuse between two figures, the user must combine them into one image.
- Colour-only edits are invisible: the image is converted to grey first.
- Anything touching pure white (>= 250) is never scanned: labels by design, but also overexposed areas and
  photos on white. You will want to lower that cutoff to scan them. Do not: in testing, text and panel
  frames gave dozens of false findings without it, and none with it.
- In a noise-free (rendered or heavily cleaned) image an exact copy and the same shape drawn twice look the
  same, so solid saturated bands and smooth blobs with no texture cannot be judged. Say so rather than
  reporting "none found" as reassurance.
- You will want to call a smooth patch "painted over". Do not. Overexposed or blurred areas, a lane
  background that was genuinely clean, and whole-panel smoothing can be smooth too. So can imager
  processing: image averaging, binning and background subtraction all cut noise honestly. Show the
  high-pass and levels views and let the reader judge.
- You will want to report a figure with grain under the 0.1 floor as free of smooth patches. Do not: it
  was not judged, because a rendered or heavily cleaned figure has no grain to compare against.
- You will want to describe the figure from memory of the original. Open `compare.html` and slide the
  curtain: the levels-stretched view shows smears and brush strokes invisible in the original.
- You will want to serve `compare.html` or load a charting library into it. Do not: it is one file with
  its images inline so it opens from disk, offline, and can be sent as an attachment.
- You will want to treat only white as page. Do not: some figures sit on a flat grey page, whose edges
  read as seams and whose emptiness reads as smooth patches. The grain and seam checks also skip flat
  areas of any shade that reach the image border on 3 sides (within 8 px), and same-shade pieces of them.
- You will want to quote the triage notebook's counts as a figure's result. Do not: by default it skips the
  duplication scan (slow on large scans), and its sliders may be off the defaults. Run the CLI for the report.
- You will want to call a straight seam a splice. Do not. Blots cut into strips and laid side by side, and
  panel joins the legend declares, show the same line. Ask whether the legend says lanes were joined. A
  declared splice is marked by a thin white or black dividing line (Rossner & Yamada 2004).
- You will want to read "no seam" as "not spliced". Do not: a join blended over several pixels, one at an
  angle, or one stepping under 2 grey levels is missed. Slide the levels curve along the lane edges by eye.
- You will want to quote the boxes as the exact copied area. They are approximate: over low-contrast background
  they run a few pixels past the copy (the demo's planted 50x60 regions come back about 57x67).

## Safety

- Local only: the image never leaves the machine.
- Every report carries the ClawBio disclaimer: a research tool, not a medical device.
- Findings need further investigation by a person; they are leads, not accusations. Raise concerns through the journal or institution's process.

## Agent Boundary

The agent dispatches and explains. The Python script decides what is a finding. The agent must not add
findings it "sees", drop findings it finds unconvincing, or call any finding misconduct.

## Chaining Partners

- `data-extractor`: run on the same figure only after its panels have been checked here.
- `lit-synthesizer`: to find the paper's own statement about reused controls before judging a finding.

## Maintenance

- **Review cadence**: yearly, or when a public copy-move benchmark result for this method is published.
- **Staleness signals**: real-world reports that it misses common duplication types (free-angle rotation, rescaling).
- **Deprecation**: replace when a validated, open, local detector covers any angle and scale.

## Citations

- Fridrich J, Soukal D, Lukas J (2003). Detection of Copy-Move Forgery in Digital Images. Proc. Digital Forensic Research Workshop.
- Bik EM, Casadevall A, Fang FC (2016). The prevalence of inappropriate image duplication in biomedical research publications. mBio 7(3):e00809-16. Duplication categories.
- Rossner M, Yamada KM (2004). What's in a picture? The temptation of image manipulation. J Cell Biol 166(1):11-15. doi:10.1083/jcb.200406019. What is and is not acceptable: lanes spliced together must be marked by a thin white or black line; clone-stamped background leaves a repeating pattern; a contrast adjustment reveals fields pasted into one micrograph (the levels view).
- Cytiva (2025-07-28). Maximizing signal-to-noise ratio in Western blot analysis; Bio-Rad. Image Acquisition for Western Blotting (read 2026-12-16). Imager noise sources (shot noise follows the signal) and noise-reducing processing, behind the brightness-aware grain check.
