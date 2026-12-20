"""Tests for figure-forensics.

Known answers come from construction: each test plants a copy of a region at a
chosen offset (optionally mirrored) in a synthetic image, so the expected
finding is set by the test, never by the detector. Method: Fridrich, Soukal &
Lukas (2003), "Detection of Copy-Move Forgery in Digital Images", DFRWS.
"""
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from inline_snapshot import snapshot
from PIL import Image

from clawbio.common import demo_runner

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL))
import figure_forensics as ff  # noqa: E402

SCRIPT = SKILL / "figure_forensics.py"


def noise(h=160, w=200, seed=0):
    """Photograph-like content: no page-white (>= 250) pixels, which scan() skips as labels."""
    return np.random.default_rng(seed).integers(0, 250, (h, w)).astype(np.uint8)


PLANTED = {
    "shift": lambda p: p, "hflip": lambda p: p[:, ::-1], "vflip": lambda p: p[::-1, :],
    "rot180": lambda p: np.rot90(p, 2), "rot90": lambda p: np.rot90(p, 1), "rot270": lambda p: np.rot90(p, -1),
}
# Which of two regions is the original cannot be told, so a quarter turn either way is one kind.
REPORTED = {**{t: t for t in PLANTED}, "rot270": "rot90"}


def plant(img, src, dst, size, transform="shift"):
    """Copy the size=(h, w) patch at src=(y, x) to dst, mirrored or rotated if asked.
    Returns the image and the planted copy's (h, w), swapped by a quarter turn."""
    (sy, sx), (dy, dx), (h, w) = src, dst, size
    patch = PLANTED[transform](img[sy:sy + h, sx:sx + w].copy())
    img[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch
    return img, patch.shape


def box(y, x, h, w):
    return [x, y, x + w, y + h]  # x0, y0, x1, y1


def regions(finding):
    """Copy direction is unknowable, so the two boxes are compared as a set."""
    return {tuple(finding["region_a"]), tuple(finding["region_b"])}


@pytest.mark.parametrize("transform", list(PLANTED))
def test_planted_copy_is_found_with_its_boxes(transform):
    img, copied = plant(noise(), (10, 20), (90, 120), (40, 50), transform)
    found = ff.scan(img)
    assert len(found) == 1
    f = found[0]
    assert f["transform"] == REPORTED[transform]
    assert regions(f) == {tuple(box(10, 20, 40, 50)), tuple(box(90, 120, *copied))}


@pytest.mark.parametrize("transform", list(PLANTED))
def test_side_by_side_copy_keeps_each_box_on_one_region(transform):
    """Regression: a half-turn copy beside its source (rows overlapping) came back with each box
    spanning both regions."""
    img, copied = plant(noise(), (40, 10), (50, 120), (40, 50), transform)
    found = [f for f in ff.scan(img) if f["transform"] == REPORTED[transform]]
    assert found and regions(found[0]) == {tuple(box(40, 10, 40, 50)), tuple(box(50, 120, *copied))}


def test_pure_noise_has_no_findings():
    assert ff.scan(noise(seed=1)) == []


def test_copied_flat_background_is_not_evidence():
    img = np.full((160, 200), 200, np.uint8)
    img[60:100, 60:100] = noise(40, 40, seed=2)
    assert ff.scan(img) == []


def test_gradient_is_not_a_duplication():
    # Every row of a horizontal gradient is identical, so blocks repeat down the image.
    img = np.tile(np.linspace(0, 255, 200).astype(np.uint8), (160, 1))
    assert ff.scan(img) == []


@pytest.mark.parametrize("seed", range(5))
def test_clean_blot_panel_edges_and_solid_bands_are_not_duplications(seed):
    """Regression: panel edges and saturated band edges on a blot gave dozens of
    findings. Faint noise split each edge into many small groups, so the group cap missed them."""
    img = np.full((220, 400), 255.0)
    img[20:200, 20:380] = 170  # grey panel on white
    y, x = np.mgrid[0:220, 0:400]
    for cx in range(60, 380, 70):  # five solid, saturated bands of one shape
        img[((x - cx) / 28) ** 4 + ((y - 110) / 9) ** 4 <= 1] = 10
    img += np.random.default_rng(seed).normal(0, 2, img.shape)
    assert ff.scan(np.clip(img, 0, 255).astype(np.uint8)) == []


def test_copied_text_on_page_white_is_not_evidence():
    """Rendered labels repeat exactly ("kDa", lane names); on blots they gave most false alarms."""
    img = np.full((160, 200), 255, np.uint8)
    glyph = noise(30, 30, seed=3)
    img[10:40, 10:40] = glyph
    img[100:130, 150:180] = glyph
    img[12:38, 12:38] = 255  # glyph strokes on white, like text
    img[102:128, 152:178] = 255
    assert ff.scan(img) == []


def test_copy_smaller_than_a_block_is_not_reported():
    img, _ = plant(noise(), (10, 20), (90, 120), (10, 10))
    assert ff.scan(img) == []


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(
    seed=st.integers(0, 10_000),
    size=st.tuples(st.integers(24, 40), st.integers(24, 40)),
    dst=st.tuples(st.integers(80, 110), st.integers(0, 150)),
    transform=st.sampled_from(list(PLANTED)),
)
def test_any_planted_copy_is_found(seed, size, dst, transform):
    img, copied = plant(noise(seed=seed), (5, 5), dst, size, transform)
    found = [f for f in ff.scan(img) if f["transform"] == REPORTED[transform]]
    assert found, "planted copy missed"
    assert regions(found[0]) == {tuple(box(5, 5, *size)), tuple(box(*dst, *copied))}


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000))
def test_unedited_noise_is_never_flagged(seed):
    assert ff.scan(noise(seed=seed)) == []


def test_rgb_and_grey_inputs_agree(tmp_path):
    grey, _ = plant(noise(), (10, 20), (90, 120), (40, 50))
    Image.fromarray(grey).save(tmp_path / "g.png")
    Image.fromarray(np.stack([grey] * 3, axis=-1)).save(tmp_path / "c.png")
    assert ff.scan(ff.load_grey(tmp_path / "g.png")) == ff.scan(ff.load_grey(tmp_path / "c.png"))


def test_non_image_is_rejected(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    with pytest.raises(ValueError):
        ff.load_grey(bad)
    assert ff.main(["--input", str(bad), "--output", str(tmp_path / "out")]) == 2


def test_views_are_original_highpass_and_starting_levels():
    """The levels view is drawn in the browser from the original; the skill supplies only its
    starting black and white points: the 1st and 99th percentiles of the non-white pixels."""
    img = noise(seed=4) // 4 + 100  # dull, low-contrast photo, values 100-162
    img[:5] = 255  # page white must not pull the white point up
    original, highpass, (black, white) = ff.views(img)
    assert np.array_equal(original, img)
    assert highpass.shape == img.shape
    content = img[img < 250]
    assert (black, white) == (round(np.percentile(content, 1)), round(np.percentile(content, 99)))
    assert 100 <= black < white <= 162


def test_highpass_shows_a_painted_over_patch():
    """Retouching (a smooth brush over grainy film) removes grain: the patch goes flat in high-pass."""
    img = (noise(seed=5) // 10 + 150).astype(np.uint8)
    img[40:120, 50:150] = 160
    hp = ff.views(img)[1].astype(float)
    assert hp[50:110, 60:140].std() < hp[:30].std() / 5


def test_views_of_a_huge_figure_are_scaled_down():
    original, _, _ = ff.views(np.zeros((4000, 6000), np.uint8))
    assert max(original.shape) == ff.VIEW_MAX


def film(h=240, w=320, sigma=6.0, seed=0, level=180.0):
    """Grainy film or scan background: a mid-grey level plus Gaussian grain, no page white."""
    img = level + np.random.default_rng(seed).normal(0, sigma, (h, w))
    return np.clip(img, 0, 249).astype(np.uint8)


def overlaps(box, y0, x0, y1, x1, slack=16):
    """box (x0, y0, x1, y1) covers the rectangle to within one grain tile."""
    return (abs(box[0] - x0) <= slack and abs(box[1] - y0) <= slack
            and abs(box[2] - x1) <= slack and abs(box[3] - y1) <= slack)


def test_painted_patch_on_grainy_film_is_flagged():
    """Known answer by construction: a flat brush fill over grain leaves far less grain than the
    rest of the lane."""
    img = film()
    img[64:160, 96:224] = 178
    (p,) = ff.smooth_patches(img)
    assert overlaps(p["region"], 64, 96, 160, 224)
    assert p["grain_ratio"] < 0.2


def test_unedited_film_has_no_smooth_patch():
    assert ff.smooth_patches(film(seed=1)) == []


def test_rendered_figure_without_grain_is_not_judged():
    """A noise-free figure (drawn, or exported clean) has no grain to compare, so nothing is flat by contrast."""
    img = np.full((240, 320), 255, np.uint8)
    img[20:220, 20:300] = 170
    img[100:130, 60:140] = 20
    assert ff.smooth_patches(img) == []


def test_saturated_band_and_white_margin_are_not_smooth_patches():
    """Saturated bands are flat black and page margins flat white on any honest blot."""
    img = np.full((280, 360), 255, np.uint8)
    img[20:260, 20:340] = film(240, 320, seed=2)
    img[110:150, 80:200] = 0
    assert ff.smooth_patches(img) == []


def spliced(step_top=5, step_bottom=5, at=150, sigma=3.0, seed=0, h=480, w=320):
    """Two pieces of film joined at column `at`: the right piece sits `step` grey levels off,
    by `step_top` in the top half and `step_bottom` in the bottom half (a splice can flip from
    darker to brighter down its length, as the background of the two lanes varies)."""
    img = film(h, w, sigma=sigma, seed=seed).astype(np.int16)
    img[: h // 2, at:] += step_top
    img[h // 2:, at:] += step_bottom
    return np.clip(img, 0, 249).astype(np.uint8)


def test_vertical_splice_is_found():
    (s,) = ff.straight_seams(spliced())
    assert s["axis"] == "vertical" and abs(s["at"] - 150) <= 1
    assert s["span"][1] - s["span"][0] >= 0.7 * 480
    assert 3 <= s["step"] <= 7


def test_splice_whose_step_changes_sign_is_found():
    (s,) = ff.straight_seams(spliced(step_top=5, step_bottom=-5))
    assert abs(s["at"] - 150) <= 1 and s["span"][1] - s["span"][0] >= 0.7 * 480


def test_horizontal_splice_is_found():
    (s,) = ff.straight_seams(np.ascontiguousarray(spliced(w=480, h=320).T))
    assert s["axis"] == "horizontal" and abs(s["at"] - 150) <= 1


def test_unedited_film_has_no_seam():
    assert ff.straight_seams(film(480, 320, sigma=3.0, seed=4)) == []


def test_jpeg_block_grid_is_not_a_seam():
    """JPEG codes 8x8 blocks, so every 8th column steps a little on any JPEG: not a splice."""
    buf = io.BytesIO()
    Image.fromarray(film(480, 320, sigma=3.0, seed=5)).save(buf, format="JPEG", quality=60)
    assert ff.straight_seams(np.asarray(Image.open(buf).convert("L"))) == []


def test_edge_of_the_blot_against_the_page_is_not_a_seam():
    img = np.full((520, 400), 255, np.uint8)
    img[20:500, 40:360] = film(480, 320, sigma=3.0, seed=6)
    assert ff.straight_seams(img) == []


@pytest.mark.parametrize("page", [255, 160])
def test_blot_on_a_flat_page_of_any_shade_has_no_seam_or_patch(page):
    """Regression: a blot on a flat mid-grey page, not white, had its edges
    read as seams and the empty page as smooth patches. A flat area touching the border is page."""
    img = np.full((560, 440), page, np.uint8)
    img[40:520, 60:380] = film(480, 320, sigma=3.0, seed=7, level=120)
    assert ff.straight_seams(img) == [] and ff.smooth_patches(img) == []


def labelled_blot(seed=8):
    """White page; a flat grey marker-ladder column with dark tick marks and labels on the left;
    the blot (grainy film) to its right, behind a dark frame line. Regression: a smooth patch was
    flagged in the ladder column."""
    img = np.full((560, 480), 255, np.uint8)
    img[20:540, 10:90] = 150  # ladder column: flat grey, rendered
    for y in range(60, 520, 60):
        img[y:y + 4, 60:88] = 20  # tick mark
        img[y - 8:y + 12, 16:50] = np.where(np.random.default_rng(y).random((20, 34)) < 0.4, 20, 150)  # label
    img[20:540, 90:92] = 30  # frame line
    img[20:540, 92:412] = film(520, 320, sigma=4.0, seed=seed, level=150)
    return img


def test_marker_ladder_column_is_not_a_smooth_patch_or_seam():
    img = labelled_blot()
    assert ff.smooth_patches(img) == [] and ff.straight_seams(img) == []


def test_painted_patch_inside_a_labelled_blot_is_still_found():
    img = labelled_blot()
    img[200:330, 180:300] = 150
    (p,) = ff.smooth_patches(img)
    assert overlaps(p["region"], 200, 180, 330, 300)


def test_gentle_step_below_two_grey_levels_is_not_reported():
    assert ff.straight_seams(spliced(step_top=1, step_bottom=1)) == []


def test_splice_is_reported_in_original_coordinates_on_a_huge_figure():
    big = np.asarray(Image.fromarray(spliced(at=150)).resize((960, 1440), Image.NEAREST))  # 3x
    (s,) = ff.straight_seams(big, longest=480)
    assert abs(s["at"] - 450) <= 4 and s["region"][3] > 1000


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000), sigma=st.floats(1.0, 20.0))
@example(seed=2075, sigma=17.0)  # grains over 235 were masked as page white, starving the comparison
@example(seed=113, sigma=4.0)  # gap-filling made a run whose mean step (1.6) was under the 2 floor
@example(seed=113, sigma=6.0)  # same run on grainier film stepped 2.4: over the floor, not over its neighbours
def test_unedited_film_never_has_a_seam(seed, sigma):
    assert ff.straight_seams(film(480, 320, sigma=sigma, seed=seed)) == []


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000), at=st.integers(40, 280), step=st.sampled_from([-8, -5, -4, 4, 5, 8]))
def test_any_clear_splice_is_found(seed, at, step):
    found = ff.straight_seams(spliced(step_top=step, step_bottom=step, at=at, seed=seed))
    assert len(found) == 1 and abs(found[0]["at"] - at) <= 1


def imager(h=240, w=320, seed=0, dark=60.0, light=242.0, read=0.5, gain=0.08):
    """CCD-like blot background, `dark` around the edges and lightening smoothly to `light` in the
    middle (uneven background), with noise that depends on brightness: read noise plus shot noise
    growing with signal. With dark bands on a light background the signal is 255 - grey, so lighter
    areas are less grainy. Noise sources as described by Cytiva, 'Maximizing signal-to-noise ratio in
    Western blot analysis' (2025-07-28), and Bio-Rad, 'Image Acquisition for Western Blotting'
    (read 2026-12-16): shot noise follows the signal; read and dark noise do not."""
    y, x = np.mgrid[:h, :w]
    level = dark + (light - dark) * np.exp(-((x - w / 2) ** 2 + (y - h / 2) ** 2) / (2 * 40.0 ** 2))
    sigma = np.sqrt(read ** 2 + gain * (255 - level) ** 1.5)
    img = level + np.random.default_rng(seed).normal(0, 1, (h, w)) * sigma
    return np.clip(img, 0, 249).astype(np.uint8)


def test_imager_noise_that_falls_with_brightness_is_not_a_smooth_patch():
    """The light middle of an honest CCD image is far less grainy than its surroundings; that is
    physics, not retouching. Comparing every tile with one figure-wide grain flagged it."""
    img = imager()
    grain = ff._tiles(*ff._scaled(img, ff.VIEW_MAX), 16, 6)[0]
    r, c = grain.shape[0] // 2, grain.shape[1] // 2
    assert grain[r - 1:r + 1, c - 1:c + 1].mean() < 0.35 * np.median(grain)  # smooth enough to matter
    assert ff.smooth_patches(img) == []


@pytest.mark.parametrize("n", [0, 2])
def test_expected_grain_with_too_few_tiles_is_the_median(n):
    """Regression: a figure with no judged tiles crashed the fit (empty max)."""
    grain, bright = np.full((3, 4), 2.0), np.arange(12.0).reshape(3, 4) * 20
    judged = np.arange(12).reshape(3, 4) < n
    assert np.allclose(ff._expected_grain(grain, bright, judged, 2.0, 0.35), 2.0)


def test_painted_patch_is_found_against_grain_expected_at_its_brightness():
    img = imager(seed=1)
    img[16:96, 16:112] = 70  # brush fill over the darker, grainier corner
    found = ff.smooth_patches(img)
    assert len(found) == 1 and overlaps(found[0]["region"], 16, 16, 96, 112)


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000), dark=st.floats(60, 150), span=st.floats(20, 90),
       gain=st.floats(0.0, 0.12))
def test_honest_imager_noise_is_never_a_smooth_patch(seed, dark, span, gain):
    assert ff.smooth_patches(imager(seed=seed, dark=dark, light=dark + span, gain=gain)) == []


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000), sigma=st.floats(2.0, 30.0))
def test_unedited_film_is_never_flagged(seed, sigma):
    assert ff.smooth_patches(film(sigma=sigma, seed=seed)) == []


@pytest.mark.slow
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000), sigma=st.floats(3.0, 30.0),
       y=st.integers(0, 120), x=st.integers(0, 180), h=st.integers(64, 110), w=st.integers(64, 130))
def test_any_painted_patch_is_found(seed, sigma, y, x, h, w):
    img = film(sigma=sigma, seed=seed)
    img[y:y + h, x:x + w] = 180
    found = ff.smooth_patches(img)
    assert len(found) == 1 and overlaps(found[0]["region"], y, x, y + h, x + w)


def test_one_self_contained_compare_page_replaces_the_static_views(tmp_path):
    img, _ = plant(noise(), (10, 20), (90, 120), (40, 50), "hflip")
    Image.fromarray(img).save(tmp_path / "fig.png")
    out = tmp_path / "out"
    assert ff.main(["--input", str(tmp_path / "fig.png"), "--output", str(out)]) == 0
    page = (out / "compare.html").read_text(encoding="utf-8")
    # Opens from disk with no server or network: every image is inline, nothing is fetched.
    assert "http://" not in page and "https://" not in page and "<link" not in page
    # Original and high-pass only: the levels view is the original through an adjustable filter.
    assert page.count("data:image/png;base64,") == 2
    for view, label in (("original", "Original"), ("levels", "Levels"), ("highpass", "High-pass")):
        assert f'value="{view}">{label}' in page
    # A draggable curve (input grey level -> output) drives the levels view through a lookup table.
    original, _, (black, white) = ff.views(img)
    assert 'id="curve"' in page and 'id="black"' not in page
    assert f"const START = [[{black}, 0], [{white}, 255]];" in page
    assert f"const HIST = {json.dumps(np.bincount(original.ravel(), minlength=256).tolist())};" in page
    assert page.count('<feFunc') == 3 and page.count('type="table"') == 3
    assert 'color-interpolation-filters="sRGB"' in page
    assert "published" not in page.lower()
    # One curtain, over the whole figure; findings show only as boxes on it.
    assert page.count('class="cmp') == 1 and "Finding 1" not in page
    # The curtain bar carries a handle with left/right arrows, so it reads as draggable.
    assert '<div class="knob" aria-hidden="true">&#9664;&#9654;</div>' in page
    # The levels curve sits beside the image, not above it.
    assert page.index('class="cmp"') < page.index('id="curve"')
    # Regression: in a real browser, pressing on an <img> starts a native image drag that steals the
    # pointer after a few pixels, so the curtain barely moved. Images must take no pointer events.
    assert page.count("<img") == page.count('draggable="false"') == 2
    assert ".cmp img{display:block;max-width:100%;height:auto;pointer-events:none" in page
    assert str(tmp_path) not in page
    assert not (out / "figures" / "views.png").exists()
    assert not list((out / "figures").glob("finding_*.png"))
    assert "](compare.html)" in (out / "report.md").read_text(encoding="utf-8")
    assert "compare.html" in (out / "reproducibility" / "checksums.sha256").read_text()


def test_painted_patch_is_reported(tmp_path):
    img = film()
    img[64:160, 96:224] = 178
    Image.fromarray(img).save(tmp_path / "fig.png")
    out = tmp_path / "out"
    assert ff.main(["--input", str(tmp_path / "fig.png"), "--output", str(out)]) == 0
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["summary"]["verdict"] == "needs_human_review"  # not "none_found": a patch needs review
    assert result["summary"]["smooth_patches"] == 1
    assert len(result["data"]["smooth_patches"]) == 1
    assert "Smooth patches" in (out / "report.md").read_text(encoding="utf-8")


def test_splice_is_reported(tmp_path):
    Image.fromarray(spliced()).save(tmp_path / "fig.png")
    out = tmp_path / "out"
    assert ff.main(["--input", str(tmp_path / "fig.png"), "--output", str(out)]) == 0
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["summary"]["verdict"] == "needs_human_review"
    assert result["summary"]["straight_seams"] == 1
    (s,) = result["data"]["straight_seams"]
    assert s["axis"] == "vertical" and abs(s["at"] - 150) <= 1
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Straight seams" in report and "| L1 | vertical |" in report
    page = (out / "compare.html").read_text(encoding="utf-8")
    assert 'stroke="rgb(0, 158, 115)"' in page  # Okabe-Ito bluish green box on the curtain


def test_examine_runs_all_three_checks_with_their_verdict():
    r = ff.examine(spliced())
    assert r["verdict"] == "needs_human_review" and len(r["straight_seams"]) == 1
    assert r["findings"] == [] and r["smooth_patches"] == []
    assert ff.examine(film(480, 320, sigma=3.0, seed=4))["verdict"] == "none_found"


def test_examine_thresholds_and_skipping_the_slow_scan():
    img, _ = plant(noise(), (10, 20), (90, 120), (40, 50), "shift")
    assert ff.examine(img)["findings"] and ff.examine(img, duplications=False)["findings"] == []
    # A seam of 3.9-like strength disappears once the floor is raised above it.
    assert ff.examine(spliced(), seam_step=8.0)["straight_seams"] == []


def test_compare_page_string_is_what_write_compare_page_writes(tmp_path):
    img = spliced()
    r = ff.examine(img)
    ff.write_compare_page(img, "fig.png", r["verdict"], r["findings"], r["smooth_patches"],
                          tmp_path / "c.html", r["straight_seams"])
    page = ff.compare_page(img, "fig.png", r["verdict"], r["findings"], r["smooth_patches"], r["straight_seams"])
    assert page == (tmp_path / "c.html").read_text(encoding="utf-8")


def test_triage_notebook_runs_headless_over_a_folder(tmp_path):
    """The marimo notebook, run as a plain script (no browser), screens a folder end to end."""
    pytest.importorskip("marimo")
    Image.fromarray(spliced()).save(tmp_path / "seam.png")
    Image.fromarray(film(480, 320, sigma=3.0, seed=4)).save(tmp_path / "clean.png")
    r = subprocess.run([sys.executable, str(SCRIPT.parent / "figure_forensics_triage.py"),
                        "--folder", str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "seam.png" in r.stdout and "clean.png" in r.stdout and "needs_human_review" in r.stdout


def run_demo(out):
    subprocess.run([sys.executable, str(SCRIPT), "--demo", "--output", str(out)], check=True)
    return out


def test_demo_finds_both_planted_copies(tmp_path):
    out = run_demo(tmp_path / "out")
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["summary"]["verdict"] == "needs_human_review"
    assert sorted(f["transform"] for f in result["data"]["findings"]) == ["hflip", "shift"]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "not a medical device" in report
    assert str(tmp_path) not in report
    assert (out / "figures" / "overlay.png").is_file()
    assert (out / "tables" / "findings.tsv").is_file()
    for name in ("commands.sh", "environment.yml", "checksums.sha256"):
        assert (out / "reproducibility" / name).is_file()


@pytest.mark.demo_snapshot
def test_demo_output_matches_snapshot(tmp_path):
    assert demo_runner.demo_outputs("figure-forensics", tmp_path) == snapshot({'report.md': """\
# Figure Forensics

**Skill**: figure-forensics 0.1.0
**Input**: synthetic_blot.png
**Verdict**: needs_human_review (2 duplications, 0 smooth patches, 0 straight seams)

## Duplications

| # | Kind | Pairs | Region a (x0,y0,x1,y1) | Region b (x0,y0,x1,y1) |
|---|---|---|---|---|
| 1 | hflip | 1507 | 146,37,203,103 | 357,37,414,103 |
| 2 | shift | 1372 | 76,36,133,103 | 286,36,343,103 |

![Overlay](figures/overlay.png)

Each row needs further investigation by a person; it is not proof of manipulation. `shift` means region b repeats region a; `hflip`/`vflip` mean it repeats it mirrored left-right/top-bottom; `rot180` turned half round; `rot90` turned a quarter turn (either way). Which region is the original cannot be told.

## Smooth patches

None found. Figures with no grain at all (drawn, or exported clean) are not judged, and patches under about 40 px across (more on figures over 1600 px) are missed.

## Straight seams

None found. Seams that step under 2 grey levels, run under about 190 px (more on figures over 1600 px), lie at an angle, or blend over several pixels are missed.

## Compare

Open [compare.html](compare.html) in a browser (no server needed). A curtain slides between any two views of the figure: original, levels stretched to its own range, and high-pass (only fine grain kept). Look for smears or brush strokes that show only once stretched, and for areas that are flat in high-pass while the rest of the film is grainy.

## Parameters

- `block`: 16
- `min_blocks`: 30
- `min_std`: 4.0

---

## Disclaimer

*ClawBio is a research and educational tool. It is not a medical device and does not provide clinical diagnoses. Consult a healthcare professional before making any medical decisions.*
""", 'result.json': """\
{
  "skill": "figure-forensics",
  "version": "0.1.0",
  "completed_at": "<TIMESTAMP>",
  "input_checksum": "sha256:031cadd331e0395486e7d87cd13ef931f6993d0e8d04f2f1c53200e32b1851b3",
  "datasets": [],
  "summary": {
    "verdict": "needs_human_review",
    "findings": 2,
    "smooth_patches": 0,
    "straight_seams": 0
  },
  "data": {
    "file": "synthetic_blot.png",
    "parameters": {
      "block": 16,
      "min_blocks": 30,
      "min_std": 4.0
    },
    "findings": [
      {
        "transform": "hflip",
        "pairs": 1507,
        "region_a": [
          146,
          37,
          203,
          103
        ],
        "region_b": [
          357,
          37,
          414,
          103
        ]
      },
      {
        "transform": "shift",
        "pairs": 1372,
        "region_a": [
          76,
          36,
          133,
          103
        ],
        "region_b": [
          286,
          36,
          343,
          103
        ]
      }
    ],
    "smooth_patches": [],
    "straight_seams": []
  }
}\
""", 'tables/findings.tsv': """\
n	transform	pairs	a_x0	a_y0	a_x1	a_y1	b_x0	b_y0	b_x1	b_y1
1	hflip	1507	146	37	203	103	357	37	414	103
2	shift	1372	76	36	133	103	286	36	343	103
"""})


@pytest.mark.slow
def test_rerun_is_byte_identical_and_checksums_verify(tmp_path):
    a, b = run_demo(tmp_path / "a"), run_demo(tmp_path / "b")
    for rel in ("report.md", "tables/findings.tsv", "figures/overlay.png", "reproducibility/checksums.sha256"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes()
    for line in (a / "reproducibility" / "checksums.sha256").read_text().splitlines():
        digest, rel = line.split("  ")
        assert hashlib.sha256((a / rel).read_bytes()).hexdigest() == digest
