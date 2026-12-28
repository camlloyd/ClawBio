"""Figure Forensics triage: screen a folder of figures, sort by what was found, open any one in the curtain.

App:    uv run --extra figure-forensics marimo run skills/figure-forensics/figure_forensics_triage.py -- --folder DIR
Edit:   uv run --extra figure-forensics marimo edit skills/figure-forensics/figure_forensics_triage.py -- --folder DIR
Script: uv run --extra figure-forensics python skills/figure-forensics/figure_forensics_triage.py --folder DIR

No PEP 723 header: the notebook imports the skill's module, which needs the ClawBio package, so it runs in
the repository's environment rather than an isolated script one.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Figure Forensics triage")


@app.cell
def _():
    import os
    import sys
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path

    import marimo as mo

    # A plain import (not spec_from_file_location), so pool workers can import it by name too.
    sys.path.insert(0, str(mo.notebook_dir() or Path(__file__).resolve().parent))
    import figure_forensics as ff

    IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return IMAGE_TYPES, Path, ProcessPoolExecutor, as_completed, ff, mo, os


@app.cell
def _(ff, mo):
    folder = mo.ui.text(value=str(mo.cli_args().get("folder") or ff.DEMO.parent), label="Folder",
                        full_width=True)
    dups = mo.ui.checkbox(value=False, label="Duplication scan (slow on large scans)")
    # debounce: re-check the folder when a slider is released, not at every step of the drag.
    grain = mo.ui.slider(0.10, 0.60, step=0.05, value=0.35, debounce=True, show_value=True,
                         label="Smooth patch: grain below x median")
    seam_step = mo.ui.slider(1.0, 8.0, step=0.5, value=2.0, debounce=True, show_value=True,
                             label="Seam: min step (grey levels)")
    seam_ratio = mo.ui.slider(1.5, 5.0, step=0.25, value=2.5, debounce=True, show_value=True,
                              label="Seam: x same-grid neighbours")
    mo.vstack([
        mo.md("# Figure Forensics triage\n"
              "Screens a folder with the figure-forensics checks. Every flagged row needs further investigation "
              "by a person; none is proof of manipulation. Select a row to open it in the curtain view."),
        folder,
        mo.hstack([dups, grain, seam_step, seam_ratio], justify="start"),
    ])
    return dups, folder, grain, seam_ratio, seam_step


@app.cell
def _(ProcessPoolExecutor, os):
    # Results for the session, keyed by file, its mtime and the settings, so going back to earlier slider
    # values or a sample already seen checks nothing again. A deliberate cache that later cells fill and
    # no cell reacts to; mo.cache does not fit because the results come back from worker processes.
    done = {}
    pool = ProcessPoolExecutor(max_workers=os.cpu_count() or 1)
    return done, pool


@app.cell
def _(IMAGE_TYPES, Path, folder):
    folder_dir = Path(folder.value).expanduser()
    paths = (sorted(p for p in folder_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES)
             if folder_dir.is_dir() else [])
    return folder_dir, paths


@app.cell
def _(as_completed, done, dups, ff, grain, mo, paths, pool, seam_ratio, seam_step):
    settings = dict(duplications=dups.value, grain_ratio=grain.value, seam_step=seam_step.value,
                    seam_ratio=seam_ratio.value)
    keys = {p: (str(p), p.stat().st_mtime, *settings.values()) for p in paths}
    jobs = {pool.submit(ff.examine_file, str(p), **settings): p for p in paths if keys[p] not in done}
    if jobs:
        with mo.status.progress_bar(total=len(jobs), title=f"Checking {len(jobs)} figures",
                                    remove_on_exit=True) as bar:
            for job in as_completed(jobs):
                done[keys[jobs[job]]] = job.result()
                bar.update()
    results = {p: done[keys[p]] for p in paths}
    return (results,)


@app.cell
def _(results):
    rows = sorted(({
        "image": p.name,
        "verdict": r["verdict"],
        "duplications": len(r["findings"]),
        "smooth patches": len(r["smooth_patches"]),
        "straight seams": len(r["straight_seams"]),
        "lowest grain ratio": min((s["grain_ratio"] for s in r["smooth_patches"]), default=None),
        "strongest seam step": max((s["step"] for s in r["straight_seams"]), default=None),
    } for p, r in results.items()), key=lambda row: (row["verdict"] == "none_found", row["image"]))
    return (rows,)


@app.cell
def _(folder_dir, mo, rows):
    flagged = sum(row["verdict"] != "none_found" for row in rows)
    table = mo.ui.table(rows, selection="single", page_size=20, label=(
        f"{len(rows)} images in {folder_dir.name or folder_dir}: {flagged} need human review"
        if rows else f"No images found in {folder_dir}"))
    table
    return (table,)


@app.cell
def _(mo, rows):
    # Run as a script, print the table (tab-separated) for use outside the browser.
    if mo.app_meta().mode == "script":
        for row in rows:
            print("\t".join(str(v) for v in row.values()))
    return


@app.cell
def _(ff, mo, paths, results, table):
    mo.stop(not table.value, mo.md("_Select a row to open the curtain view: drag the orange handle; "
                                   "the levels curve is beside the image._"))
    chosen = next(p for p in paths if p.name == table.value[0]["image"])
    found = results[chosen]
    mo.iframe(ff.compare_page(ff.load_grey(chosen), chosen.name, found["verdict"], found["findings"],
                              found["smooth_patches"], found["straight_seams"]), height="1100px")
    return


if __name__ == "__main__":
    app.run()
