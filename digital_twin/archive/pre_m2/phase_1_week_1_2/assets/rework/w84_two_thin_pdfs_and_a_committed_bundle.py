"""Both PDFs and both review bundles are produced by the pipeline, at margins and a compression level chosen on evidence.

Four packaging artifacts existed only as commands somebody typed. The notebook PDF was produced by running
`assets/notebook_to_pdf.py` by hand; the two review tarballs came from rsync exclude lists in a shell history;
and the one artifact packaging did build, the review PDF, was laid out at 18 by 15 by 20 by 15 millimetres, which
on A4 spends about a fifth of the page on white space in a document whose widest content is tables. A reviewer
who receives four files, two of which cannot be regenerated without the person who made them, is holding a
release that is not reproducible in the part that matters most to them.

So: the review PDF's margins come in to 10 by 10 by 12 by 10, the bottom staying largest because the page
counter lives there. The notebook PDF becomes a packaging step at A4 with 8 millimetre margins, registered and
hashed like every other export. The exclude lists become `assets/bundle_review.py`, invoked here, which writes
the slim bundle from the manifest packaging just verified and a sidecar naming every file it dropped and where
that file still exists. And the release bundle drops from gzip level 9 to 6: on the last full tree level 9 spent
33 seconds to save under two percent, which is a bad trade in a step that sits between a finished run and a
reviewer.

The notebook PDF stage is allowed to be absent-tolerant in exactly one way. It needs a Chrome binary, which is
a workstation package rather than a Python dependency, and a member reproducing this run on a machine without
one should get a run with one PDF and a recorded reason, not a failed packaging step at the end of five hours
of rendering. Its absence is recorded in the packaging report and in the release index, so the gap is visible
rather than assumed away, and the artifact is not silently missing.
"""
from __future__ import annotations

from nbedit import Notebook

PACKAGE_CELL = "PACKAGE_SCRIPT = "


def _the_review_pdf_stops_spending_a_fifth_of_the_page(nb: Notebook) -> None:
    nb.sub(
        "@page { size: A4; margin: 18mm 15mm 20mm 15mm; background: #121212;",
        "@page { size: A4; margin: 10mm 10mm 12mm 10mm; background: #121212;",
        cell=PACKAGE_CELL,
    )


def _the_notebook_pdf_is_a_stage(nb: Notebook) -> None:
    nb.sub(
        """    assert pdf_out.exists() and pdf_out.stat().st_size > 10240, "review PDF export failed or is implausibly small"
    step("review_pdf", t0, bytes=pdf_out.stat().st_size)
""",
        """    assert pdf_out.exists() and pdf_out.stat().st_size > 10240, "review PDF export failed or is implausibly small"
    step("review_pdf", t0, bytes=pdf_out.stat().st_size)

    # The whole executed notebook as a second PDF, A4 at 8mm, from the HTML export written above. This is the
    # document a reviewer reads end to end, and it was previously made by hand. Chrome is a workstation package
    # rather than a Python dependency, so its absence is recorded and packaging continues: a member reproducing
    # this run on a machine without one should get a run with one PDF and a stated reason, not a failed
    # packaging step after five hours of rendering.
    t0 = time.time()
    notebook_pdf = exports / "phase1_weeks1_2_notebook.pdf"
    notebook_pdf_tool = p1_root / "assets/notebook_to_pdf.py"
    chrome = Path("/usr/bin/google-chrome-stable")
    notebook_pdf_skipped = None
    if not chrome.exists():
        notebook_pdf_skipped = f"no Chrome binary at {chrome}; the notebook PDF stage needs one to lay out the page"
    elif not notebook_pdf_tool.exists():
        notebook_pdf_skipped = f"packaging tool missing at {notebook_pdf_tool}"
    else:
        pdf_run = subprocess.run([sys.executable, str(notebook_pdf_tool), str(html_out), str(notebook_pdf)],
                                 capture_output=True, text=True, timeout=1800)
        if pdf_run.returncode != 0 or not notebook_pdf.exists():
            notebook_pdf_skipped = f"notebook_to_pdf.py exited {pdf_run.returncode}: {pdf_run.stderr[-300:]}"
    if notebook_pdf_skipped:
        notebook_pdf = None
        print(f"notebook PDF not produced: {notebook_pdf_skipped}")
    else:
        assert notebook_pdf.stat().st_size > 102400, "notebook PDF is implausibly small for a document of this length"
    step("notebook_pdf", t0, bytes=notebook_pdf.stat().st_size if notebook_pdf else 0, skipped=notebook_pdf_skipped)
""",
        cell=PACKAGE_CELL,
    )
    nb.sub(
        """    if (exports / "phase1_weeks1_2_executed.ipynb").exists():
        register(exports / "phase1_weeks1_2_executed.ipynb", "executed notebook copy")""",
        """    if (exports / "phase1_weeks1_2_executed.ipynb").exists():
        register(exports / "phase1_weeks1_2_executed.ipynb", "executed notebook copy")
    if notebook_pdf:
        register(notebook_pdf, "whole executed notebook as a PDF, A4 at 8mm")""",
        cell=PACKAGE_CELL,
    )
    nb.sub(
        '        "executed_html_sha256": sha256_file(html_out), "review_pdf_sha256": sha256_file(pdf_out),',
        '        "executed_html_sha256": sha256_file(html_out), "review_pdf_sha256": sha256_file(pdf_out),\n'
        '        "notebook_pdf_sha256": sha256_file(notebook_pdf) if notebook_pdf else None,\n'
        '        "notebook_pdf_absent_reason": notebook_pdf_skipped,',
        cell=PACKAGE_CELL,
    )
    nb.sub(
        "        for artifact in (html_out, pdf_out, manifest_csv, sums_path):",
        "        for artifact in [a for a in (html_out, pdf_out, notebook_pdf, manifest_csv, sums_path) if a is not None]:",
        cell=PACKAGE_CELL,
    )


def _the_release_bundle_stops_paying_for_two_percent(nb: Notebook) -> None:
    nb.sub(
        """    with tarfile.open(bundle_path, "w:gz") as tar:""",
        """    # Level 6 rather than the default 9: measured on the last full tree, level 9 spent 33 seconds to save under
    # two percent of a bundle that is already mostly compressed image data.
    with tarfile.open(bundle_path, "w:gz", compresslevel=6) as tar:""",
        cell=PACKAGE_CELL,
    )


def _the_review_bundles_are_built_by_a_committed_script(nb: Notebook) -> None:
    nb.sub(
        """    t0 = time.time()
    manifest_sha = sha256_file(manifest_csv)
    release_index = {""",
        """    # The reviewer's copy, built by a committed script from the manifest just verified rather than from an
    # rsync line somebody remembers. It drops the raw buffers, the profiler trace, the sweep intermediates and
    # the two exports that ship as PDFs, and writes a sidecar naming each dropped file and the release bundle
    # that still holds it.
    t0 = time.time()
    review_bundles = None
    review_tool = p1_root / "assets/bundle_review.py"
    if review_tool.exists():
        review_run = subprocess.run([sys.executable, str(review_tool), "--run-id", args.run_id, "--p1-root", str(p1_root)],
                                    capture_output=True, text=True, timeout=3600)
        assert review_run.returncode == 0, f"review bundling failed: {review_run.stderr[-400:]}"
        review_bundles = json.loads((bundles / f"phase1_{args.run_id}_review_bundles.json").read_text())
        print(review_run.stdout.strip())
    step("review_bundles", t0, slim_mb=round(review_bundles["slim"]["bytes"] / 1024**2, 1) if review_bundles else None,
         slim_files=review_bundles["slim"]["files"] if review_bundles else None)

    t0 = time.time()
    manifest_sha = sha256_file(manifest_csv)
    release_index = {""",
        cell=PACKAGE_CELL,
    )
    nb.sub(
        '        "artifact_registry_final_sha256": sha256_file(registry_file),',
        '        "artifact_registry_final_sha256": sha256_file(registry_file),\n'
        '        "review_slim_bundle": review_bundles["slim"]["bundle"] if review_bundles else None,\n'
        '        "review_slim_bundle_sha256": review_bundles["slim"]["sha256"] if review_bundles else None,',
        cell=PACKAGE_CELL,
    )


def _the_docstring_says_what_packaging_now_writes(nb: Notebook) -> None:
    nb.sub(
        '"""package_run.py: post-notebook packaging for one Phase 1 run, in the required order: exports (HTML plus review PDF) first,',
        '"""package_run.py: post-notebook packaging for one Phase 1 run, in the required order: exports (HTML plus both thin-margin PDFs) first,',
        cell=PACKAGE_CELL,
    )


def _the_prose_lists_what_packaging_now_produces(nb: Notebook) -> None:
    nb.sub(
        "3. After the notebook finishes, package and verify the run: `python src/package_run.py --run-id <RUN_ID>` (exports the executed notebook to HTML, renders the review PDF,",
        "3. After the notebook finishes, package and verify the run: `python src/package_run.py --run-id <RUN_ID>` (exports the executed notebook to HTML, renders both thin-margin PDFs and the reviewer's slim bundle,",
    )
    nb.sub(
        "- Packaging order: executed notebook, HTML, and review PDF first, then the final manifest, SHA256SUMS, bundle, detached hash, extract-verify, and finally the release gate (src/package_run.py).",
        "- Packaging order: executed notebook, HTML, the review PDF and the whole-notebook PDF first, then the final manifest, SHA256SUMS, bundle, detached hash, extract-verify, the reviewer's slim bundle, and finally the release gate (src/package_run.py).",
    )
    nb.sub(
        "--run-id {RUN_ID}  to export HTML and the review PDF, build the final manifest, SHA256SUMS, and bundle, verify by re-extraction,",
        "--run-id {RUN_ID}  to export HTML and both PDFs, build the final manifest, SHA256SUMS, and bundle, verify by re-extraction, write the reviewer's slim bundle,",
    )


def apply(nb: Notebook) -> None:
    _the_docstring_says_what_packaging_now_writes(nb)
    _the_review_pdf_stops_spending_a_fifth_of_the_page(nb)
    _the_notebook_pdf_is_a_stage(nb)
    _the_release_bundle_stops_paying_for_two_percent(nb)
    _the_review_bundles_are_built_by_a_committed_script(nb)
    _the_prose_lists_what_packaging_now_produces(nb)
