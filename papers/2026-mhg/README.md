# DHd 2027 — Middle High German abstract: reproduction kit

Scripts and frozen outputs behind Tabelle 2 and Abbildungen 1–4 of
*Stilometrie mit LambdaG für die mittelhochdeutsche Literatur* (DHd 2027,
Marburg). Paper link: *added upon publication.* The abstract cites the
archived version of this repository that first contained this kit, 1.1.0:
[10.5281/zenodo.24821871](https://doi.org/10.5281/zenodo.24821871).
The Middle High German pattern list, its builders and their provenance are in
`posnoise_lists/`, `tools/` and `docs/posnoise_lists.md`.

## Exhibit ↔ script map

| Exhibit | Producer | Inputs |
|---|---|---|
| Tabelle 1 (list examples) | entries of `posnoise_lists/POSNoise_PatternList_Gmh_v0.2.txt` | — |
| Tabelle 2 (evaluation at 1,000 / 2,000 / 3,000 tokens) | `make_dhd_figures.py score clean` → `render_dhd.py` `table_eval` | `data/mhd_test_2/`, the reference corpus |
| Abbildung 1 (how LambdaG works) | `render_dhd.py` `fig_architecture` | — |
| Abbildung 2 (token heat map) | `render_dhd.py` `fig_tokens` | `final/scores_clean.json` |
| Abbildungen 3 and 4 (Kaiserchronik) | `kch_clean_rerun.py clean` → `render_dhd.py` `fig_kch_profile`, `fig_kch_heatmap` | `data/KCh_analysis/`, `data/mhd_test_background_Chk/`, the reference corpus |
| Figures quoted in Abschnitt 4.4, seed spread | `kch_clean_rerun.py mark` | `final/kch_vectors_clean*.npz` |

`final/` holds the frozen outputs: `scores_clean.json` (evaluation, heat-map
tokens), `kch_vectors_clean.npz` and `kch_vectors_clean_s43.npz` /
`_s44.npz` (the chronicle against every comparison fragment, raw and
calibrated, with the calibration scores), `tabelle2.md`, the figures as PNG
and PDF, and the run logs. `scores_repro.json` and `kch_vectors_repro.npz`
reproduce the submitted version of the abstract (see below);
`kch_analysis_vectors_2026-08-27.npz` is that version's own output, against
which `kch_clean_rerun.py repro` checks itself.

## Data

All texts come from the *Referenzkorpus Mittelhochdeutsch* (ReM), version 1.0
(Klein, Wegera, Dipper and Wich-Reif 2016, CC BY-SA 4.0), in its four-column
tab layout (transcription, lemma, HiTS tag, morphology; one token per line),
one file per witness, named by ReM text id with witness suffix
(`M342-G1.txt`). A later extraction (version 2.1) differs from these files in a
few lines per text, so the files are pinned by hash:

- `rem_manifest.tsv` — the 398 files of the reference population, with SHA-256;
- `data_manifest.tsv` — the 25 files the analyses read, under the names the
  scripts expect (author and title), each byte-identical to a ReM file.

`python setup_data.py <REM_DIR>` checks every hash and writes `data/`. No
corpus text is stored here apart from the 60-token excerpt drawn in
Abbildung 2 (in `scores_clean.json`, from ReM M342-G1).

## Rerunning

```bash
pip install -e ".[numba,dev]"            # from the repository root
cd papers/2026-mhg
python setup_data.py /path/to/rem          # the 398 ReM 1.0 tab files
export REM_DIR=/path/to/rem
python make_dhd_figures.py score clean     # Tabelle 2, heat maps   (~10 min)
python kch_clean_rerun.py clean            # Kaiserchronik, seed 42 (~2 h)
python kch_clean_rerun.py clean 43         # further seeds of the reference draws
python kch_clean_rerun.py clean 44
python kch_clean_rerun.py mark             # per-text figures of Abschnitt 4.4
python make_dhd_figures.py render          # Abbildungen 1-4, tabelle2.md
```

Parameters as in the abstract: lemma stream, POSNoise windows of 30 tokens
(evaluation) or 100 tokens (Kaiserchronik), order-10 Kneser–Ney, r = 30
(evaluation) or r = 100 (Kaiserchronik) reference grammars, a logistic
calibrator fitted on pairs of the same length as the pairs it scores.

## Corrections relative to the submitted abstract

Each changed numbers; the `repro` modes reproduce the submitted values exactly,
so the effect of each correction can be checked.

**The reference population held the analysed texts.** The submitted runs
excluded reference files by name, and the analysed files were named by author
and title while the reference files carry ReM ids, so nothing was excluded.
Every ReM file of an analysed author is now left out: 394 of 398 documents
remain for the evaluation (the three test witnesses and a second Tristan
witness, M341-G1, are out), 358 for the Kaiserchronik (its own nine files and
every file of a comparison author, including Lambrecht's *Tobias* and the
*Pilatus*, which ReM ascribes to Herbort von Fritzlar with a question mark).

**One comparison text was another work.** The file used as Herbort von
Fritzlar's *Liet von Troye* was ReM M341-G1, fragments of Gottfried's
*Tristan*. The column is now Herbort's Heidelberg witness H (M541H1-N).

**A six-pair calibrator is not reported.** The 3 × 3 author grid of the
submitted version was calibrated on six training pairs, which yields
log-likelihood ratios of up to 29; the abstract now quotes only the signs of
that grid, and the heat maps carry no calibrated value.
