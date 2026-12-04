"""Lay out the input folders of this kit from a local copy of ReM.

    python setup_data.py <REM_DIR>

<REM_DIR> holds the ReM texts in the four-column tab layout (transcription, lemma, HiTS tag,
morphology; one token per line), one file per witness, named by ReM text id with witness
suffix (M342-G1.txt, M121y1-N.txt, ...). rem_manifest.tsv lists the 398 files the runs used,
with their sha256; data_manifest.tsv lists the 25 files that are copied, under the names the
scripts read, into

    data/mhd_test_2/               the three works of the evaluation (Abschnitt 4.3)
    data/mhd_test_background_Chk/  the 20 comparison texts of the Kaiserchronik analysis
    data/KCh_analysis/             the Kaiserchronik (two files)

Every file is checked against its sha256. A mismatch is reported and the run stops: an
extraction from a later ReM release (v2.1, CorA-XML) differs from these files in a few lines
per text, and the reported numbers hold only for the files listed here.
"""
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(rem_dir):
    rem_dir = Path(rem_dir)
    bad = []
    for line in (HERE / "rem_manifest.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        name, h = line.split("\t")
        p = rem_dir / name
        if not p.exists():
            bad.append(f"missing {name}")
        elif sha(p) != h:
            bad.append(f"sha256 differs: {name}")
    extra = sorted({p.name for p in rem_dir.glob("*") if p.is_file()}
                   - {ln.split("\t")[0] for ln in
                      (HERE / "rem_manifest.tsv").read_text(encoding="utf-8").splitlines()[1:]})
    if bad:
        sys.exit("reference corpus does not match rem_manifest.tsv:\n  " + "\n  ".join(bad))
    if extra:
        sys.exit(f"{len(extra)} file(s) in {rem_dir} not in rem_manifest.tsv (the reference "
                 f"population is every file of that folder): {extra[:5]}")
    for line in (HERE / "data_manifest.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        folder, name, rem_name, h = line.split("\t")
        dst = HERE / "data" / folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rem_dir / rem_name, dst)
        assert sha(dst) == h, dst
    print(f"398 reference files verified; 25 input files written under {HERE / 'data'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
