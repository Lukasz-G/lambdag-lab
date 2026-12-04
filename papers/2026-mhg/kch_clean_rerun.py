"""Kaiserchronik vectors of the DHd 2027 abstract (Abschnitt 4.4, Abbildungen 3 and 4).

    python kch_clean_rerun.py repro        # the submitted run, reproduced
    python kch_clean_rerun.py clean        # corrected design, seed 42
    python kch_clean_rerun.py clean 43     # the same with another seed for the reference draws
    python kch_clean_rerun.py mark         # per-text summary of every clean seed

Inputs: data/ (written by setup_data.py) and the 398 ReM 1.0 files in REM_DIR.

repro replays the submitted run in its call order (one random generator serves every score,
so the order fixes the numbers): calibration on 300 pairs of comparison fragments, the
chronicle against itself, the chronicle against every comparison fragment. Its inputs are
the submitted ones, including the file that was used under the name "Herbort von Fritzlar,
Liet von Troye": ReM M341-G1, which is a witness of Gottfried's Tristan (fragments f1/f + m).
Reference: the 398 ReM files minus the nine Kaiserchronik files (M121*), 389 documents.
Control: LamG_km and LamG equal the cached vectors of 2026-08-27 to max abs diff <= 1e-9.

clean corrects three things. (1) The Herbort column is Herbort: ReM M541H1-N, the first file
of the Heidelberg witness H. (2) The reference loses every ReM file of the Kaiserchronik and of
each comparison author, not only the comparison files themselves: all witnesses of the 20
comparison works, Lambrecht's Tobias (M226), the Tristan fragments (M341) and the Pilatus
(M158), which ReM assigns to Herbort with a question mark; 40 files out, 358 kept.
(3) Calibration pairs are drawn as before (random.Random(42), 150 same / 150 different
author), now from the corrected texts. Seeds other than 42 change only the
reference draws of LambdaG; they skip the chronicle-against-itself matrix, which no figure
uses.

Per-text statistic (render_dhd.py kch()): for each chronicle fragment and comparison text,
the mean calibrated Lambda_G over that text's comparison fragments (at most 12 per text).

Not corrected, and stated in the text: the Vorau codex-mates of the chronicle (M022, M023,
M028, M087, M116, M138, M149, M223) stay in the reference, and Lambrecht's Alexander (M009)
comes from the same codex; verses the chronicle shares with the Rolandslied are not masked;
calibration pairs and comparison columns are cut from the same 20 texts.

Output: final/kch_vectors_<mode>[_s<seed>].npz with the keys the renderer reads plus the raw
scores, the calibration scores and the reference size.
"""
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "lambdag.py").exists())   # holds lambdag.py
DATA = HERE / "data"                                                   # see setup_data.py
OUT = HERE / "final"
sys.path.insert(0, str(ROOT))

# ---- parameters of the submitted run -----------------------------------------------------
KCH_DIR = DATA / "KCh_analysis"
MHD_TEST_DIR = DATA / "mhd_test_background_Chk"
MHD_REF_DIR = Path(os.environ.get("REM_DIR", r"D:\Corpora\MHD"))      # the 398 ReM files
LANG, SNIPPET_WORDS, FRAG_WORDS, FRAG_STEP = "gmh", 100, 3000, 3000
N_CALIB_PAIRS, MAX_MHD_FRAGS_PER_AUTHOR = 300, 12
EMIT, LOWERCASE = "lemma", True
DROP_POS, DROP_LEMMA = {"FM"}, {"[!]"}
N, R, ENGINE, SEED = 10, 100, "kn", 42
CACHED = HERE.parent / "kch_analysis_vectors.npz"          # the submitted run's vectors
if not CACHED.exists():
    CACHED = HERE / "final" / "kch_analysis_vectors_2026-08-27.npz"

# the submitted run read ReM M341-G1 (Tristan f1/f + m) under Herbort's name
SUBMITTED_SUBSTITUTE = {"Herbort_von_Fritzlar__Liet_von_Troye": "M341-G1.txt"}
# ReM work codes of the comparison texts (each file is byte-identical to a ReM file; see
# data_manifest.tsv), plus the other ReM files by a comparison author
COMPARISON_WORK_CODES = ("M013", "M357", "M342", "M312", "M106", "M541", "M317", "M334",
                         "M315", "M319", "M205", "M009", "M359", "M336", "M008", "M314",
                         "M343", "M325")
SAME_AUTHOR_CODES = ("M226",    # Pfaffe Lambrecht: Tobias
                     "M341",    # Gottfried von Strassburg: Tristan (f1/f + m)
                     "M158")    # Pilatus, which ReM assigns to "Herbort von Fritzlar (?)"
EXPECTED_REFERENCE = {"repro": 389, "clean": 358}
CLEAN_SEEDS = (42, 43, 44)


# ---- loading, verbatim from the submitted run ---------------------------------------------
def load_tagged(path):
    toks = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        c = line.split("\t")
        if len(c) < 3:
            continue
        surf, lemma, pos = c[0], c[1], c[2]
        if set(pos.split("+")) & DROP_POS or lemma in DROP_LEMMA:
            continue
        toks.append((surf, pos, lemma))
    return toks


def list_files(d):
    return sorted(p for p in Path(d).glob("*") if p.is_file())


def chunks(toks, k):
    return [toks[i:i + k] for i in range(0, len(toks), k) if len(toks[i:i + k]) == k]


def text_code(stem):
    m = re.match(r"[A-Za-z]*\d+", stem)
    return m.group(0) if m else stem


def parse_name(stem):
    if "__" in stem:
        a, t = stem.split("__", 1)
        return a.replace("_", " ").strip(), t.replace("_", " ").strip()
    return None, stem.replace("_", " ").strip()


def author_of(stem):
    a, t = parse_name(stem)
    return a if a else t


def text_label(stem):
    a, t = parse_name(stem)
    return f"{a} — {t}" if a else t


def main(mode, seed=SEED):
    assert mode in ("repro", "clean")
    assert mode == "clean" or seed == SEED
    from lambdag import LambdaG, LambdaGCalibrator, POSNoiseMasker, cllr_min, warmup_jit
    tag = mode if seed == SEED else f"{mode}_s{seed}"
    log = open(HERE / f"kch_{tag}.log", "w", encoding="utf-8")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    warmup_jit()
    random.seed(SEED)
    np.random.seed(SEED)
    masker = POSNoiseMasker.pretagged(LANG, segment="window", window=SNIPPET_WORDS,
                                      emit=EMIT, lowercase=LOWERCASE)
    say("mode", mode, "seed", seed, "| gmh list:", masker.pattern_list_path.name)

    # ---- inputs: (stem, path); repro reads the submitted file under Herbort's name ----------
    kch_files = list_files(KCH_DIR)
    kch_codes = {text_code(f.stem) for f in kch_files}
    test_files = [(f.stem, MHD_REF_DIR / SUBMITTED_SUBSTITUTE[f.stem]
                   if mode == "repro" and f.stem in SUBMITTED_SUBSTITUTE else f)
                  for f in list_files(MHD_TEST_DIR)]
    for s, p in test_files:
        if p.parent == MHD_REF_DIR:
            say(f"  submitted input: {s} <- {p.name}")
    test_stems = {s for s, _ in test_files}

    # ---- reference population -------------------------------------------------------------
    excl = set(kch_codes)
    if mode == "clean":
        excl |= set(COMPARISON_WORK_CODES) | set(SAME_AUTHOR_CODES)
    ref_files, dropped = [], []
    for f in list_files(MHD_REF_DIR):
        if text_code(f.stem) in excl or f.stem in test_stems:
            dropped.append(f.stem)
        else:
            ref_files.append(f)
    say(f"reference: {len(ref_files)} documents ({len(dropped)} excluded: {' '.join(dropped)})")
    assert len(ref_files) == EXPECTED_REFERENCE[mode], len(ref_files)

    S_ref, ref_groups = [], []
    for f in ref_files:
        for w in masker.mask_tagged([load_tagged(f)]):
            S_ref.append(w)
            ref_groups.append(f.stem)
    say(f"reference pool: {len(S_ref)} snippets from {len(set(ref_groups))} documents")
    lg = LambdaG(N=N, r=R, engine=ENGINE, random_state=seed)
    lg.set_reference(S_ref, groups=ref_groups)

    # ---- calibration: same / different author pairs of comparison fragments ---------------
    cal_toks = {}
    for s, p in test_files:
        cal_toks.setdefault(author_of(s), []).extend(load_tagged(p))
    cal_frags = {a: [masker.mask_tagged([c]) for c in chunks(toks, FRAG_WORDS)]
                 for a, toks in cal_toks.items()}
    nonempty = [a for a in cal_frags if len(cal_frags[a]) >= 1]
    elig = [a for a in cal_frags if len(cal_frags[a]) >= 2]
    rng = random.Random(SEED)                     # fixed: the same pairs for every seed
    half = N_CALIB_PAIRS // 2
    seen, pos, neg = set(), [], []
    t = 0
    while len(pos) < half and elig and t < half * 500:
        t += 1
        a = rng.choice(elig)
        i, j = sorted(rng.sample(range(len(cal_frags[a])), 2))
        if ("S", a, i, j) in seen:
            continue
        seen.add(("S", a, i, j))
        pos.append((cal_frags[a][i], cal_frags[a][j], 1))
    t = 0
    while len(neg) < half and len(nonempty) >= 2 and t < half * 500:
        t += 1
        a, b = rng.sample(nonempty, 2)
        i = rng.randrange(len(cal_frags[a]))
        j = rng.randrange(len(cal_frags[b]))
        if ("D", a, i, b, j) in seen:
            continue
        seen.add(("D", a, i, b, j))
        neg.append((cal_frags[a][i], cal_frags[b][j], 0))
    k = min(len(pos), len(neg))
    cal_pairs = pos[:k] + neg[:k]
    say(f"calibration: {len(cal_frags)} authors ({len(elig)} with >=2 frags), "
        f"{len(cal_pairs)} pairs ({k} same / {k} different) at {FRAG_WORDS}w")
    cal_lam = np.array([lg.score(u, a, with_details=False).lambda_G for (u, a, _) in cal_pairs])
    cal_y = np.array([lab for (_, _, lab) in cal_pairs])
    calibrator = LambdaGCalibrator(log_base=10).fit(cal_lam, cal_y)
    say(f"calibration Cllr_min: {cllr_min(cal_lam[cal_y == 1], cal_lam[cal_y == 0]):.3f}")

    # ---- Kaiserchronik fragments -----------------------------------------------------------
    kch_toks, boundary_tok = [], 0
    for i, f in enumerate(kch_files):
        t_ = load_tagged(f)
        kch_toks.extend(t_)
        if i == 0:
            boundary_tok = len(t_)
    kch_starts = list(range(0, max(1, len(kch_toks) - FRAG_WORDS + 1), FRAG_STEP))
    kch = [masker.mask_tagged([kch_toks[s:s + FRAG_WORDS]]) for s in kch_starts]
    kch_centers = np.array([s + FRAG_WORDS / 2 for s in kch_starts])
    n = len(kch)
    say(f"KCh: {len(kch_toks):,} tokens -> {n} fragments; file split at token {boundary_tok:,}")

    # ---- the chronicle against itself (seed 42 only, kept for the call order) --------------
    lam = np.full((n, n), np.nan)
    LamG = np.full((n, n), np.nan)
    Lsym = np.full((n, n), np.nan)
    if seed == SEED:
        for i in range(n):
            for j in range(n):
                if i != j:
                    lam[i, j] = lg.score(kch[i], kch[j], with_details=False).lambda_G
            say(f"  KCh row {i + 1}/{n}")
        Lsym = np.nanmean(np.stack([lam, lam.T]), axis=0)
        np.fill_diagonal(Lsym, np.nan)
        off = ~np.eye(n, dtype=bool)
        LamG[off] = calibrator.transform(Lsym[off])

    # ---- the chronicle against every comparison fragment -----------------------------------
    mhd_cols = []
    for s, p in sorted(test_files, key=lambda sp: text_label(sp[0])):
        frs = [masker.mask_tagged([c]) for c in chunks(load_tagged(p), FRAG_WORDS)]
        frs = frs[:MAX_MHD_FRAGS_PER_AUTHOR]
        lab = text_label(s)
        mhd_cols += [(lab, frag) for frag in frs]
    mhd_auth = [lab for lab, _ in mhd_cols]
    say(f"KCh vs comparison: {n} x {len(mhd_cols)} fragments ({len(set(mhd_auth))} texts)")
    M_km = np.zeros((n, len(mhd_cols)))
    for i in range(n):
        M_km[i] = [lg.score(kch[i], frag, with_details=False).lambda_G for (_, frag) in mhd_cols]
        say(f"  KCh-vs-comparison row {i + 1}/{n}")
    LamG_km = calibrator.transform(M_km.ravel()).reshape(M_km.shape)

    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"kch_vectors_{tag}.npz",
             LamG=LamG, LamG_km=LamG_km, M_km=M_km, Lsym=Lsym, kch_centers=kch_centers,
             boundary_tok=boundary_tok, mhd_auth=np.array(mhd_auth),
             frag_words=FRAG_WORDS, frag_step=FRAG_STEP, cal_lam=cal_lam, cal_y=cal_y,
             reference_documents=len(ref_files), excluded=np.array(dropped), seed=seed)
    say("saved", OUT / f"kch_vectors_{tag}.npz")

    if mode == "repro" and CACHED.exists():
        c = np.load(CACHED, allow_pickle=False)
        d_km = float(np.nanmax(np.abs(c["LamG_km"] - LamG_km)))
        d_kk = float(np.nanmax(np.abs(c["LamG"] - LamG)))
        same_cols = [str(x) for x in c["mhd_auth"]] == mhd_auth
        say(f"CONTROL vs cached vectors: max|dLamG_km| = {d_km:.3e}, max|dLamG| = {d_kk:.3e}, "
            f"column labels identical: {same_cols} -> "
            f"{'REPRODUCED' if max(d_km, d_kk) <= 1e-9 and same_cols else 'NOT REPRODUCED'}")
    log.close()


def per_text(path):
    """Mean calibrated Lambda_G per chronicle fragment and comparison text (as rendered)."""
    z = np.load(path, allow_pickle=False)
    M, labs = z["LamG_km"], [str(a) for a in z["mhd_auth"]]
    texts = list(dict.fromkeys(labs))
    T = np.column_stack([M[:, [i for i, a in enumerate(labs) if a == t]].mean(axis=1)
                         for t in texts])
    return T, texts


ROLAND = ("Pfaffe Konrad — Rolandslied A", "Pfaffe Konrad — Rolandslied P")
EXEMPT = ROLAND + ("Pfaffe Konrad — Rolandslied S", "Annolied",
                   "Pfaffe Lambrecht — Alexanderlied", "Straßburger — Alexanderlied")


def mark():
    """Evaluate the registered mark on every clean seed found in final/."""
    paths = [OUT / ("kch_vectors_clean.npz" if s == SEED else f"kch_vectors_clean_s{s}.npz")
             for s in CLEAN_SEEDS]
    missing = [p.name for p in paths if not p.exists()]
    assert not missing, f"the mark needs every seed {CLEAN_SEEDS}; missing {missing}"
    verdicts = []
    for p in paths:
        T, texts = per_text(p)
        n = T.shape[0]
        print(f"\n{p.name}: {n} fragments x {len(texts)} texts")
        for j in np.argsort(-T.mean(axis=0)):
            col = T[:, j]
            print(f"  {texts[j]:45} >0 in {int((col > 0).sum()):2}/{n}  mean {col.mean():+.2f}  "
                  f"max {col.max():+.2f}  at {int(col.argmax()) * 3}-{int(col.argmax()) * 3 + 3}k")
        a = all((T[:, texts.index(t)] > 0).sum() >= 24 and T[:, texts.index(t)].max() < 1.0
                for t in ROLAND)
        ann = T[:, texts.index("Annolied")]
        b = ann[0] > 1.0 and int(ann.argmax()) == 0
        c = all((T[:, j] > 0).sum() == 0 for j, t in enumerate(texts) if t not in EXEMPT)
        verdicts.append(a and b and c)
        print(f"  (a) Rolandslied A,P >=24/28 and max<1: {a}; (b) Annolied 0-3k >1 and max: {b}; "
              f"(c) all other texts never >0: {c}")
    print(f"\nMARK: {'PASS' if verdicts and all(verdicts) else 'FAIL'} "
          f"({sum(verdicts)}/{len(verdicts)} seeds)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "clean"
    if cmd == "mark":
        mark()
    else:
        main(cmd, int(sys.argv[2]) if len(sys.argv) > 2 else SEED)
