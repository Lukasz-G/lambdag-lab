"""Figures and the evaluation table of the DHd 2027 abstract
"Stilometrie mit LambdaG für die mittelhochdeutsche Literatur" (final version, 2026-12-04).

    python make_dhd_figures.py score repro   # the submitted run, reproduced
    python make_dhd_figures.py score clean   # test authors out of the reference
    python make_dhd_figures.py render        # all figures, German labels

Inputs: data/ (written by setup_data.py) and the 398 ReM 1.0 files in REM_DIR.

`score` repeats the submitted run with its parameters and in its call order
(one random generator serves every score, so the order fixes the numbers): train and test
pairs at 3,000 tokens, the train and test author grids, the two token heat maps, then the
length sweep 1,000 / 2,000 / 3,000. Mode `repro` uses the submitted run's reference population
(all 398 ReM 1.0 files, the three test files M342-G1, M312-G1, M325-G1 among them);
mode `clean` removes every ReM file of the three test authors: those three and M341-G1, a
second Tristan witness (394 documents left). Results go to final/scores_<mode>.json.

`render` draws the figures from scores_clean.json and from final/kch_vectors_clean.npz (the
output of kch_clean_rerun.py: 28 chronicle fragments x 79 comparison fragments,
calibrated Lambda_G). Nothing in a figure is typed in by hand.
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "lambdag.py").exists())   # holds lambdag.py
DATA = HERE / "data" if (HERE / "data").is_dir() else HERE.parent      # see setup_data.py
OUT = HERE / "final"
sys.path.insert(0, str(ROOT))

# ---- parameters of the submitted run -----------------------------------------------------
MHD_TEST_DIR = DATA / "mhd_test_2"
MHD_REF_DIR = Path(os.environ.get("REM_DIR", r"D:\Corpora\MHD"))   # the 398 ReM files
TEST_WORK_CODES = ("M342", "M312", "M325")       # the three test files: Tristan, Iwein B, Parzival D
# clean mode removes every ReM 1.0 file of the three test authors: the test files and M341-G1,
# a second Tristan witness (fragments f1/f + m); ReM 1.0 holds no other work by the three.
TEST_AUTHOR_CODES = TEST_WORK_CODES + ("M341",)
LANG, SNIPPET_WORDS, EMIT, LOWERCASE = "gmh", 30, "lemma", True
DROP_POS, DROP_LEMMA = {"FM"}, {"[!]"}
TRAIN_FRAC, KNOWN_WORDS, QUERY_WORDS, N_PAIRS = 0.5, 3000, 3000, 400
N, R, ENGINE, DIRECTION, SEED = 10, 30, "kn", "both", 42
GRANULARITIES = [1000, 2000, 3000]
HEATMAP_TOKENS = 200
SHOW_TOKENS = 60                                 # tokens drawn per heat-map panel


# ---- loading and pairing, verbatim from the submitted run ------------------------------------
def load_tagged(path):
    toks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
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


def parse_name(stem):
    if "__" in stem:
        a, t = stem.split("__", 1)
        return a.replace("_", " ").strip(), t.replace("_", " ").strip()
    return None, stem.replace("_", " ").strip()


def author_of(stem):
    a, t = parse_name(stem)
    return a if a else t


def mask_verbose(m, sent):
    """Per token (surface, emitted, ud_pos, is_masked), with the masker's own decisions."""
    raw = [t[0] for t in sent]
    lem = [t[2] if len(t) > 2 else "" for t in sent]
    pos = [m._resolve_pos(t[1]) for t in sent]
    keys = [m._keys_from(raw[i], lem[i]) for i in range(len(sent))]
    keep = np.ones(len(sent), bool) if m.mode == "none" else m._safe_mask(keys, pos, raw)
    rows = []
    for i in range(len(sent)):
        emitted = m._emit_surface(raw[i], pos[i], bool(keep[i]), lem[i])
        rows.append((raw[i], emitted, pos[i], bool((not keep[i]) and pos[i] in m.abbrev_pos_tags)))
    return rows


def score(mode):
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
    from lambdag import POSNoiseMasker, LambdaG, LambdaGCalibrator, cllr_decomposition, warmup_jit
    warmup_jit()
    random.seed(SEED)
    np.random.seed(SEED)
    masker = POSNoiseMasker.pretagged(LANG, segment="window", window=SNIPPET_WORDS,
                                      emit=EMIT, lowercase=LOWERCASE)
    test_files = list_files(MHD_TEST_DIR)
    files_by_author = {}
    for f in test_files:
        files_by_author.setdefault(author_of(f.stem), []).append(f)
    test_authors = sorted(files_by_author)
    ref_files = [f for f in list_files(MHD_REF_DIR)
                 if not (mode == "clean" and f.stem.startswith(TEST_AUTHOR_CODES))]
    print(f"[{mode}] list {masker.pattern_list_path.name}; {len(ref_files)} reference documents")
    assert len(ref_files) == {"repro": 398, "clean": 394}[mode], len(ref_files)
    S_ref, groups = [], []
    for f in ref_files:
        for w in masker.mask_tagged([load_tagged(f)]):
            S_ref.append(w); groups.append(f.stem)
    lg = LambdaG(N=N, r=R, engine=ENGINE, random_state=SEED, direction=DIRECTION)
    lg.set_reference(S_ref, groups=groups)

    toks_by_author = {a: [t for f in fs for t in load_tagged(f)] for a, fs in files_by_author.items()}
    train_part = {a: t[:int(len(t) * TRAIN_FRAC)] for a, t in toks_by_author.items()}
    test_part = {a: t[int(len(t) * TRAIN_FRAC):] for a, t in toks_by_author.items()}

    def make_pairs(part, query_w, known_w, n_pairs, rng):
        known, query = {}, {}
        for a, toks in part.items():
            known[a] = masker.mask_tagged([toks[:known_w]]) if len(toks) > known_w else []
            query[a] = [masker.mask_tagged([q]) for q in chunks(toks[known_w:], query_w)]
        elig = [a for a in part if known[a] and query[a]]
        half = n_pairs // 2
        seen, pos, neg = set(), [], []
        t = 0
        while len(pos) < half and elig and t < half * 500:
            t += 1; a = rng.choice(elig); qi = rng.randrange(len(query[a]))
            if ("S", a, qi) in seen: continue
            seen.add(("S", a, qi)); pos.append((query[a][qi], known[a], 1))
        t = 0
        while len(neg) < half and len(elig) >= 2 and t < half * 500:
            t += 1; a, b = rng.sample(elig, 2); qi = rng.randrange(len(query[a]))
            if ("D", a, qi, b) in seen: continue
            seen.add(("D", a, qi, b)); neg.append((query[a][qi], known[b], 0))
        k = min(len(pos), len(neg)); prs = pos[:k] + neg[:k]; rng.shuffle(prs)
        return prs

    def score_pairs(pairs):
        lam = np.array([lg.score(u, a, with_details=False).lambda_G for (u, a, _) in pairs])
        return lam, np.array([lab for (_, _, lab) in pairs])

    # 1. pairs at 3,000 tokens, calibrator on train
    tr = make_pairs(train_part, QUERY_WORDS, KNOWN_WORDS, N_PAIRS, random.Random(SEED))
    te = make_pairs(test_part, QUERY_WORDS, KNOWN_WORDS, N_PAIRS, random.Random(SEED + 1))
    tr_lam, tr_y = score_pairs(tr)
    te_lam, te_y = score_pairs(te)
    cal = LambdaGCalibrator(log_base=10).fit(tr_lam, tr_y)

    # 2. author grids (train, then test): one questioned fragment per author x every profile
    def grid(part):
        auth = [a for a in test_authors if len(part[a]) > KNOWN_WORDS + QUERY_WORDS]
        prof = {a: masker.mask_tagged([part[a][:KNOWN_WORDS]]) for a in auth}
        rows = []
        for a in auth:
            for q in chunks(part[a][KNOWN_WORDS:], QUERY_WORDS)[:10]:
                rows.append((a, masker.mask_tagged([q])))
        raw = np.array([[lg.score(u, prof[a], with_details=False).lambda_G for a in auth]
                        for (_, u) in rows])
        return auth, [a for a, _ in rows], raw
    grid(train_part)
    g_auth, g_rows, g_raw = grid(test_part)
    g_cal = cal.transform(g_raw.ravel()).reshape(g_raw.shape)

    # 3. the two heat-map cases of the submitted run (first 200 tokens), kept for the call order
    def known_query(author, q_index=0):
        toks = toks_by_author[author]
        rest = [toks[KNOWN_WORDS + i:KNOWN_WORDS + i + QUERY_WORDS]
                for i in range(0, len(toks) - KNOWN_WORDS, QUERY_WORDS)]
        rest = [q for q in rest if len(q) == QUERY_WORDS]
        return toks[:KNOWN_WORDS], rest[q_index]
    GOT, HAR = test_authors[0], test_authors[1]
    a_raw, u_raw = known_query(GOT)
    a2_raw, _ = known_query(HAR)
    slice_same = lg.score(masker.mask_tagged([u_raw[:HEATMAP_TOKENS]]),
                          masker.mask_tagged([a_raw]), with_details=True).lambda_G
    slice_diff = lg.score(masker.mask_tagged([u_raw[:HEATMAP_TOKENS]]),
                          masker.mask_tagged([a2_raw]), with_details=True).lambda_G

    # 4. the length sweep (test metrics), calibrator per length on that length's train pairs
    sweep = []
    for g in GRANULARITIES:
        trg = make_pairs(train_part, g, g, N_PAIRS, random.Random(SEED))
        teg = make_pairs(test_part, g, g, N_PAIRS, random.Random(SEED + 1))
        l1, y1 = score_pairs(trg)
        cg = LambdaGCalibrator(log_base=10).fit(l1, y1)
        l2, y2 = score_pairs(teg)
        llr = cg.transform(l2)
        pred = (llr > 0).astype(int)
        dec = cllr_decomposition(llr[y2 == 1], llr[y2 == 0])
        sweep.append({"tokens": g, "train_pairs": len(trg), "test_pairs": len(teg),
                      "test_same": int(y2.sum()), "test_diff": int((1 - y2).sum()),
                      "accuracy": accuracy_score(y2, pred), "AUC": roc_auc_score(y2, llr),
                      "F1": f1_score(y2, pred, average="macro"), "Cllr": dec["cllr"],
                      "Cllr_min": dec["cllr_min"], "Cllr_cal": dec["cllr_cal"]})
        print(f"[{mode}] {g:>5}  pairs {len(teg):>2}  acc {sweep[-1]['accuracy']:.3f}  "
              f"AUC {sweep[-1]['AUC']:.3f}  Cllr {dec['cllr']:.3f} (min {dec['cllr_min']:.3f}, "
              f"cal {dec['cllr_cal']:.3f})")

    # 5. heat maps: the WHOLE 3,000-token questioned fragment, so the calibrated value is for
    #    a pair of the length the calibrator was fitted on; the figure shows its first tokens.
    def detail(u, a):
        res = lg.score(masker.mask_tagged([u]), masker.mask_tagged([a]), with_details=True)
        verbose = mask_verbose(masker, u)
        w = masker.window
        vwin = [verbose[i:i + w] for i in range(0, len(verbose), w)]
        assert len(vwin) == len(res.token_lambda), "window alignment mismatch"
        # each window's scores end with its end-of-window token, which has no word behind it
        lam = np.concatenate([np.asarray(tl)[:len(vw)] for vw, tl in zip(vwin, res.token_lambda)])
        assert len(lam) == len(verbose), "token alignment mismatch"
        toks = [{"surface": s, "emitted": e, "upos": p, "masked": m, "lam": float(v)}
                for (s, e, p, m), v in zip(verbose, lam)]
        agg = {}
        for t in toks:
            if not t["masked"]:
                k = t["emitted"]; c, s = agg.get(k, (0, 0.0)); agg[k] = (c + 1, s + t["lam"])
        top = sorted(agg.items(), key=lambda kv: -kv[1][1])
        return {"lambda_G": float(res.lambda_G),
                "Lambda_G": float(cal.transform([res.lambda_G])[0]),
                "tokens": toks[:SHOW_TOKENS],
                "top_kept": [(k, c, round(s, 2)) for k, (c, s) in top[:12]],
                "bottom_kept": [(k, c, round(s, 2)) for k, (c, s) in top[-8:]]}
    hm_same = detail(u_raw, a_raw)
    hm_diff = detail(u_raw, a2_raw)

    out = {"mode": mode, "reference_documents": len(ref_files),
           "list": masker.pattern_list_path.name,
           "tokens_per_text": {a: len(t) for a, t in toks_by_author.items()},
           "test_3000": {"lambda_same_mean": float(te_lam[te_y == 1].mean()),
                         "lambda_diff_mean": float(te_lam[te_y == 0].mean())},
           "slice200_lambda": {"same": float(slice_same), "diff": float(slice_diff)},
           "sweep": sweep,
           "grid": {"authors": g_auth, "rows": g_rows, "raw": g_raw.tolist(),
                    "calibrated": g_cal.tolist()},
           "heatmap": {"same": hm_same, "diff": hm_diff, "questioned": GOT,
                       "known_same": GOT, "known_diff": HAR}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scores_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    print(f"[{mode}] wrote {OUT / f'scores_{mode}.json'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "render"
    if cmd == "score":
        score(sys.argv[2] if len(sys.argv) > 2 else "clean")
    elif cmd == "render":
        from render_dhd import render_all
        render_all()
