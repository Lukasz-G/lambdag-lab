"""Renderer for make_dhd_figures.py: German labels, 16 cm print width, no titles inside the
figures (the caption carries them). Reads final/scores_clean.json and
final/kch_vectors_clean.npz; writes PNG (300 dpi) and PDF into final/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
MED = HERE.parent
OUT = HERE / "final"
W_IN = 16 / 2.54                                  # 16 cm print width

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10,
                     "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 8.5, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": True})

CAT_DE = {"NOUN": "Subst.", "PROPN": "Name", "VERB": "Verb", "AUX": "Verb", "ADJ": "Adj.",
          "ADV": "Adv.", "NUM": "Zahl", "SYM": "Sym.", "X": "fremd"}

SHORT = {
    "Annolied": "Annolied",
    "Bruder Hermann — Das Leben der Gräfin Yolanda von Vianden": "Yolanda (Bruder Hermann)",
    "Gottfried von Straßburg — Tristan": "Tristan (Gottfried)",
    "Hartmann von Aue — Iwein": "Iwein (Hartmann)",
    "Heinrich Reinhart — Fuchs": "Reinhart Fuchs (Heinrich)",
    "Herbort von Fritzlar — Liet von Troye": "Liet von Troye (Herbort)",
    "Hugo von Langenstein — Martina": "Martina (Hugo v. Langenstein)",
    "Hugo von Trimberg — Renner": "Renner (Hugo v. Trimberg)",
    "Landgraf Ludwig Kreuzfahrt": "Kreuzfahrt Landgraf Ludwigs",
    "Maria Magdalena Verslegende": "Maria-Magdalena-Legende",
    "Pfaffe Konrad — Rolandslied A": "Rolandslied A (Konrad)",
    "Pfaffe Konrad — Rolandslied P": "Rolandslied P (Konrad)",
    "Pfaffe Konrad — Rolandslied S": "Rolandslied S (Konrad)",
    "Pfaffe Lambrecht — Alexanderlied": "Alexanderlied (Lambrecht)",
    "Rudolf von Ems — Weltchronik": "Weltchronik (Rudolf v. Ems)",
    "Rudolf von Ems — Wilhelm von Orlens": "Wilhelm v. Orlens (Rudolf v. Ems)",
    "Straßburger — Alexanderlied": "Straßburger Alexander",
    "Ulrich von Lichtenstein — Frauendienst": "Frauendienst (Ulrich v. Liechtenstein)",
    "Ulrich von Türheim — Rennewart": "Rennewart (Ulrich v. Türheim)",
    "Wolfram von Eschenbach — Parzival": "Parzival (Wolfram)",
}
WORK = {"Gottfried von Straßburg": "Tristan (Gottfried)", "Hartmann von Aue": "Iwein (Hartmann)",
        "Wolfram von Eschenbach": "Parzival (Wolfram)"}


def de(x, nd=1, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---- Abb. 1: architecture -----------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(W_IN, W_IN * 0.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef2f8", ec="#4a6fa5", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                linespacing=1.4)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.0, mutation_scale=10))

    cols = (1, 35, 69); cw = 30; mid = [x + cw / 2 for x in cols]
    for x, t in zip(cols, (r"$D_A$" + "\nbekannter Text", r"$D_U$" + "\nfraglicher Text",
                           r"$D_{\mathrm{ref}}$" + "\nReferenzkorpus")):
        box(x, 70, cw, 9, t)
    box(1, 57, 98, 8, "POSNoise-Maskierung: Inhaltswörter werden durch ihr Wortartsymbol ersetzt,\n"
        "Funktionswörter bleiben als Lemma stehen", fc="#f3f3ef", ec="#888")
    for m in mid:
        arrow(m, 70, m, 65.6)
    box(cols[0], 42, cw, 10, r"Grammatikmodell $G_A$" + "\n(n-Gramm, N = 10)",
        fc="#e8f2ea", ec="#4f8a5b")
    box(cols[1], 42, cw, 10, "Fenster zu je 30 Wörtern\naus " + r"$D_U$", fc="#f3f3ef", ec="#888")
    box(cols[2], 42, cw, 10, r"Referenzmodelle $G_1 \ldots G_r$" + "\n(Stichproben, r = 30)",
        fc="#f8efe2", ec="#c08a3e")
    for m in mid:
        arrow(m, 57, m, 52.6)
    box(6, 22, 88, 14, "", fc="white", ec="#333")
    ax.text(50, 30.5, r"$\lambda_G = \frac{1}{r}\;\Sigma_{j=1}^{r}\;"
            r"\log_{10}\frac{P(D_U\,|\,G_A)}{P(D_U\,|\,G_j)}$", ha="center", va="center",
            fontsize=13)
    ax.text(50, 24.4, "Zähler: Ähnlichkeit mit dem Kandidaten.  Nenner: Typikalität in der Population.",
            ha="center", va="center", fontsize=7.8, color="#555", style="italic")
    arrow(mid[0], 42, 26, 36.6); arrow(mid[1], 42, 50, 36.6); arrow(mid[2], 42, 74, 36.6)
    box(10, 10.5, 80, 6.5, "Kalibrierung an Fällen bekannter Zuordnung  →  " + r"$\Lambda_G$"
        + "  (log" + r"$_{10}$" + " LR)", fc="#efeaf5", ec="#7a5ea8")
    arrow(50, 22, 50, 17.6)
    box(1, 0.6, 47, 6, r"$\Lambda_G > 0$" + ": spricht für denselben Autor", fc="white", ec="#333",
        fs=8.2)
    box(52, 0.6, 47, 6, r"$\Lambda_G < 0$" + ": spricht für einen anderen Autor", fc="white", ec="#333",
        fs=8.2)
    arrow(38, 10.5, 28, 7.2); arrow(62, 10.5, 72, 7.2)
    save(fig, "abb1_architektur")


# ---- Abb. 2: author grid on the test half -------------------------------------------------
def fig_grid(S):
    g = S["grid"]
    M = np.array(g["calibrated"])
    rows = [WORK[a] for a in g["rows"]]; cols = [WORK[a] for a in g["authors"]]
    vmax = float(np.ceil(np.abs(M).max()))
    fig, ax = plt.subplots(figsize=(W_IN * 0.78, W_IN * 0.42))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, de(M[i, j], 1, sign=True), ha="center", va="center", fontsize=10.5,
                    color="white" if abs(M[i, j]) > 0.55 * vmax else "black")
            if g["rows"][i] == g["authors"][j]:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="black", lw=2))
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("bekannter Text (3000 Token)"); ax.set_ylabel("fraglicher Text\n(Testhälfte, 3000 Token)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(r"kalibriertes $\Lambda_G$ (log$_{10}$ LR)")
    save(fig, "abb2_testraster")


# ---- Abb. 3: token heat maps --------------------------------------------------------------
def plain_lemma(lem):
    """ReM lemma notation made readable for display only (the model reads the lemma as is):
    morpheme marks dropped, ë/è written e."""
    s = "".join(ch for ch in lem if ch not in "-+/()")
    return s.replace("ë", "e").replace("è", "e").replace("ò", "o")


def fig_tokens(S, n_show=30, per_row=10):
    hm = S["heatmap"]
    panels = [("same", f"a) bekannter Text: {WORK[hm['known_same']]}, derselbe Autor"),
              ("diff", f"b) bekannter Text: {WORK[hm['known_diff']]}, anderer Autor")]
    allv = np.array([t["lam"] for k, _ in panels for t in hm[k]["tokens"][:n_show]])
    scale = float(np.percentile(np.abs(allv), 98)) or 1.0
    nrows = int(np.ceil(n_show / per_row))
    fig, axes = plt.subplots(2, 1, figsize=(W_IN, 0.55 * nrows * 2 + 1.4))
    for ax, (key, head) in zip(axes, panels):
        toks = hm[key]["tokens"][:n_show]
        ax.set_xlim(0, per_row); ax.set_ylim(-nrows * 1.12, 0.6); ax.axis("off")
        ax.text(0.03, 0.3, head, fontsize=9.5, va="center")
        for i, t in enumerate(toks):
            r, c = divmod(i, per_row); y = -r * 1.12 - 1.0
            x = max(-1, min(1, t["lam"] / scale))
            fc = (0.84, 0.15, 0.16, 0.08 + 0.72 * x) if x >= 0 else (0.12, 0.47, 0.71, 0.08 - 0.72 * x)
            ax.add_patch(Rectangle((c + 0.03, y), 0.94, 0.95, fc=fc, ec="white", lw=0.5))
            ax.text(c + 0.5, y + 0.69, t["surface"], ha="center", va="center",
                    fontsize=8.5 if len(t["surface"]) <= 11 else 7.3, color="#555", family="Segoe UI")
            lab = CAT_DE.get(t["upos"], t["upos"]) if t["masked"] else plain_lemma(t["emitted"])
            ax.text(c + 0.5, y + 0.28, lab, ha="center", va="center",
                    fontsize=8.5 if len(lab) <= 9 else 7.3,
                    color="#222", family="Segoe UI", style="italic" if t["masked"] else "normal",
                    fontweight="normal" if t["masked"] else "bold")
    fig.text(0.0, 0.0, "Obere Zeile: Wortform der Handschrift. Untere Zeile: was LambdaG liest "
             "(Funktionswort als Lemma, sonst Wortart).\nRot: Token stützt den bekannten Autor. "
             "Blau: Token ist für die Referenzpopulation typisch.", fontsize=8.5, color="#444",
             va="bottom")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "abb2_token_heatmap")


# ---- Abb. 4 and 5: the Kaiserchronik ------------------------------------------------------
def kch():
    z = np.load(OUT / "kch_vectors_clean.npz", allow_pickle=False)
    M, labs = z["LamG_km"], [str(a) for a in z["mhd_auth"]]
    texts = list(dict.fromkeys(labs))
    T = np.column_stack([np.nanmean(M[:, [i for i, a in enumerate(labs) if a == t]], axis=1)
                         for t in texts])
    return T, texts, z["kch_centers"] / 1000, int(z["boundary_tok"]) / 1000, int(z["frag_words"])


HIGHLIGHT = [("Pfaffe Konrad — Rolandslied P", "#c0392b", "-"),
             ("Pfaffe Konrad — Rolandslied A", "#e67e22", "-"),
             ("Pfaffe Konrad — Rolandslied S", "#e67e22", ":"),
             ("Annolied", "#1f5fa8", "-"),
             ("Pfaffe Lambrecht — Alexanderlied", "#2e8b57", "-"),
             ("Straßburger — Alexanderlied", "#2e8b57", "--")]


def fig_kch_profile():
    T, texts, x, bnd, fw = kch()
    fig, ax = plt.subplots(figsize=(W_IN, W_IN * 0.48))
    hl = {t for t, _, _ in HIGHLIGHT}
    for j, t in enumerate(texts):
        if t not in hl:
            ax.plot(x, T[:, j], color="#b9b9b9", lw=0.8, zorder=1)
    ax.plot([], [], color="#b9b9b9", lw=0.8, label="14 übrige Vergleichstexte")
    for t, col, ls in HIGHLIGHT:
        ax.plot(x, T[:, texts.index(t)], color=col, ls=ls, lw=1.8, marker="o", ms=2.8,
                label=SHORT[t], zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(bnd, color="#777", lw=0.8, ls=":")
    ax.text(bnd + 0.6, ax.get_ylim()[0] + 0.15, "Grenze der ReM-Teildateien", fontsize=7.5, color="#666")
    ax.set_xlabel("Position in der Kaiserchronik (Tausend Token, Fragmente zu je 3000 Token)")
    ax.set_ylabel(r"kalibriertes $\Lambda_G$ (log$_{10}$ LR)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    save(fig, "abb3_kaiserchronik_verlauf")


def fig_kch_heatmap():
    T, texts, x, bnd, fw = kch()
    order = np.argsort(-np.nanmean(T, axis=0))
    T2 = T[:, order]; names = [SHORT[texts[i]] for i in order]
    vmax = float(np.ceil(np.nanmax(np.abs(T2))))
    fig, ax = plt.subplots(figsize=(W_IN, W_IN * 0.72))
    im = ax.imshow(T2, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(names)), names, rotation=50, ha="right", rotation_mode="anchor")
    ticks = list(range(0, len(x), 4))
    ax.set_yticks(ticks, [f"{int(x[i] - fw / 2000)}–{int(x[i] + fw / 2000)}" for i in ticks])
    ax.set_ylabel("Fragment der Kaiserchronik (Tausend Token)")
    brow = int(np.searchsorted(x - fw / 2000, bnd))
    ax.axhline(brow - 0.5, color="#555", lw=0.8, ls=":")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(r"kalibriertes $\Lambda_G$ (log$_{10}$ LR)")
    save(fig, "abb4_kaiserchronik_heatmap")


def kch_summary():
    """The figures' numbers that the text quotes, printed so the text can be checked."""
    T, texts, x, bnd, fw = kch()
    print(f"{len(x)} fragments of {fw} tokens; boundary at {bnd:.3f}k")
    for j in np.argsort(-np.nanmean(T, axis=0)):
        col = T[:, j]
        pos = [f"{int(x[i] - fw / 2000)}-{int(x[i] + fw / 2000)}" for i in np.where(col > 0)[0]]
        print(f"  {SHORT[texts[j]]:40} mean {np.nanmean(col):+.2f}  >0 in {int((col > 0).sum()):2}/"
              f"{len(col)}  max {np.nanmax(col):+.2f}  " + (" ".join(pos[:6]) if len(pos) <= 6 else ""))


def table_eval(S):
    """Tabelle 2 as Markdown, from the cached sweep; and the grid and heat-map facts the
    text quotes. (The author grid is not drawn: its calibrator rests on six training pairs,
    so its magnitudes are not reportable; the text quotes only the signs.)"""
    lines = ["| Token je Text | Testpaare (gleich/verschieden) | Accuracy | AUC | "
             "C~llr~ | C~llr~^min^ | C~llr~^cal^ |", "|---:|:---:|---:|---:|---:|---:|---:|"]
    for r in S["sweep"]:
        lines.append(f"| {r['tokens']} | {r['test_pairs']} ({r['test_same']}/{r['test_diff']}) | "
                     + " | ".join(de(r[k], 3) for k in ("accuracy", "AUC", "Cllr", "Cllr_min",
                                                         "Cllr_cal")) + " |")
    (OUT / "tabelle2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "tabelle2.md"); print("\n".join(lines))
    from scipy.stats import beta                    # exact (Clopper-Pearson) 95 % intervals
    for r in S["sweep"]:
        n = r["test_pairs"]; k = int(round(r["accuracy"] * n))
        lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
        hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
        print(f"accuracy {r['tokens']}: {k}/{n} correct, 95% CI {de(lo, 2)}–{de(hi, 2)}")
    g = S["grid"]; M = np.array(g["calibrated"])
    diag = [M[i, g["authors"].index(a)] for i, a in enumerate(g["rows"])]
    off = [(g["rows"][i], g["authors"][j], M[i, j]) for i in range(M.shape[0])
           for j in range(M.shape[1]) if g["rows"][i] != g["authors"][j]]
    print(f"grid: same-author > 0 in {sum(d > 0 for d in diag)}/{len(diag)}; different-author > 0 "
          f"in {sum(v > 0 for *_, v in off)}/{len(off)}: {[(a, b) for a, b, v in off if v > 0]}")
    for k in ("same", "diff"):
        h = S["heatmap"][k]
        print(f"heat map {k}: top kept {h['top_kept'][:8]}; bottom {h['bottom_kept'][-4:]}")


def render_all():
    S = json.loads((OUT / "scores_clean.json").read_text(encoding="utf-8"))
    fig_architecture(); fig_tokens(S); fig_kch_profile(); fig_kch_heatmap()
    table_eval(S); kch_summary()
