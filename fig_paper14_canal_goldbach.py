#!/usr/bin/env python3
"""Figura do paper do canal de Goldbach (dois paineis) e linhas das tabelas em LaTeX.
Le: dirac_pf_tabela.json, dirac_pf_grande.json, dirac_pf_crivo_familiaB.csv, canal_goldbach_pf.json,
dirac_pf_goldbach.json.  Escreve: fig_paper14_canal_goldbach.png e paper14_tabelas.txt."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
AZUL, LARANJA = "#257de0", "#f47230"            # paleta validada (modo claro)
TINTA, TINTA2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
le = lambda nome: json.load(open(os.path.join(AQUI, nome), encoding="utf-8"))


def mil(x):
    return f"{int(round(x)):,}".replace(",", r"\,")


def pot(x):
    m, e = f"{x:.3e}".split("e")
    return rf"${m} \times 10^{{{int(e)}}}$"


tab = {(s["canal"], s["N"]): s for s in le("dirac_pf_tabela.json")}
exa = {(s["canal"], s["X"]): s for s in le("dirac_pf_grande.json")}
pf = le("canal_goldbach_pf.json")
peq = le("dirac_pf_goldbach.json")
famB = {}
for N, canal, E2, nPP, nEE, nPE, sPP, sEE, seg in csv.reader(open(os.path.join(AQUI, "dirac_pf_crivo_familiaB.csv"))):
    famB[(canal, int(N))] = dict(N=int(N), pi=float(E2), nPP=float(nPP), nEE=float(nEE),
                                 c=(float(sPP) / float(nPP)) / (float(sEE) / float(nEE)),
                                 mEE=float(sEE) / float(nEE))

Ns = sorted({N for (_, N) in tab})
linhas = ["% Tabela 1: N, pi*, #PP, #EE, c exato, c 1a ordem, c gemeos (exato ate 1e8, 1a ordem depois)"]
for N in Ns:
    g, t = tab[("goldbach", N)], tab[("gemeos", N)]
    eg, et = exa.get(("goldbach", N)), exa.get(("gemeos", N))
    nome = r"$16\,000$" if N == 16000 else rf"$10^{{{len(str(N)) - 1}}}$"
    cex = f"${eg['exata']['razao_pi']:.6f}$" if eg else "---"
    ctw = f"${et['exata']['razao_pi']:.6f}$" if et else f"${t['razao_pi']:.6f}$"
    linhas.append(f"{nome} & ${mil(g['pi'])}$ & ${mil(g['nPP'])}$ & ${mil(g['nEE'])}$ & ${g['mediaEE']:.4f}$ & {cex} & "
                  f"${g['razao_pi']:.6f}$ & {ctw} \\\\")
linhas.append("% Tabela 2 (grande): N, #PP, #EE, <UU>EE, c Goldbach, c gemeos no mesmo X")
for N in sorted({N for (_, N) in famB}):
    g, t = famB[("goldbach", N)], famB[("gemeos", N)]
    pp = f"{g['nPP']:,.1f}".replace(",", r"\,") if g["nPP"] % 1 else mil(g["nPP"])
    linhas.append(f"N={N} & ${pp}$ & ${mil(g['nEE'])}$ & ${g['mEE']:.4f}$ & ${g['c']:.6f}$ & ${t['c']:.6f}$ \\\\")
linhas.append("% Tabela 3a (balanco, N pequeno): N, total, Goldbach de N, de N/m, pq+1, diagonal, modo PF, resto")
for m in sorted(peq["modo_a_modo"], key=lambda r: r["N"]):
    p = m["partes_meio"]
    linhas.append(f"${mil(m['N'])}$ & ${m['soma']:.0f}$ & ${p['goldbach_N']:.0f}$ & ${p['goldbach_N_sobre_m']:.0f}$ & "
                  f"${p['pq_mais_1']:.0f}$ & ${p['diagonal']:.0f}$ & ${m['pf']:.3f}$ & ${m['resto']:.3f}$ \\\\")
linhas.append("% Tabela 3b (modo PF exato): N, pares, PP, EE, diag, excesso, cheio, 2a^2 pares")
for r in pf:
    nome = r"$16\,000$" if r["N"] == 16000 else rf"$10^{{{len(str(r['N'])) - 1}}}$"
    linhas.append(f"{nome} & ${mil(r['pares'])}$ & ${r['PP']:.3f}$ & ${r['EE']:.3f}$ & ${r['diag']:.3f}$ & "
                  f"${r['excesso_diag']:.3f}$ & ${r['cheio']:.2f}$ & ${r['cota']:.3f}$ \\\\")
open(os.path.join(AQUI, "paper14_tabelas.txt"), "w", encoding="utf-8").write("\n".join(linhas) + "\n")
print("\n".join(linhas))

# ---------------- figura ----------------
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": EIXO, "axes.labelcolor": TINTA2,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA, "axes.linewidth": 0.8})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.25), dpi=300)

ct = [exa[("gemeos", N)]["exata"]["razao_pi"] if ("gemeos", N) in exa else tab[("gemeos", N)]["razao_pi"] for N in Ns]
cg = [exa[("goldbach", N)]["exata"]["razao_pi"] if ("goldbach", N) in exa else tab[("goldbach", N)]["razao_pi"] for N in Ns]
a1.axhline(0.25, color=TINTA2, lw=0.9, ls=(0, (5, 3)))
a1.text(1.3e4, 0.2512, "star-graph limit 1/4", color=TINTA2, fontsize=8, va="bottom")
a1.axvspan(3e8, 3e12, color="#f4f4f4", lw=0)
a1.text(4.2e8, 0.2452, "first-order form", color=TINTA2, fontsize=7.5, va="bottom")
a1.text(2.2e8, 0.2452, "exact eigenvector", color=TINTA2, fontsize=7.5, va="bottom", ha="right")
a1.plot(Ns, ct, "-", color=AZUL, lw=2, marker="o", ms=7.5, mec="white", mew=1.4, label="twin channel $(n, n+2)$")
a1.plot(Ns, cg, "-", color=LARANJA, lw=2, marker="s", ms=4.6, mec="white", mew=0.9,
        label="Goldbach channel $(n, N-n)$, $N = 10^k$")
rot = {200560490130: (r"$N = 31\#$", (-9, 5), "right"), 200000000006: (r"$N = 2p$", (-9, 7), "right"),
       1099511627776: (r"$N = 2^{40}$", (-1, -15), "center")}
for (canal, N), r in famB.items():
    if canal == "goldbach":
        a1.plot([N], [r["c"]], marker="D", ms=6.5, mfc="white", mec=LARANJA, mew=1.8, ls="none",
                label="Goldbach channel, other $N$" if N == min(n for (c_, n) in famB if c_ == "goldbach") else None)
        t_, off, ha = rot.get(N, (str(N), (0, 8), "center"))
        a1.annotate(t_, (N, r["c"]), textcoords="offset points", xytext=off, ha=ha, fontsize=7.5, color=TINTA)
a1.set_xscale("log")
a1.set_xlim(8e3, 3e12)
a1.set_ylim(0.2, 0.256)
a1.set_xlabel("$X = N$")
a1.set_ylabel(r"normalized ratio $c = (PP/EE)\,/\,\pi^*$")
a1.set_title("(a) Perron–Frobenius amplification, both channels", fontsize=9, color=TINTA, loc="left")
a1.grid(True, color=GRADE, lw=0.6)
a1.set_axisbelow(True)
a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=7.5, labelcolor=TINTA2)

xs = [m["N"] for m in sorted(peq["modo_a_modo"], key=lambda r: r["N"])] + [r["N"] for r in pf]
ys = [m["pf"] - m["pares_goldbach_de_N"] for m in sorted(peq["modo_a_modo"], key=lambda r: r["N"])] + \
     [r["excesso_diag"] for r in pf]
a2.axhline(0, color=EIXO, lw=0.8)
a2.plot(xs, ys, "-", color=AZUL, lw=2, marker="o", ms=6.5, mec="white", mew=1.2)
for x, y in zip(xs, ys):
    if x in (600, 16000, 10 ** 8):
        a2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -13 if x == 16000 else 7),
                    ha="center", fontsize=7.5)
a2.set_xscale("log")
a2.set_xlim(3e2, 3e8)
a2.set_ylim(-0.2, 3.0)
a2.set_xlabel("$N$")
a2.set_ylabel(r"$E_{\max}^2\,\langle\psi, R_N^{\rm diag}\psi\rangle \;-\; \#\{$Goldbach pairs of $N\}$")
a2.set_title("(b) PF mode value minus the pair count", fontsize=9, color=TINTA, loc="left")
a2.grid(True, color=GRADE, lw=0.6)
a2.set_axisbelow(True)
for ax in (a1, a2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.8, w_pad=1.6)
out = os.path.join(AQUI, "fig_paper14_canal_goldbach.png")
plt.savefig(out, dpi=300)
print("figura:", out)
