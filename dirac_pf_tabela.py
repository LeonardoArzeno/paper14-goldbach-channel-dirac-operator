#!/usr/bin/env python3
"""Junta dirac_pf_grande.json (autovetor exato, ate 1e8) e dirac_pf_crivo.csv (formula fechada, ate 1e12)
numa tabela so, e confere as contagens de pares contra fontes de fora."""
import csv
import json
import math
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
# gemeos: figuras_1e12/classes_gemeos.csv (linhas G), que conta (5,7); aqui X0 = 7 tira esse par
GEMEOS_SALVO = {10 ** 6: 8168, 10 ** 7: 58979, 10 ** 8: 440311, 10 ** 9: 3424505, 10 ** 10: 27412678,
                10 ** 11: 224376047, 10 ** 12: 1870585219}
# Goldbach: OEIS A065577 (particoes de 10^n em dois primos impares); 10^n - 3 so e primo para n = 3
OEIS = {10 ** 4: 127, 10 ** 5: 810, 10 ** 6: 5402, 10 ** 7: 38807, 10 ** 8: 291400, 10 ** 9: 2274205,
        10 ** 10: 18200488, 10 ** 11: 149091160, 10 ** 12: 1243722370}

exata = {(s["canal"], s["X"]): s for s in json.load(open(os.path.join(AQUI, "dirac_pf_grande.json")))}
linhas = {}
for N, canal, E2, nPP, nEE, nPE, sPP, sEE, seg in csv.reader(open(os.path.join(AQUI, "dirac_pf_crivo.csv"))):
    N, E2, nPP, nEE, sPP, sEE = int(N), float(E2), float(nPP), float(nEE), float(sPP), float(sEE)
    linhas[(canal, N)] = dict(N=N, canal=canal, pi=E2, nPP=nPP, nEE=nEE, nPE=int(nPE), mediaPP=sPP / nPP,
                              mediaEE=sEE / nEE, razao_pi=(sPP / nPP) / (sEE / nEE), segundos=float(seg))

ok = True
saida = []
print(f"{'N':>14s} {'canal':8s} {'#PP':>13s} {'#EE':>13s} {'<UU>EE':>9s} {'razao/pi* fechada':>18s} "
      f"{'razao/pi* exata':>16s} {'fechada/exata-1':>16s} {'razao PP/EE':>12s} {'1/4 - razao/pi*':>16s}")
for (canal, N), r in sorted(linhas.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    e = exata.get((canal, N))
    ex = f"{e['exata']['razao_pi']:.6f}" if e else "-"
    dif = f"{e['dif_razao_pi']:+.2e}" if e else "-"
    if canal == "gemeos" and N in GEMEOS_SALVO:
        ok &= r["nPP"] == GEMEOS_SALVO[N] - 1
    if canal == "goldbach" and N in OEIS:
        ok &= r["nPP"] == OEIS[N]
    r["razao"] = r["razao_pi"] * r["pi"]
    r["exata_razao_pi"] = e["exata"]["razao_pi"] if e else None
    saida.append(r)
    print(f"{N:>14d} {canal:8s} {r['nPP']:>13.0f} {r['nEE']:>13.0f} {r['mediaEE']:>9.5f} {r['razao_pi']:>18.6f} "
          f"{ex:>16s} {dif:>16s} {r['razao']:>12.4g} {0.25 - r['razao_pi']:>16.5f}")
print("\ncontagens de pares PP contra o arquivo salvo de gemeos e a OEIS A065577:", "TODAS BATEM" if ok else "HA DIFERENCA")
json.dump(saida, open(os.path.join(AQUI, "dirac_pf_tabela.json"), "w", encoding="utf-8"), indent=1)
