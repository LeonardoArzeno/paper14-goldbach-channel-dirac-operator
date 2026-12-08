#!/usr/bin/env python3
"""
canal_goldbach_pf.py — valor do modo de Perron-Frobenius no canal de Goldbach, com o autovetor exato.

Para N = X (X0 = 7, pesos 1) calcula, com psi o autovetor de PF de D_mult em {1..X}:
  cheio = E^2 <psi| R_N |psi>          = E^2 * soma_{n+m=N} psi(n) psi(m)
  diag  = E^2 <psi| R_N^diag |psi>     (so os pares com lambda(n) = lambda(m))
  PP, EE = as partes de cheio vindas dos pares de primos e dos pares de semiprimos
e compara com o numero de pares de Goldbach de N (nao ordenados, primos >= 7) e com a cota a^2 * r_ord(N).

Usa a classe Mundo de dirac_pf_grande.py (autovetor so nos 7-asperos).
"""
import json
import os
import sys
import time

import numpy as np

from dirac_pf_grande import Mundo

AQUI = os.path.dirname(os.path.abspath(__file__))
LISTA = [16000, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8]


def mede(X):
    t0 = time.time()
    W = Mundo(X)
    E, v = W.modo_pf()
    i, j, f = W.pares("goldbach", X)
    prod = v[i] * v[j]
    om_i, om_j = W.om[i].astype(int), W.om[j].astype(int)
    pp = (om_i == 1) & (om_j == 1)
    ee = (om_i == 2) & (om_j == 2)
    par = (om_i + om_j) % 2 == 0
    k = 2 * E * E * f                                   # f = 1/2: cada par aparece duas vezes
    pares = f * int(pp.sum())
    r = dict(N=X, E=E, a=float(v[0]), pares=float(pares), PP=k * float(prod[pp].sum()),
             EE=k * float(prod[ee].sum()), diag=k * float(prod[par].sum()), cheio=k * float(prod.sum()),
             cota=2 * float(v[0]) ** 2 * pares, segundos=time.time() - t0)
    r["excesso_diag"] = r["diag"] - pares
    return r


if __name__ == "__main__":
    xmax = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10 ** 8
    saida = []
    for X in [x for x in LISTA if x <= xmax]:
        r = mede(X)
        saida.append(r)
        print(f"N={r['N']:>10d} pares={r['pares']:>9.1f} PP={r['PP']:.4f} EE={r['EE']:.4f} diag={r['diag']:.4f} "
              f"cheio={r['cheio']:.4f} excesso(diag - pares)={r['excesso_diag']:.4f} cota a^2 r={r['cota']:.4f} "
              f"({r['segundos']:.0f} s)", flush=True)
        with open(os.path.join(AQUI, "canal_goldbach_pf.json"), "w", encoding="utf-8") as fo:
            json.dump(saida, fo, indent=1)
