#!/usr/bin/env python3
"""
dirac_pf_grande.py — Perron-Frobenius do operador de Dirac do Paper 7 em escala grande,
nos canais de gemeos (n, n+2) e de Goldbach (n, N-n), com X = N, X0 = 7, pesos 1.

Duas contas, lado a lado:

  EXATA   : autovetor de PF de D_mult so nos numeros 7-asperos <= X (a componente do 1).
  FECHADA : formula de primeira ordem para psi, que nao guarda vetor nenhum.
            Com psi(n) = a * U(n) / E^Omega(n),  E^2 = pi*(X),  d(y) = pi*(y) = #primos em [7, y]:
              primo q        : U(q)   = (1 + d(X/q)/E^2) / (1 - (d(X/q) - [q^2 <= X])/E^2)
              e = q1 q2      : U(e)   = ((U(q1)+U(q2)) (1+r) + 2r) / (1 - r),   r = d(X/e)/E^2
              e = q^2        : U(q^2) = (U(q) (1+r) + r) / (1 - r)
            O que ela despreza: as somas de terceiro nivel e a correcao de E^2, ambas O(ln^2 X lnln X / X).

Medidas (as do Paper 7):  peso por par PP = 2 a^2 <U U>_PP,  peso por par EE = (2 a^2 / E^2) <U U>_EE,
  razao / pi* = (E^2/pi*) <U U>_PP / <U U>_EE.

Uso:  --testes | --piloto | --tudo [Xmax] | --um X
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = np.array([1, 7, 11, 13, 17, 19, 23, 29], dtype=np.int64)
POS = -np.ones(30, dtype=np.int64)
POS[RES] = np.arange(8)

LISTA_X = [16000, 10 ** 5, 10 ** 6, 10 ** 7]           # fixada antes dos resultados


def primos_ate(n):
    c = np.ones(n + 1, dtype=bool)
    c[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if c[i]:
            c[i * i::i] = False
    return np.flatnonzero(c).astype(np.int64)


def asperos_ate(X):
    k = np.arange(0, X // 30 + 1, dtype=np.int64)[:, None] * 30 + RES[None, :]
    r = k.ravel()
    return r[r <= X]


def idx(n):
    return 8 * (n // 30) + POS[n % 30]


class Mundo:
    """Numeros 7-asperos ate X, com Omega e menor fator primo."""

    def __init__(self, X):
        self.X = X
        self.r = asperos_ate(X)                       # r[i] e o i-esimo aspero; idx(r[i]) = i
        self.M = len(self.r)
        P = primos_ate(X)
        self.P = P[P >= 7]
        self.piX = len(self.P)
        sq = math.isqrt(X)
        cnt = np.zeros(self.M, dtype=np.int8)
        rem = self.r.copy()
        spf = np.zeros(self.M, dtype=np.int64)
        for p in self.P[self.P <= sq][::-1]:          # decrescente: o ultimo que escreve e o menor
            q = int(p)
            while q <= X:
                a = self.r[:np.searchsorted(self.r, X // q, side="right")]
                pos = idx(a * q)
                cnt[pos] += 1
                rem[pos] //= p
                if q == p:
                    spf[pos] = p
                q *= int(p)
        self.om = cnt + (rem > 1).astype(np.int8)
        primo_grande = (cnt == 0) & (rem > 1)
        spf[primo_grande] = self.r[primo_grande]
        self.spf = spf

    def d(self, y):
        return np.searchsorted(self.P, y, side="right")

    # ---------- conta exata ----------
    def modo_pf(self):
        X, r, P = self.X, self.r, self.P
        sq = math.isqrt(X)
        rows, cols = [], []
        for p in P[P <= sq]:
            na = int(np.searchsorted(r, X // p, side="right"))
            rows.append(np.arange(na, dtype=np.int64))
            cols.append(idx(r[:na] * p))
        i0 = int(np.searchsorted(P, sq, side="right"))
        for ia, a in enumerate(r[r <= sq]):
            i1 = int(np.searchsorted(P, X // a, side="right"))
            if i1 > i0:
                rows.append(np.full(i1 - i0, ia, dtype=np.int64))
                cols.append(idx(a * P[i0:i1]))
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        self.arestas = len(rows)
        D = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.M, self.M)).tocsr()
        D = D + D.T
        vals, vecs = eigsh(D, k=1, which="LA", tol=1e-13)
        E = float(vals[0])
        v = np.abs(vecs[:, 0])
        res = float(np.max(np.abs(D @ v - E * v)))
        assert res / E < 1e-9, (res, E)               # residuo relativo ao autovalor
        return E, v

    # ---------- formula fechada ----------
    def U_fechado(self):
        X, r, E2 = self.X, self.r, float(self.piX)
        U = np.zeros(self.M)
        pr = self.om == 1
        q = r[pr]
        dq = self.d(X // q).astype(float)
        U[pr] = (1 + dq / E2) / (1 - (dq - (q * q <= X)) / E2)
        se = self.om == 2
        e = r[se]
        q1 = self.spf[se]
        q2 = e // q1
        rho = self.d(X // e) / E2
        u1, u2 = U[idx(q1)], U[idx(q2)]
        dif = q1 != q2
        U[se] = np.where(dif, ((u1 + u2) * (1 + rho) + 2 * rho) / (1 - rho),
                         (u1 * (1 + rho) + rho) / (1 - rho))
        return U, E2

    # ---------- pares de um canal ----------
    def pares(self, canal, N=None):
        r, X = self.r, self.X
        if canal == "gemeos":
            n = r[r + 2 <= X]
            m = n + 2
        else:
            n = r[r < N]
            m = N - n
            ok0 = m <= X
            n, m = n[ok0], m[ok0]
        ok = POS[m % 30] >= 0
        i, j = idx(n[ok]), idx(m[ok])
        fator = 1.0 if canal == "gemeos" else 0.5      # Goldbach: cada par aparece duas vezes
        return i, j, fator

    def mede(self, canal, N=None, exato=None):
        i, j, f = self.pares(canal, N)
        pp = (self.om[i] == 1) & (self.om[j] == 1)
        ee = (self.om[i] == 2) & (self.om[j] == 2)
        nPP, nEE = f * pp.sum(), f * ee.sum()
        U, E2 = self.U_fechado()
        s = dict(canal=canal, X=self.X, N=N if N else self.X, pi=self.piX, nPP=float(nPP), nEE=float(nEE))
        uuPP = f * float((U[i[pp]] * U[j[pp]]).sum())
        uuEE = f * float((U[i[ee]] * U[j[ee]]).sum())
        s["fechada"] = dict(somaUU_PP=uuPP, somaUU_EE=uuEE, mediaUU_PP=uuPP / nPP, mediaUU_EE=uuEE / nEE,
                            razao_pi=(uuPP / nPP) / (uuEE / nEE))
        if exato is not None:
            E, v = exato
            sigPP = 2 * E * E * f * float((v[i[pp]] * v[j[pp]]).sum())
            sigEE = 2 * E * E * f * float((v[i[ee]] * v[j[ee]]).sum())
            s["exata"] = dict(E=E, porPP=sigPP / nPP, porEE=sigEE / nEE, sigPP=sigPP, sigEE=sigEE,
                              razao=(sigPP / nPP) / (sigEE / nEE),
                              razao_pi=(sigPP / nPP) / (sigEE / nEE) / self.piX,
                              dois_a2=2 * float(v[0] ** 2), E2_sobre_pi=E * E / self.piX)
            s["dif_razao_pi"] = s["fechada"]["razao_pi"] / s["exata"]["razao_pi"] - 1
        return s


def linha(s):
    t = (f"  {s['canal']:8s} N={s['N']:>9d} pi*={s['pi']:>8d} #PP={s['nPP']:>10.1f} #EE={s['nEE']:>11.1f}"
         f" | fechada razao/pi*={s['fechada']['razao_pi']:.5f}")
    if "exata" in s:
        e = s["exata"]
        t += (f" | exata razao/pi*={e['razao_pi']:.5f} por PP={e['porPP']:.5f} por EE={e['porEE']:.3e}"
              f" | fechada/exata-1={s['dif_razao_pi']:+.2e}")
    return t


def testes():
    ok = True
    print("T1  o autovetor so nos asperos reproduz a rodada anterior (N = 16000)")
    W = Mundo(16000)
    ex = W.modo_pf()
    g, t = W.mede("goldbach", 16000, ex), W.mede("gemeos", None, ex)
    b = (abs(ex[0] - 43.169) < 6e-4 and abs(t["exata"]["razao_pi"] - 0.2089) < 6e-5
         and abs(g["exata"]["razao_pi"] - 0.2038) < 6e-5 and g["nPP"] == 191 and g["nEE"] == 211
         and t["nPP"] == 282 and t["nEE"] == 326)
    ok &= b
    print(f"    E={ex[0]:.3f} gemeos {t['exata']['razao_pi']:.4f} goldbach {g['exata']['razao_pi']:.4f}"
          f"  {'PASSA' if b else 'FALHA'}")
    print("T2  Omega e menor fator primo contra fatoracao direta (X = 5000)")
    W = Mundo(5000)
    b = True
    for n_, om_, sp_ in zip(W.r.tolist(), W.om.tolist(), W.spf.tolist()):
        m, c, d, s0 = n_, 0, 2, 0
        while d * d <= m:
            while m % d == 0:
                m //= d
                c += 1
                s0 = s0 or d
            d += 1
        if m > 1:
            c += 1
            s0 = s0 or m
        b &= (c == om_) and (n_ == 1 or s0 == sp_)
    ok &= b
    print(f"    {'PASSA' if b else 'FALHA'}")
    print("T3  pares de Goldbach de 10^3..10^6 contra a OEIS A065577 (28, 127, 810, 5402), menos o par com 3")
    for N, oeis in ((1000, 28), (10 ** 4, 127), (10 ** 5, 810), (10 ** 6, 5402)):
        W = Mundo(N)
        i, j, f = W.pares("goldbach", N)
        n3 = 1 if all((N - 3) % d for d in range(2, math.isqrt(N - 3) + 1)) else 0
        npp = f * ((W.om[i] == 1) & (W.om[j] == 1)).sum()
        b = npp == oeis - n3
        ok &= b
        print(f"    N={N}: {npp:.0f} = {oeis} - {n3}  {'PASSA' if b else 'FALHA'}")
    print("TESTES:", "TODOS PASSAM" if ok else "HA FALHA")
    return ok


def roda(X, com_exata=True):
    t0 = time.time()
    W = Mundo(X)
    ex = W.modo_pf() if com_exata else None
    out = [W.mede("gemeos", None, ex), W.mede("goldbach", X, ex)]
    for s in out:
        s["segundos"] = time.time() - t0
        print(linha(s), flush=True)
    return out


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "--testes"
    if modo == "--testes":
        sys.exit(0 if testes() else 1)
    if modo == "--piloto":
        roda(16000)
        roda(10 ** 5)
        sys.exit(0)
    if modo == "--um":                                  # um so X, acrescentado ao json
        X = int(float(sys.argv[2]))
        arq = os.path.join(AQUI, "dirac_pf_grande.json")
        saida = json.load(open(arq, encoding="utf-8")) if os.path.exists(arq) else []
        saida = [s for s in saida if s["X"] != X] + roda(X)
        with open(arq, "w", encoding="utf-8") as f:
            json.dump(saida, f, indent=1)
        sys.exit(0)
    if modo == "--tudo":
        xmax = int(float(sys.argv[2])) if len(sys.argv) > 2 else 10 ** 7
        saida = []
        for X in [x for x in LISTA_X + [10 ** 8] if x <= xmax]:
            saida += roda(X)
            with open(os.path.join(AQUI, "dirac_pf_grande.json"), "w", encoding="utf-8") as f:
                json.dump(saida, f, indent=1)
        print("gravado: dirac_pf_grande.json")
