#!/usr/bin/env python3
"""
canal_goldbach_teoremas.py — confere, em aritmetica inteira exata, os enunciados do paper do canal de Goldbach.

Operador estendido aos inteiros nao nulos |n| <= X:
  A  = D_mult  (arestas n <-> p n, p primo >= X0, peso w(p); preserva o sinal)
  T  = T_N     (arestas n <-> n + N)
  C  = conjugacao n -> -n
  G5 = diag(lambda(|n|))

T1  simetrias: C comuta com A, T e G5; G5 anticomuta com A
T2  setores: no setor par/impar de C o operador e' A+ + g (S_N +- R_N); espectro dobrado = uniao dos dois
T3  traco cubico torcido, polinomio inteiro em g:
        Tr(C (A + g T)^3) = 6 g G1 + 12 g^2 G2 + g^3 G3
T4  parte estrela: o coeficiente de g vira 6 * soma_{p+q=N} w(p) w(q)  (pares ordenados, p = q incluido)
T5  desdobramento do nivel de PF: E+'(0) - E-'(0) = 2 <psi|R_N|psi>, e psi(p) >= a/E
"""
import math
import random
import sys

import numpy as np


def primos_ate(n):
    c = bytearray([1]) * (n + 1)
    c[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if c[i]:
            c[i * i::i] = bytearray(len(c[i * i::i]))
    return [i for i in range(n + 1) if c[i]]


def liouville(n):
    n, s, d = abs(n), 0, 2
    while d * d <= n:
        while n % d == 0:
            n //= d
            s += 1
        d += 1
    return -1 if (s + (n > 1)) % 2 else 1


def monta(X, X0, N, w, estrela=False):
    I = list(range(-X, 0)) + list(range(1, X + 1))
    pos = {n: k for k, n in enumerate(I)}
    m = len(I)
    A = np.zeros((m, m), dtype=np.int64)
    T = np.zeros((m, m), dtype=np.int64)
    C = np.zeros((m, m), dtype=np.int64)
    G5 = np.zeros((m, m), dtype=np.int64)
    P = [p for p in primos_ate(X) if p >= X0]
    for n in I:
        G5[pos[n], pos[n]] = liouville(n)
        C[pos[n], pos[-n]] = 1
        if not estrela or abs(n) == 1:
            for p in P:
                if abs(p * n) > X:
                    break
                A[pos[n], pos[p * n]] = A[pos[p * n], pos[n]] = w[p]
        if n + N in pos:
            T[pos[n], pos[n + N]] = T[pos[n + N], pos[n]] = 1
    return I, pos, A, T, C, G5, P


def G1(X, X0, N, w, P):
    S, tot = set(P), 0
    for m in range(1, N + 1):
        if N % m == 0:
            for p in P:
                q = N // m - p
                if q in S and q != p and p * m <= X and q * m <= X:
                    tot += w[p] * w[q] * (1 + (p * q * m <= X))
    for i in range(1, N + 1):
        if N % i == 0:
            r = N // i - 1
            for p in P:
                if p * p > r:
                    break
                if r % p == 0 and (r // p) in S and i * r <= X:
                    q = r // p
                    tot += 2 * (2 * w[p] * w[q] if p != q else w[p] ** 2)
    if N % 2 == 0 and N // 2 <= X:
        u = N // 2
        tot += sum(w[p] ** 2 for p in P if p * u <= X) + sum(w[p] ** 2 for p in P if u % p == 0)
    return tot


def G2(X, X0, N, w, P):
    return sum(w[p] for p in P if (2 * N) % (p + 1) == 0 and p * (2 * N // (p + 1)) <= X)


def G3(X, N):
    return (2 + 6 * (3 * N <= 2 * X)) if (N % 2 == 0 and N <= 2 * X) else 0


def tr(M):
    return int(np.trace(M))


def caso(X, X0, N, semente):
    random.seed(semente)
    w = {p: random.randint(1, 9) for p in primos_ate(X)}
    I, pos, A, T, C, G5, P = monta(X, X0, N, w)
    # T1
    assert not np.any(C @ A - A @ C) and not np.any(C @ T - T @ C) and not np.any(C @ G5 - G5 @ C)
    assert not np.any(A @ G5 + G5 @ A)
    # T2
    ip = [pos[n] for n in range(1, X + 1)]
    im = [pos[-n] for n in range(1, X + 1)]
    Ap, S, R = A[np.ix_(ip, ip)], T[np.ix_(ip, ip)], T[np.ix_(ip, im)]
    assert not np.any(A[np.ix_(ip, im)]) and not np.any(Ap - A[np.ix_(im, im)])
    i_, j_ = np.indices(S.shape) + 1
    assert not np.any(S - (np.abs(i_ - j_) == N)) and not np.any(R - (i_ + j_ == N))
    g = 0.37
    todo = np.sort(np.linalg.eigvalsh(A + g * T))
    dois = np.sort(np.concatenate([np.linalg.eigvalsh(Ap + g * (S + R)), np.linalg.eigvalsh(Ap + g * (S - R))]))
    assert np.max(np.abs(todo - dois)) < 1e-9
    # T3: coeficientes do polinomio, por potencias exatas
    c0 = tr(C @ A @ A @ A)
    c1 = tr(C @ (A @ A @ T + A @ T @ A + T @ A @ A))
    c2 = tr(C @ (A @ T @ T + T @ A @ T + T @ T @ A))
    c3 = tr(C @ T @ T @ T)
    g1, g2, g3 = G1(X, X0, N, w, P), G2(X, X0, N, w, P), G3(X, N)
    assert (c0, c1, c2, c3) == (0, 6 * g1, 12 * g2, g3), ((c0, c1, c2, c3), (6 * g1, 12 * g2, g3))
    assert 2 * tr(Ap @ Ap @ R) == tr(C @ A @ A @ T)
    # T4: parte estrela
    _, _, A1, _, _, _, _ = monta(X, X0, N, w, estrela=True)
    Sp = set(P)
    conv = sum(w[p] * w[N - p] for p in P if (N - p) in Sp)
    assert tr(C @ (A1 @ A1 @ T + A1 @ T @ A1 + T @ A1 @ A1)) == 6 * conv, "estrela"
    # T5: desdobramento do nivel de PF
    ev, vec = np.linalg.eigh(Ap.astype(float))
    E, psi = ev[-1], np.abs(vec[:, -1])
    assert E - ev[-2] > 1e-6                                  # autovalor simples
    a = psi[0]
    assert all(psi[p - 1] >= a / E - 1e-12 for p in P)
    sR, sS = float(psi @ R @ psi), float(psi @ S @ psi)
    h = 1e-5
    Ep = lambda s_: np.linalg.eigvalsh(Ap + s_ * (S + R))[-1]
    Em = lambda s_: np.linalg.eigvalsh(Ap + s_ * (S - R))[-1]
    dEp, dEm = (Ep(h) - Ep(-h)) / (2 * h), (Em(h) - Em(-h)) / (2 * h)
    assert abs(dEp - (sS + sR)) < 1e-6 and abs(dEm - (sS - sR)) < 1e-6, (dEp, sS + sR, dEm, sS - sR)
    r_ord = sum(1 for p in P if (N - p) in Sp)
    assert sR >= (a / E) ** 2 * r_ord - 1e-12
    return dict(X=X, X0=X0, N=N, coef=(c1, c2, c3), G=(g1, g2, g3), goldbach_ordenado=r_ord,
                estrela=6 * conv, desdobramento=2 * sR, cota=2 * (a / E) ** 2 * r_ord)


if __name__ == "__main__":
    casos = [(120, 2, 60, 1), (120, 3, 60, 2), (200, 3, 98, 3), (150, 7, 150, 4), (90, 3, 61, 5),
             (300, 3, 128, 6), (60, 2, 96, 7), (250, 7, 210, 8), (180, 5, 74, 9), (400, 7, 256, 10),
             (64, 2, 100, 11), (330, 11, 220, 12)]
    for c in casos:
        r = caso(*c)
        print(f"X={r['X']:4d} X0={r['X0']:2d} N={r['N']:4d}  coef (g, g^2, g^3) = {r['coef']} = (6 G1, 12 G2, G3)"
              f"  Goldbach ord.={r['goldbach_ordenado']:3d}  desdobramento/g={r['desdobramento']:.5f} >= cota {r['cota']:.5f}")
    print(f"TODOS OS {len(casos)} CASOS CONFEREM (T1 a T5)")
