#!/usr/bin/env python3
"""
dirac_pf_goldbach.py — Perron-Frobenius no canal de Goldbach do operador de Dirac do Paper 7.

Operador: D_mult sobre {1..X} (arestas n <-> p n, p primo >= X0, pesos 1), igual ao Paper 7.
Canal de gemeos:   T_2  (n <-> n + 2).
Canal de Goldbach: R_N  (n <-> N - n). E a parte de T_N que cruza o sinal quando o operador
                   e estendido aos inteiros negativos (dirac_conjugacao_goldbach.py).

Medida (a mesma do Paper 7, secao 4.1): no modo de Perron-Frobenius psi (autovalor E),
    peso por par = 2 E^2 psi(a) psi(b),
para os pares PP (dois primos >= X0) e EE (dois semiprimos X0-asperos) do canal.

Uso:  --testes   teste do teste
      --piloto   so N = 1000
      --tudo     familias A e B, e o balanco modo a modo (N = 2000 e mais quatro)
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh

from dirac_conjugacao_goldbach import previsto

AQUI = os.path.dirname(os.path.abspath(__file__))

# parametros fixados antes de qualquer resultado
X0_PADRAO = 7
FAMILIA_A = [1000, 2000, 4000, 8000, 16000]          # os mesmos X da Tabela 2 do Paper 7
FAMILIA_B = [16384, 16170, 16382]                    # 2^14;  2*3*5*7^2*11;  2*8191
N_MODOS = [2000]                                     # fixado antes dos resultados
N_MODOS_DEPOIS = [600, 1000, 2310, 3000]             # acrescentados depois de ver N = 2000

# Tabela 2 do Paper 7 (gemeos), para o teste do teste: X -> (E_max, wt/PP, wt/EE, razao/pi*)
PAPER7 = {1000: (12.943, 1.0309, 0.026980, 0.2316),
          2000: (17.412, 1.0219, 0.016255, 0.2096)}


def primos_ate(n):
    c = bytearray([1]) * (n + 1)
    c[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if c[i]:
            c[i * i::i] = bytearray(len(c[i * i::i]))
    return [i for i in range(n + 1) if c[i]]


def liouville_ate(X):
    om = np.zeros(X + 1, dtype=np.int64)
    for p in primos_ate(X):
        q = p
        while q <= X:
            om[q::q] += 1
            q *= p
    lam = np.where(om % 2 == 0, 1, -1)
    lam[0] = 0
    return lam


def modo_pf(X, X0):
    """Autovetor de Perron-Frobenius de D_mult em {1..X} (indices 0..X, o 0 isolado)."""
    P_use = [p for p in primos_ate(X) if p >= X0]
    D = lil_matrix((X + 1, X + 1), dtype=float)
    for p in P_use:
        for a in range(1, X // p + 1):
            D[a, a * p] = 1.0
            D[a * p, a] = 1.0
    D = D.tocsr()
    vals, vecs = eigsh(D, k=1, which="LA", tol=1e-13)
    E = float(vals[0])
    v = np.abs(vecs[:, 0])
    res = float(np.max(np.abs(D @ v - E * v)))
    assert res < 1e-8, res
    # o modo de PF vive na componente do 1 (os X0-asperos); fora dela o eigsh deixa ruido ~1e-15
    fora = np.zeros(X + 1, dtype=bool)
    fora[0] = True
    for q in primos_ate(X0 - 1):
        fora[q::q] = True
    assert float(v[fora].max()) < 1e-10, float(v[fora].max())
    v[fora] = 0.0
    v /= np.linalg.norm(v)
    return E, v, P_use


def semiprimos_asperos(X, P_use):
    s = set()
    for p in P_use:
        if p * p > X:
            break
        for q in P_use:
            if p * q > X:
                break
            s.add(p * q)
    return s


def canal_gemeos(X, X0=X0_PADRAO):
    E, v, P_use = modo_pf(X, X0)
    S = set(P_use)
    semis = semiprimos_asperos(X, P_use)
    pp = [p for p in P_use if (p + 2) in S]
    ee = [e for e in semis if (e + 2) in semis]
    sig_pp = 2 * E * E * sum(v[p] * v[p + 2] for p in pp)
    sig_ee = 2 * E * E * sum(v[e] * v[e + 2] for e in ee)
    per_pp, per_ee = sig_pp / len(pp), sig_ee / len(ee)
    return dict(X=X, pi=len(P_use), nPP=len(pp), nEE=len(ee), E=E, sigPP=sig_pp, sigEE=sig_ee,
                porPP=per_pp, porEE=per_ee, razao=per_pp / per_ee,
                razao_pi=per_pp / per_ee / len(P_use))


def canal_goldbach(N, X0=X0_PADRAO, X=None):
    X = N if X is None else X
    E, v, P_use = modo_pf(X, X0)
    lam = liouville_ate(X)
    S = set(P_use)
    semis = semiprimos_asperos(X, P_use)
    ns = [n for n in range(1, N) if n <= X and N - n <= X]
    pp = [n for n in ns if n in S and (N - n) in S]            # pares ordenados
    ee = [n for n in ns if n in semis and (N - n) in semis]
    sig_pp = E * E * sum(v[n] * v[N - n] for n in pp)          # = 2 E^2 sobre pares nao ordenados
    sig_ee = E * E * sum(v[n] * v[N - n] for n in ee)
    npp, nee = len(pp) / 2, len(ee) / 2
    per_pp = sig_pp / npp if npp else float("nan")
    per_ee = sig_ee / nee if nee else float("nan")
    diag = E * E * sum(v[n] * v[N - n] for n in ns if lam[n] == lam[N - n])   # E^2 <psi|R^diag|psi>
    cheio = E * E * sum(v[n] * v[N - n] for n in ns)                          # E^2 <psi|R|psi>
    return dict(N=N, X=X, pi=len(P_use), nPP=npp, nEE=nee, E=E, sigPP=sig_pp, sigEE=sig_ee,
                porPP=per_pp, porEE=per_ee,
                razao=per_pp / per_ee if nee and npp else float("nan"),
                razao_pi=per_pp / per_ee / len(P_use) if nee and npp else float("nan"),
                E2_Delta_diag=diag, E2_Delta_cheio=cheio,
                suporte_fora_dos_asperos=float(max(
                    (v[n] for n in range(1, X + 1) if any(n % q == 0 for q in (2, 3, 5))), default=0.0)))


def modo_a_modo(N, X0=X0_PADRAO):
    """Balanco sum_{E_j>0} E_j^2 Delta_j = (1/2) Tr(D^2 R_N) e a parte do modo de PF."""
    X = N
    P = primos_ate(X)
    P_use = [p for p in P if p >= X0]
    lam = liouville_ate(X)
    D = np.zeros((X, X))
    for p in P_use:
        for a in range(1, X // p + 1):
            D[a - 1, a * p - 1] = 1.0
            D[a * p - 1, a - 1] = 1.0
    R = np.zeros((X, X))
    for n in range(1, N):
        R[n - 1, N - n - 1] = 1.0
    G5 = lam[1:].astype(float)
    Rd = 0.5 * (R + (G5[:, None] * R) * G5[None, :])
    ev, vec = np.linalg.eigh(D)
    idx = np.where(ev > 1e-9)[0]
    idx = idx[np.argsort(-ev[idx])]
    Ep, Vp = ev[idx], vec[:, idx]
    delta = np.einsum("ij,ij->j", Vp, Rd @ Vp)
    c = Ep ** 2 * delta
    meio_traco = 0.5 * float(np.trace(D @ D @ R))
    w = {p: 1 for p in P}
    prev, partes = previsto(X, X0, N, w, P_use)
    return dict(N=N, X0=X0, modos_positivos=int(len(Ep)), E_max=float(Ep[0]),
                gap_E=float(Ep[0] - Ep[1]),
                soma=float(c.sum()), meio_traco=meio_traco, previsto_meio=prev / 2,
                partes_meio={k: val / 2 for k, val in partes.items()},
                pf=float(c[0]), resto=float(c[1:].sum()),
                parte_pf=float(c[0] / c.sum()) if c.sum() else float("nan"))


def testes():
    ok = True
    print("T1  canal de gemeos reproduz a Tabela 2 do Paper 7")
    for X, (E0, pp0, ee0, rp0) in PAPER7.items():
        r = canal_gemeos(X)
        b = (abs(r["E"] - E0) < 6e-4 and abs(r["porPP"] - pp0) < 6e-5
             and abs(r["porEE"] - ee0) < 6e-7 and abs(r["razao_pi"] - rp0) < 6e-5)
        ok &= b
        print(f"    X={X}: E={r['E']:.3f} porPP={r['porPP']:.4f} porEE={r['porEE']:.6f} "
              f"razao/pi={r['razao_pi']:.4f}  {'PASSA' if b else 'FALHA'}")
    print("T2  balanco no canal de Goldbach (N = 600): soma dos modos = (1/2)Tr(D^2 R) = formula exata")
    m = modo_a_modo(600)
    b = abs(m["soma"] - m["meio_traco"]) < 1e-8 and abs(m["meio_traco"] - m["previsto_meio"]) < 1e-9
    ok &= b
    print(f"    soma={m['soma']:.9f} meio_traco={m['meio_traco']:.9f} formula={m['previsto_meio']:.9f}"
          f"  {'PASSA' if b else 'FALHA'}")
    print("T3  N impar: o modo de PF vive nos 7-asperos, entao <psi|R_N|psi> = 0")
    g = canal_goldbach(1001)
    b = g["E2_Delta_cheio"] == 0.0 and g["suporte_fora_dos_asperos"] == 0.0
    ok &= b
    print(f"    E^2<psi|R|psi>={g['E2_Delta_cheio']:.3e} suporte fora={g['suporte_fora_dos_asperos']:.1e}"
          f"  {'PASSA' if b else 'FALHA'}")
    print("T4  as duas rotinas dao a mesma parte de PF (N = 600)")
    g = canal_goldbach(600)
    b = abs(g["E2_Delta_diag"] - m["pf"]) < 1e-8
    ok &= b
    print(f"    esparsa={g['E2_Delta_diag']:.9f} densa={m['pf']:.9f}  {'PASSA' if b else 'FALHA'}")
    print("TESTES:", "TODOS PASSAM" if ok else "HA FALHA")
    return ok


def linha(r, canal):
    rot = f"N={r['N']:6d}" if canal == "goldbach" else f"X={r['X']:6d}"
    return (f"  {canal:8s} {rot} pi*={r['pi']:5d} #PP={r['nPP']:7.1f} #EE={r['nEE']:7.1f} E={r['E']:7.3f} "
            f"por PP={r['porPP']:.4f} por EE={r['porEE']:.6f} razao={r['razao']:7.1f} "
            f"razao/pi*={r['razao_pi']:.4f} | total PP={r['sigPP']:8.2f} total EE={r['sigEE']:7.3f}")


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "--testes"
    if modo == "--testes":
        sys.exit(0 if testes() else 1)
    if modo == "--piloto":
        print(linha(canal_gemeos(1000), "gemeos"))
        print(linha(canal_goldbach(1000), "goldbach"))
        sys.exit(0)
    if modo == "--tudo":
        if not testes():
            sys.exit(1)
        saida = {"X0": X0_PADRAO, "A_gemeos": [], "A_goldbach": [], "B_goldbach": []}
        print("\nFAMILIA A (X = N, X0 = 7, pesos 1)")
        for N in FAMILIA_A:
            t, g = canal_gemeos(N), canal_goldbach(N)
            saida["A_gemeos"].append(t)
            saida["A_goldbach"].append(g)
            print(linha(t, "gemeos"))
            print(linha(g, "goldbach"))
        print("\nFAMILIA B (dependencia em N)")
        for N in FAMILIA_B:
            g = canal_goldbach(N)
            saida["B_goldbach"].append(g)
            print(linha(g, "goldbach"))
        print("\nBALANCO MODO A MODO")
        saida["modo_a_modo"] = []
        for N in N_MODOS + N_MODOS_DEPOIS:
            m = modo_a_modo(N)
            m["pares_goldbach_de_N"] = canal_goldbach(N)["nPP"]
            saida["modo_a_modo"].append(m)
            pm = m["partes_meio"]
            print(f"  N={N:5d} total={m['soma']:8.3f} = Goldbach de N {pm['goldbach_N']:.1f} + de N/m "
                  f"{pm['goldbach_N_sobre_m']:.1f} + pq+1 {pm['pq_mais_1']:.1f} + diagonal {pm['diagonal']:.1f}"
                  f" | modo PF={m['pf']:8.3f} ({100 * m['parte_pf']:.1f}% do total) resto={m['resto']:8.3f}"
                  f" | pares de Goldbach de N: {m['pares_goldbach_de_N']:.1f}")
        with open(os.path.join(AQUI, "dirac_pf_goldbach.json"), "w", encoding="utf-8") as f:
            json.dump(saida, f, indent=1, ensure_ascii=False)
        print("\ngravado: dirac_pf_goldbach.json")
