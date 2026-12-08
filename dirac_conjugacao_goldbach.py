# Operador de Dirac do Paper 7 estendido aos inteiros negativos.
# Pergunta: inserir a conjugacao C (n -> -n) no traco cubico troca gemeos por Goldbach?
# Aritmetica inteira exata (pesos inteiros aleatorios).
import random
import numpy as np


def primos_ate(n):
    c = bytearray([1]) * (n + 1)
    c[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if c[i]:
            c[i * i::i] = bytearray(len(c[i * i::i]))
    return [i for i in range(n + 1) if c[i]]


def liouville(n):
    n = abs(n)
    s, d = 0, 2
    while d * d <= n:
        while n % d == 0:
            n //= d
            s += 1
        d += 1
    if n > 1:
        s += 1
    return -1 if s % 2 else 1


def monta(X, X0, h, w, dobrado):
    I = ([n for n in range(-X, 0)] if dobrado else []) + list(range(1, X + 1))
    pos = {n: k for k, n in enumerate(I)}
    m = len(I)
    A = np.zeros((m, m), dtype=np.int64)
    T = np.zeros((m, m), dtype=np.int64)
    C = np.zeros((m, m), dtype=np.int64)
    G5 = np.zeros((m, m), dtype=np.int64)
    P = [p for p in primos_ate(X) if p >= X0]
    for n in I:
        G5[pos[n], pos[n]] = liouville(n)
        if dobrado:
            C[pos[n], pos[-n]] = 1
        for p in P:
            if abs(p * n) > X:
                break
            A[pos[n], pos[p * n]] = w[p]
            A[pos[p * n], pos[n]] = w[p]
        if n + h in pos:
            T[pos[n], pos[n + h]] = 1
            T[pos[n + h], pos[n]] = 1
    return I, pos, A, T, C, G5, P


def tr(M):
    return int(np.trace(M))


def zero(M):
    return not np.any(M)


def teste_do_teste():
    # reproduz o Teorema cubico do Paper 7 (gemeos, h = 2, X0 >= 6, sem C)
    X, X0 = 400, 7
    w = {p: random.randint(1, 9) for p in primos_ate(X)}
    I, pos, A, T, C, G5, P = monta(X, X0, 2, w, dobrado=False)
    assert zero(A.dot(G5) + G5.dot(A)), "quiralidade"
    assert tr(A.dot(A).dot(A)) == 0
    lin = 3 * tr(A.dot(A).dot(T))
    S = set(P)
    alvo = 6 * sum(w[p] * w[p + 2] * (1 + (1 if p * (p + 2) <= X else 0))
                   for p in P if p + 2 in S)
    assert tr(A.dot(T).dot(T)) == 0 and tr(T.dot(T).dot(T)) == 0
    assert lin == alvo and alvo > 0, (lin, alvo)
    return lin


def previsto(X, X0, N, w, P):
    """Tr(A+^2 R_N) pela enumeracao dos caminhos de 2 passos entre i e N - i."""
    S = set(P)
    tot = 0
    partes = {"goldbach_N": 0, "goldbach_N_sobre_m": 0, "pq_mais_1": 0, "diagonal": 0}
    for m in range(1, N + 1):
        if N % m:
            continue
        Q = N // m
        for p in P:
            q = Q - p
            if q in S and q != p and p * m <= X and q * m <= X:
                v = w[p] * w[q] * (1 + (1 if p * q * m <= X else 0))
                tot += v
                partes["goldbach_N" if m == 1 else "goldbach_N_sobre_m"] += v
    for i in range(1, N + 1):
        if N % i:
            continue
        r = N // i - 1                      # r = p q
        for p in P:
            if p * p > r:
                break
            if r % p == 0 and (r // p) in S and i * r <= X:
                q = r // p
                v = 2 * (2 * w[p] * w[q] if p != q else w[p] * w[p])   # (i, j) e (j, i)
                tot += v
                partes["pq_mais_1"] += v
    if N % 2 == 0 and N // 2 <= X:
        u = N // 2
        v = sum(w[p] ** 2 for p in P if p * u <= X) + sum(w[p] ** 2 for p in P if u % p == 0)
        tot += v
        partes["diagonal"] = v
    return tot, partes


def caso(X, X0, N, semente):
    random.seed(semente)
    w = {p: random.randint(1, 9) for p in primos_ate(X)}
    I, pos, A, T, C, G5, P = monta(X, X0, N, w, dobrado=True)
    # C comuta com tudo; gamma5 anticomuta com A
    assert zero(C.dot(A) - A.dot(C)) and zero(C.dot(T) - T.dot(C))
    assert zero(A.dot(G5) + G5.dot(A)) and zero(C.dot(G5) - G5.dot(C))
    # arestas de T_N entre +p e -q  <=>  p + q = N
    S = set(P)
    arestas = sorted((a, -b) for a in I for b in I
                     if a > 0 > b and T[pos[a], pos[b]] == 1 and a in S and -b in S)
    goldbach = sorted((p, N - p) for p in P if (N - p) in S)
    assert arestas == goldbach, (arestas[:5], goldbach[:5])
    # setores: no setor par T = S + R, no impar T = S - R
    n = len([i for i in I if i > 0])
    Sh = np.zeros((X, X), dtype=np.int64)
    Rh = np.zeros((X, X), dtype=np.int64)
    for i in range(1, X + 1):
        for j in range(1, X + 1):
            if abs(i - j) == N:
                Sh[i - 1, j - 1] = 1
            if i + j == N:
                Rh[i - 1, j - 1] = 1
    Tpp = np.array([[T[pos[i], pos[j]] for j in range(1, X + 1)] for i in range(1, X + 1)], dtype=np.int64)
    Tpm = np.array([[T[pos[i], pos[-j]] for j in range(1, X + 1)] for i in range(1, X + 1)], dtype=np.int64)
    assert zero(Tpp - Sh) and zero(Tpm - Rh)
    # traco torcido
    assert tr(C.dot(A).dot(A).dot(A)) == 0
    lin = 3 * tr(C.dot(A).dot(A).dot(T))
    prev, partes = previsto(X, X0, N, w, P)
    assert lin == 6 * prev, (lin, 6 * prev, partes)
    # sem C o mesmo operador conta pares de primos com diferenca N (e os termos analogos)
    return dict(X=X, X0=X0, N=N, pares_goldbach=len(goldbach), coef_g=lin, partes=partes,
                g2=3 * tr(C.dot(A).dot(T).dot(T)), g3=tr(C.dot(T).dot(T).dot(T)))


if __name__ == "__main__":
    print("teste do teste (Paper 7, gemeos): coef. de g =", teste_do_teste(), " OK")
    for (X, X0, N, s) in [(120, 2, 60, 1), (120, 3, 60, 2), (200, 3, 98, 3), (150, 7, 150, 4),
                          (90, 3, 61, 5), (300, 3, 128, 6), (60, 2, 96, 7)]:
        print(caso(X, X0, N, s))
    print("TODOS OS CASOS CONFEREM")
