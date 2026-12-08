// dirac_pf_crivo.cpp — Perron-Frobenius do operador de Dirac do Paper 7 pela formula fechada,
// nos canais de gemeos (n, n+2) e de Goldbach (n, N-n), com X = N, X0 = 7, pesos 1.
//
// Crivo segmentado nos 7-asperos (n = 30k + c): para cada lado guarda Omega e o menor fator primo.
// Para cada par PP (dois primos) ou EE (dois semiprimos) soma U(n) U(m), com
//   primo q   : U(q)   = (1 + d(X/q)/E2) / (1 - (d(X/q) - [q^2 <= X])/E2)
//   e = q1 q2 : U(e)   = ((U(q1)+U(q2)) (1+r) + 2r) / (1 - r),  r = d(X/e)/E2
//   e = q^2   : U(q^2) = (U(q) (1+r) + r) / (1 - r)
// onde d(y) = #primos em [7, y] (tabela de Lucy) e E2 = d(X).
// A mesma formula esta em dirac_pf_grande.py (U_fechado), que a compara com o autovetor exato.
//
// Uso: dirac_pf_crivo N saida.csv [threads]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <windows.h>
using namespace std;
typedef unsigned long long u64;
typedef unsigned int u32;

static const u32 SEG = 1 << 15;
static const u64 TAREFA = 1ull << 22;                     // em unidades de k
static const int ESC = 16, LIM = 50;                      // log2 em 1/16; sobra > LIM = ha' um primo acima da raiz
static const int RES8[8] = {1, 7, 11, 13, 17, 19, 23, 29};
static int INV30[30];                                     // inverso mod 30 (0 se nao e' unidade)

static u64 N, R_;                                         // X = N; R_ = piso da raiz de N
static vector<u32> PR, W;                                 // primos >= 7 ate' R_; peso = (log << 4) | 1
static vector<double> UT;                                 // U dos primos do crivo
struct Pot { u64 q; u32 w; };
static vector<Pot> potP, potG;                            // potencias p^j, j >= 2: q < TAREFA; q >= TAREFA
static vector<u64> piLo, piHi;                            // pi(v), v <= R_;  pi(N/k), k <= R_
static double E2;
static size_t iBig;

static inline int lg(u64 x) { return (int)floor(ESC * log2((double)x) + 0.5); }
static inline u64 Pi7(u64 y) { if (y < 7) return 0; return (y <= R_ ? piLo[y] : piHi[N / y]) - 3; }   // y = piso(N/m)
static inline double Uprimo(u64 q) {
    if (q > N / 7) return 1.0;
    double d = (double)Pi7(N / q), sq = (q <= R_) ? 1.0 : 0.0;
    return (1.0 + d / E2) / (1.0 - (d - sq) / E2);
}
static inline double Usemi(u64 e, u32 i) {
    u64 q1 = PR[i], q2 = e / q1; double u1 = UT[i];
    double rho = (e <= N / 7) ? (double)Pi7(N / e) / E2 : 0.0;
    if (q1 == q2) return (u1 * (1 + rho) + rho) / (1 - rho);
    return ((u1 + Uprimo(q2)) * (1 + rho) + 2 * rho) / (1 - rho);
}
// menor k >= 0 com 30 k = M (mod q), para 0 <= M < q e q coprimo com 30
static inline u64 resid(u64 q, u64 M) { u64 t = ((30 - M % 30) % 30 * (u64)INV30[q % 30]) % 30; return (M + q * t) / 30; }

static void lucy() {
    piLo.assign(R_ + 2, 0); piHi.assign(R_ + 2, 0);
    for (u64 i = 1; i <= R_; i++) { piLo[i] = i - 1; piHi[i] = N / i - 1; }
    for (u64 p = 2; p <= R_; p++) {
        if (piLo[p] == piLo[p - 1]) continue;
        u64 pc = piLo[p - 1], p2 = p * p, lim = min(R_, N / p2);
        for (u64 i = 1; i <= lim; i++) { u64 d = i * p; piHi[i] -= (d <= R_ ? piHi[d] : piLo[N / d]) - pc; }
        for (u64 i = R_; i >= p2; i--) piLo[i] -= piLo[i / p] - pc;
    }
}

struct Acc {
    u64 nPP, nEE, nPE, dPP, dEE; double sPP, sEE;
    Acc() { memset(this, 0, sizeof(*this)); }
    void mais(const Acc& o) { nPP += o.nPP; nEE += o.nEE; nPE += o.nPE; dPP += o.dPP; dEE += o.dEE; sPP += o.sPP; sEE += o.sEE; }
};

// canal 0: gemeos (m = n + 2);  canal 1: Goldbach (m = N - n).  n = 30 k + c, k em [a, b)
static void tarefa(int ch, int c, u64 a, u64 b, Acc& S) {
    static thread_local vector<u32> A, B, oA, oB; static thread_local vector<u64> sA, sB;
    static thread_local vector<pair<u32, u32> > eA, eB;
    size_t np = PR.size(), n2 = potP.size();
    A.resize(SEG); B.resize(SEG); oA.resize(np); oB.resize(np); sA.resize(n2); sB.resize(n2);
    u64 cA = (u64)c, cB = (u64)c + 2, span = b - a;
#define M_A(q) (((q) - cA % (q)) % (q))
#define M_B(q) (ch == 1 ? (N - cA) % (q) : ((q) - cB % (q)) % (q))
    for (size_t i = 0; i < np; i++) {
        u64 p = PR[i], r = a % p, ra = resid(p, M_A(p)), rb = resid(p, M_B(p));
        oA[i] = (u32)(ra >= r ? ra - r : ra + p - r); oB[i] = (u32)(rb >= r ? rb - r : rb + p - r);
    }
    for (size_t j = 0; j < n2; j++) {
        u64 q = potP[j].q, r = a % q, ra = resid(q, M_A(q)), rb = resid(q, M_B(q));
        sA[j] = ra >= r ? ra - r : ra + q - r; sB[j] = rb >= r ? rb - r : rb + q - r;
    }
    eA.clear(); eB.clear();
    for (size_t j = 0; j < potG.size(); j++) {
        u64 q = potG[j].q, r = a % q, ra = resid(q, M_A(q)), rb = resid(q, M_B(q)), o;
        o = ra >= r ? ra - r : ra + q - r; if (o < span) eA.push_back(make_pair((u32)o, potG[j].w));
        o = rb >= r ? rb - r : rb + q - r; if (o < span) eB.push_back(make_pair((u32)o, potG[j].w));
    }
    sort(eA.begin(), eA.end()); sort(eB.begin(), eB.end());
    size_t iA = 0, iB = 0;
    for (u64 lo = a; lo < b; lo += SEG) {
        u32 len = (u32)min<u64>(SEG, b - lo), base = (u32)(lo - a);
        memset(A.data(), 0, 4 * (size_t)len); memset(B.data(), 0, 4 * (size_t)len);
        u32 *pa = A.data(), *pb = B.data();
        for (size_t i = np; i-- > iBig; ) {               // primos em ordem decrescente: o ultimo que escreve e' o menor
            u32 p = PR[i], w = W[i], tag = (u32)i << 14, o;
            o = oA[i]; if (o < len) { pa[o] = ((pa[o] + w) & 0x3FFF) | tag; o += p; } oA[i] = o - len;
            o = oB[i]; if (o < len) { pb[o] = ((pb[o] + w) & 0x3FFF) | tag; o += p; } oB[i] = o - len;
        }
        for (size_t i = iBig; i-- > 0; ) {
            u32 p = PR[i], w = W[i], tag = (u32)i << 14, o;
            for (o = oA[i]; o < len; o += p) pa[o] = ((pa[o] + w) & 0x3FFF) | tag; oA[i] = o - len;
            for (o = oB[i]; o < len; o += p) pb[o] = ((pb[o] + w) & 0x3FFF) | tag; oB[i] = o - len;
        }
        for (size_t j = 0; j < n2; j++) {
            u64 q = potP[j].q, o; u32 w = potP[j].w;
            for (o = sA[j]; o < len; o += q) pa[o] += w; sA[j] = o - len;
            for (o = sB[j]; o < len; o += q) pb[o] += w; sB[j] = o - len;
        }
        while (iA < eA.size() && eA[iA].first < base + len) { pa[eA[iA].first - base] += eA[iA].second; iA++; }
        while (iB < eB.size() && eB[iB].first < base + len) { pb[eB[iB].first - base] += eB[iB].second; iB++; }
        bool miudo = lo < (1ull << 22);
        u64 nmid = 30 * (lo + len / 2) + cA;
        int LaS = lg(nmid), LbS = lg(ch == 1 ? N - nmid : nmid + 2);
        for (u32 t = 0; t < len; t++) {
            u32 va = pa[t], vb = pb[t]; int ca = va & 15, cb = vb & 15;
            if (ca > 2 || cb > 2) continue;
            u64 n = 30 * (lo + t) + cA, m = ch == 1 ? N - n : n + 2;
            int La = LaS, Lb = LbS;
            if (miudo) { La = lg(n); Lb = lg(m); }
            int oa = ca + ((La - (int)((va >> 4) & 1023)) > LIM), ob = cb + ((Lb - (int)((vb >> 4) & 1023)) > LIM);
            if (oa == 1 && ob == 1) {
                double f = 1.0; if (n == m) { f = 0.5; S.dPP++; }
                S.nPP++; S.sPP += f * Uprimo(n) * Uprimo(m);
            } else if (oa == 2 && ob == 2) {
                double f = 1.0; if (n == m) { f = 0.5; S.dEE++; }
                S.nEE++; S.sEE += f * Usemi(n, va >> 14) * Usemi(m, vb >> 14);
            } else if (oa + ob == 3 && oa >= 1 && ob >= 1) S.nPE++;
        }
    }
#undef M_A
#undef M_B
}

struct T { int ch, c; u64 a, b; };

int main(int argc, char** argv) {
    if (argc < 3) { printf("uso: dirac_pf_crivo N saida.csv [threads]\n"); return 1; }
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    N = (u64)(atof(argv[1]) + 0.5); int th = argc > 3 ? atoi(argv[3]) : 14; omp_set_num_threads(th);
    for (int x = 1; x < 30; x++) for (int y = 1; y < 30; y++) if (x * y % 30 == 1) INV30[x] = y;
    double t0 = omp_get_wtime();
    R_ = (u64)sqrt((double)N); while (R_ * R_ > N) R_--; while ((R_ + 1) * (R_ + 1) <= N) R_++;
    lucy();
    E2 = (double)Pi7(N);
    vector<char> comp(R_ + 1, 0);
    for (u64 p = 2; p <= R_; p++) if (!comp[p]) {
        for (u64 m = p * p; m <= R_; m += p) comp[m] = 1;
        if (p < 7) continue;
        u32 w = ((u32)lg(p) << 4) | 1;
        PR.push_back((u32)p); W.push_back(w);
        for (u64 q = p * p; q <= N; q *= p) { Pot t = {q, w}; (q < TAREFA ? potP : potG).push_back(t); if (q > N / p) break; }
    }
    if (PR.size() >= (1u << 18)) { printf("primos demais para 18 bits\n"); return 1; }
    UT.resize(PR.size()); for (size_t i = 0; i < PR.size(); i++) UT[i] = Uprimo(PR[i]);
    iBig = lower_bound(PR.begin(), PR.end(), SEG) - PR.begin();
    printf("N=%llu  pi(N)=%llu  pi*(N)=%.0f  primos do crivo=%zu  potencias=%zu+%zu  preparo %.1f s\n",
           N, piHi[1], E2, PR.size(), potP.size(), potG.size(), omp_get_wtime() - t0); fflush(stdout);

    vector<T> tarefas;
    for (int ch = 0; ch < 2; ch++) for (int j = 0; j < 8; j++) {
        int c = RES8[j], outro = ch == 1 ? (int)((N % 30 + 30 - c) % 30) : (c + 2) % 30;
        if (!INV30[outro]) continue;
        u64 topo = ch == 1 ? N / 2 : N - 2; if (topo < (u64)c) continue;
        u64 K = (topo - c) / 30 + 1;
        for (u64 a = 0; a < K; a += TAREFA) { T t = {ch, c, a, min(a + TAREFA, K)}; tarefas.push_back(t); }
    }
    Acc tot[2]; int nt = (int)tarefas.size(), feitas = 0;
#pragma omp parallel
    {
        Acc meu[2];
#pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < nt; j++) {
            tarefa(tarefas[j].ch, tarefas[j].c, tarefas[j].a, tarefas[j].b, meu[tarefas[j].ch]);
#pragma omp critical(progresso)
            { if (++feitas % 2000 == 0) { printf("   %d de %d tarefas, %.0f s\n", feitas, nt, omp_get_wtime() - t0); fflush(stdout); } }
        }
#pragma omp critical
        { tot[0].mais(meu[0]); tot[1].mais(meu[1]); }
    }
    double seg = omp_get_wtime() - t0;
    FILE* f = fopen(argv[2], "a");
    static const char* nome[2] = {"gemeos", "goldbach"};
    for (int ch = 0; ch < 2; ch++) {
        const Acc& s = tot[ch];
        double nPP = (double)s.nPP - 0.5 * s.dPP, nEE = (double)s.nEE - 0.5 * s.dEE;
        double mPP = nPP > 0 ? s.sPP / nPP : 0, mEE = nEE > 0 ? s.sEE / nEE : 0;
        printf("%-8s N=%llu  #PP=%.1f  #EE=%.1f  #PE=%llu  <UU>PP=%.9f  <UU>EE=%.9f  razao/pi*=%.6f  (%.1f s)\n",
               nome[ch], N, nPP, nEE, s.nPE, mPP, mEE, mEE > 0 ? mPP / mEE : 0, seg);
        fprintf(f, "%llu,%s,%.0f,%.1f,%.1f,%llu,%.17g,%.17g,%.1f\n", N, nome[ch], E2, nPP, nEE, s.nPE, s.sPP, s.sEE, seg);
    }
    fclose(f);
    return 0;
}
