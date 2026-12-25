// Multi-Agent Collaboration Routing (Codeforces 2291A): prices (Lagrangian relaxation) + beam search, AVX2.
//
// This is the readable form of submission/2291A.cpp, which had to fit into 65,535 characters. The code came out of a
// contest: it is dense, many names are short, and names like q_17 are left over from the shortener.
// docs/how-it-works.md explains the method and says where each part is.
//
// Build:  g++ -O2 -std=c++20 -o solver src/solver.cpp        (GCC 13, a processor with AVX2)
// Run:    ./solver < instance.txt                            (stops after about 4.4 s of processor time)
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <bitset>
#include <bits/chrono.h>
#define _IMMINTRIN_H_INCLUDED
#include <smmintrin.h>
#include <avxintrin.h>
#include <avx2intrin.h>
#include <fmaintrin.h>
#ifdef LOCAL
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif
#endif
#define AVXF __attribute__((target("avx2,fma,popcnt"), noinline))
#define AIL __attribute__((target("avx2,fma,popcnt"), always_inline))
#define AI AIL static inline
typedef long long ll;
typedef unsigned long long u64;
typedef unsigned u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char i8;
typedef __m256 v8;
typedef __m256i v8i;
using namespace std;
AI v8 V(float x) { return _mm256_set1_ps(x); }
AI v8 q_1(const float* p) { return _mm256_loadu_ps(p); }
AI v8 la(const float* p) { return _mm256_load_ps(p); }
AI void st(float* p, v8 x) { _mm256_storeu_ps(p, x); }
AI void sp_(float* p, v8 x) { _mm256_store_ps(p, x); }
AI u32 mk(v8 x) { return _mm256_movemask_ps(x); }
AI v8 gt(v8 a, v8 c) { return _mm256_cmp_ps(a, c, _CMP_GT_OQ); }
AI v8 vmax(v8 a, v8 c) { return _mm256_max_ps(a, c); }
AI v8 vmin(v8 a, v8 c) { return _mm256_min_ps(a, c); }
AI v8i lU_(const void* p) { return _mm256_loadu_si256((const v8i*)p); }
AI v8i lA_(const void* p) { return _mm256_load_si256((const v8i*)p); }
AI void sA_(void* p, v8i x) { _mm256_store_si256((v8i*)p, x); }
AI void sU_(void* p, v8i x) { _mm256_storeu_si256((v8i*)p, x); }
AI v8i Z0() { return _mm256_setzero_si256(); }
AI v8i S8(int x) { return _mm256_set1_epi8((char)x); }
AI v8i S16(int x) { return _mm256_set1_epi16((short)x); }
AI v8i S32(int x) { return _mm256_set1_epi32(x); }
AI u32 m8(v8i x) { return _mm256_movemask_epi8(x); }
AI v8i eq8(v8i a, v8i b) { return _mm256_cmpeq_epi8(a, b); }
AI v8 c2f(v8i x) { return _mm256_castsi256_ps(x); }
AI v8i f2i(v8 x) { return _mm256_castps_si256(x); }
AI v8i an_(v8i a, v8i b) { return _mm256_andnot_si256(a, b); }
AI float hmax(v8 s) {
  __m128 x = _mm_max_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  x = _mm_max_ps(x, _mm_movehl_ps(x, x));
  x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 1));
  return _mm_cvtss_f32(x);
}
#pragma GCC optimize "O2"
#ifdef LOCAL
static const double CLK = getenv("CLK") ? atof(getenv("CLK")) : 1;
#ifdef _WIN32
static double now() {
  FILETIME a, b, c, d;
  GetThreadTimes(GetCurrentThread(), &a, &b, &c, &d);
  return ((((u64)d.dwHighDateTime << 32) | d.dwLowDateTime) + (((u64)c.dwHighDateTime << 32) | c.dwLowDateTime)) *
         1e-7 * CLK;
}
#else
static double now() {
  timespec t;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return (t.tv_sec + t.tv_nsec * 1e-9) * CLK;
}
#endif
static double genv(const char* n, double d) {
  const char* s = getenv(n);
  return s ? atof(s) : d;
}
#else
#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall GetProcessTimes(void*, void*, void*, void*, void*);
extern "C" __declspec(dllimport) void* __stdcall GetCurrentProcess();
static double cpuSec() {
  u64 a, b, k, u;
  GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u);
  return (double)(k + u) * 1e-7;
}
#else
static double cpuSec() {
  timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
#endif
// CPU time (that is what Codeforces charges), with a guard that stops after 9 s of wall time
static double now() {
  static auto t0 = chrono::steady_clock::now();
  static double lw = -1, lc = 0, q_4 = 0;
  double w = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
  if (w - lw > .004 || lw < 0) {
    lc = cpuSec();
    lw = w;
  }
  return q_4 = max(q_4, max(lc + (w - lw), w * (4.42 / 9)));
}
static double genv(const char*, double d) { return d; }
#endif
namespace {
const int MX = 512;
int N, fa7;
double L0, B, invB, Qsum = 0, fixedC = 0;
// originals
double O0[MX], P0[MX];
float S0[MX * MX], R0[MX * MX];
int lw0[MX], rw0[MX];
vector<int> suc0[MX], pre0[MX];
// internal (renumbered) data
int perm_[MX + 1];  // internal -> original
double Ov[MX], Pv[MX];
int Lw[MX], Rw[MX];
alignas(64) float W[MX * MX], WT[MX * MX];
int sH[MX + 1], pH[MX + 1];
u8 imp0[MX][MX];
int sA[MX * 64], pA[MX * 64];
alignas(64) int ord_[MX + 40];
int pos_[MX + 40];
double PO[MX + 40], PI[MX + 40];
alignas(64) float POf[MX + 40], PIf[MX + 40], ew[MX + 40];
alignas(64) short sl[MX + 40], sr[MX + 40];
int bestOrd[MX + 40];
double curG, curE, curC, refQG = 1, curF, bestF = -1e18,
                         fixQ = 0;  // fixQ: value of Q+G at which ln is linearized (0: the current order's)
u64 rs = 88172645463325252ULL;
inline u64 rnd() {
  rs ^= rs << 7;
  rs ^= rs >> 9;
  return rs;
}
inline u32 rnd32() { return (u32)(rnd() >> 32); }
float GB[65536 + 1024], XP[65536 + 64];
alignas(64) float LP[32];
int tmpb[MX + 40];
void evalO(const int* o, double& G, double& E, double& C) {  // o: original ids, 1-based
  G = E = 0;
  C = fixedC;
  double T = L0;
  for (int p = 1; p <= N; p++) {
    int x = o[p];
    C += P0[x] * T;
    T += O0[x];
    if (p < N) {
      G += S0[x * MX + o[p + 1]];
      E += R0[x * MX + o[p + 1]];
    }
  }
}
double trueF(double G, double E, double C) { return log(max(1e-9, Qsum + G)) - C * invB - .002 * E; }
double bval(double F, double C) { return C <= B ? F : -1e6 - C * invB; }
double evalF(const int* o) {
  double g, e, c;
  evalO(o, g, e, c);
  return bval(trueF(g, e, c), c);
}
double lnlam = 0, ibl = 0;
void guard() {
  static int o[MX + 2], k[MX + 2], iv[MX];
  static double kF = -1e300;
  for (int p = 1; p <= N; p++) o[p] = perm_[bestOrd[p]];
  bestF = evalF(o);
  if (bestF >= kF)
    kF = bestF, memcpy(k, o, sizeof o);
  else {
    for (int p = 1; p <= N; p++) iv[perm_[p - 1]] = p - 1;
    for (int p = 1; p <= N; p++) bestOrd[p] = iv[k[p]];
    bestF = kF;
  }
}
alignas(64) float residual4[MX + 1][16];
AVXF void cuts4(int a, int c) {
  for (int p = max(1, a - 16); p <= min(c, N); p++) {
    const float* w = W + ord_[p - 1] * MX;
    for (int j = 0; j < 16; j += 8) {
      v8 v = _mm256_i32gather_ps(w, lU_(ord_ + p + j + 1), 4);
      sp_(residual4[p] + j, (v - q_1(ew + p + j + 1)));
    }
  }
}
inline void rebuild(int a, int c) {
  double po = PO[a], q_49 = PI[a];
  int pr = ord_[a - 1];
  for (int p = a; p < c; p++) {
    int x = ord_[p];
    pos_[x] = p;
    ew[p] = W[pr * MX + x];
    po += Ov[x];
    q_49 += Pv[x];
    PO[p + 1] = po;
    PI[p + 1] = q_49;
    POf[p + 1] = (float)po;
    PIf[p + 1] = (float)q_49;
    sl[p] = (short)(p - Lw[x]);
    sr[p] = (short)(Rw[x] - p);
    pr = x;
  }
  ew[c] = W[pr * MX + ord_[c]];
  cuts4(a, c);
}
struct Links {
  u16 q_17, q_16;
  int more;
};
Links link1[MX + 1];
AVXF void trM(const float*, float*);
// edge weights for a given refQG
#pragma GCC optimize "O3"
void setW(double q) {
  refQG = q;
  float a = (float)(1 / q);
  for (int i = 0; i < N; i++) {
    const float *s = S0 + perm_[i] * MX, *r = R0 + perm_[i] * MX;
    float* w = W + i * MX;
    for (int j = 0; j < N; j++) w[j] = s[perm_[j]] * a - .002f * r[perm_[j]];
  }
  trM(W, WT);
}
void reindex() {  // renumber nodes by current position, rebuild everything
  static int np[MX + 1], inv[MX];
  for (int p = 1; p <= N; p++) np[p - 1] = perm_[ord_[p]];
  for (int i = 0; i < N; i++) inv[np[i]] = i;
  if (bestF > -1e17)
    for (int p = 1; p <= N; p++) bestOrd[p] = inv[perm_[bestOrd[p]]];
  memcpy(perm_, np, sizeof(int) * N);
  static int o[MX + 2];
  for (int p = 1; p <= N; p++) o[p] = perm_[p - 1];
  evalO(o, curG, curE, curC);
  setW(fixQ > 0 ? fixQ : max(1e-6, Qsum + curG));
  curF = trueF(curG, curE, curC);
  int x = 0, y = 0;
  for (int i = 0; i < N; i++) {
    int v = perm_[i];
    Ov[i] = O0[v];
    Pv[i] = P0[v];
    Lw[i] = lw0[v];
    Rw[i] = rw0[v];
    sH[i] = x;
    for (int u : suc0[v]) sA[x++] = inv[u];
    pH[i] = y;
    for (int u : pre0[v]) pA[y++] = inv[u];
  }
  sH[N] = x;
  pH[N] = y;
  pos_[N] = 0;
  for (int u = 0; u < N; u++) {
    Links h = {(u16)N, (u16)N, 0};
    for (int k = sH[u]; k < sH[u + 1]; k++)
      if (Lw[sA[k]] < Rw[u] + 16) {
        h.more |= h.q_17 != N;
        h.q_17 = sA[k];
      }
    for (int k = pH[u]; k < pH[u + 1]; k++)
      if (Rw[pA[k]] > Lw[u] - 16) {
        h.more |= h.q_16 != N;
        h.q_16 = pA[k];
      }
    link1[u] = h;
  }
  for (int p = 1; p <= N; p++) ord_[p] = p - 1;
  ord_[0] = N;
  for (int p = N + 1; p < MX + 40; p++) ord_[p] = N;
  PO[1] = PI[1] = 0;
  POf[1] = PIf[1] = 0;
  rebuild(1, N + 1);
}
#pragma GCC optimize "O2"
alignas(64) const int TM[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(64) const float NEG[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
// best value of delta+T*gumbel over insertion points [lo,hi]
AVXF int pickGap(int a, int b, int cR, int sL, const float* rw, const float* cl, float c0, float al, float q_10,
                 float T, const float* gb, float q_50, float lm, float bv) {
  v8 vc = V(c0), va = V(al), vb = V(q_10), vT = V(T), vh = V(q_50), vl = V(lm), neg = la(NEG);
  alignas(32) static float saved[2][MX + 8];
  v8 q_2 = neg, v;
  for (int dir = 0; dir < 2; dir++) {
    int lo = dir ? sL : b + 1, hi = dir ? a - 1 : cR;
    for (int s = lo; s <= hi; s += 8) {
      v = ((_mm256_i32gather_ps(rw, lU_(ord_ + s), 4) + _mm256_i32gather_ps(cl, lU_(ord_ + s - 1), 4)) - q_1(ew + s));
      v = (_mm256_fmadd_ps(vl, vmin(V(0), (vh - v)), v) + vc);
      v = _mm256_fmadd_ps(va, q_1(POf + s), v);
      v = _mm256_fmadd_ps(vb, q_1(PIf + s), v);
      v = _mm256_fmadd_ps(vT, q_1(gb + (s - lo) + dir * 512), v);
      if (s + 7 > hi) v = _mm256_blendv_ps(neg, v, c2f(lU_(TM + 8 - (hi - s + 1))));
      sp_(saved[dir] + s - lo, v);
      q_2 = vmax(q_2, v);
    }
  }
  if (!mk(gt(q_2, V(bv)))) return 0;
  v8 tgt = V(hmax(q_2));
  for (int dir = 0; dir < 2; dir++) {
    int lo = dir ? sL : b + 1, hi = dir ? a - 1 : cR;
    for (int s = lo; s <= hi; s += 8) {
      u32 m = mk(_mm256_cmp_ps(la(saved[dir] + s - lo), tgt, _CMP_EQ_OQ));
      if (m) return s + __builtin_ctz(m);
    }
  }
  return 0;
}
// which block lengths 1..16 starting at a leave a good enough closing edge
AI u32 passmask(int a, float t0, float fkT, const float* xp) {
  v8 vt = V(t0), vk = V(fkT), z = V(0);
  v8 q0 = (vt + la(residual4[a])), q1 = (vt + la(residual4[a] + 8));
  q0 = _mm256_fmadd_ps(vk, (la(LP) + q_1(xp)), vmin(q0, z));
  q1 = _mm256_fmadd_ps(vk, (la(LP + 8) + q_1(xp + 8)), vmin(q1, z));
  return (u32)mk(_mm256_cmp_ps(q0, z, _CMP_GE_OQ)) | ((u32)mk(_mm256_cmp_ps(q1, z, _CMP_GE_OQ)) << 8);
}
// window blockers: elements that cannot shift by l
__attribute__((target("avx2,fma,popcnt"))) inline int limR(int b, int cR, int l) {
  v8i vl = S16(l);
  for (int p = b; p < cR; p += 16) {
    u32 m = m8(_mm256_cmpgt_epi16(vl, lU_(sl + p)));
    if (m) {
      int q = p + (__builtin_ctz(m) >> 1);
      return q < cR ? q : cR;
    }
  }
  return cR;
}
__attribute__((target("avx2,fma,popcnt"))) inline int limL(int a, int sL, int l) {
  v8i vl = S16(l);
  for (int p = a - 16; p > sL - 16; p -= 16) {
    u32 m;
    if (p >= 0)
      m = m8(_mm256_cmpgt_epi16(vl, lU_(sr + p)));
    else {
      m = 0;
      for (int z = 0; z < 16; z++)
        if (p + z >= 1 && sr[p + z] < l) m |= 3u << (2 * z);
    }
    if (m) {
      int q = p + ((31 - __builtin_clz(m)) >> 1);
      return q >= sL ? q + 1 : sL;
    }
  }
  return sL;
}
// exchange scan: swap block [p,p+l) with equal-length block [q,q+l), q in [lo,hi]; tgt<-1e29: return best, else find position of tgt
alignas(64) float KF[8][8];
alignas(64) int KI[3][8];
#define KL(k) la(KF[k])
#define KJ(k) lA_(KI[k])
AVXF float swscan(int lo, int hi, int p, int l, bool q_12, float T, const float* gb, float tgt, int* pos) {
  const float *WA = W + ord_[p - 1] * MX, *CB = WT + ord_[p + l] * MX, *CX = WT + ord_[p] * MX,
              *WX = W + ord_[p + l - 1] * MX;
  const short* sk = q_12 ? sr : sl;
  {
    float kv[8] = {-ew[p] - ew[p + l],
                   (float)ibl,
                   T,
                   (float)(PO[p + l] - PO[p]),
                   (float)(PI[p + l] - PI[p]),
                   q_12 ? POf[p] : POf[p + l],
                   q_12 ? PIf[p] : PIf[p + l],
                   tgt};
    for (int k = 0; k < 8; k++)
      for (int z = 0; z < 8; z++) KF[k][z] = kv[k];
    for (int z = 0; z < 8; z++) KI[0][z] = hi, KI[1][z] = p, KI[2][z] = z;
  }
  v8 q_2 = la(NEG);
  for (int q = lo; q <= hi; q += 8) {
    __asm__ volatile("" ::: "memory");  // constants stay in static memory: no AVX stack spills
    v8 v = _mm256_i32gather_ps(WA, lU_(ord_ + q), 4);
    v = (v + _mm256_i32gather_ps(CB, lU_(ord_ + q + l - 1), 4));
    v = (v + _mm256_i32gather_ps(CX, lU_(ord_ + q - 1), 4));
    v = (v + _mm256_i32gather_ps(WX, lU_(ord_ + q + l), 4));
    v = (((v + KL(0)) - q_1(ew + q)) - q_1(ew + q + l));
    v8 o0 = q_1(POf + q), o1 = q_1(POf + q + l), p0 = q_1(PIf + q), p1 = q_1(PIf + q + l), Oy = (o1 - o0),
       Py = (p1 - p0), OM, PM, dc;
    if (!q_12) {
      OM = (o0 - KL(5));
      PM = (p0 - KL(6));
      dc = _mm256_sub_ps(_mm256_mul_ps(KL(4), (OM + Oy)), _mm256_mul_ps(KL(3), (PM + Py)));
      dc = _mm256_add_ps(dc, _mm256_sub_ps(_mm256_mul_ps(Oy, PM), _mm256_mul_ps(OM, Py)));
    } else {
      OM = (KL(5) - o1);
      PM = (KL(6) - p1);
      dc = _mm256_sub_ps(_mm256_mul_ps(Py, (OM + KL(3))), _mm256_mul_ps(Oy, (PM + KL(4))));
      dc = _mm256_add_ps(dc, _mm256_sub_ps(_mm256_mul_ps(KL(3), PM), _mm256_mul_ps(OM, KL(4))));
    }
    v = _mm256_fnmadd_ps(dc, KL(1), v);
    v = _mm256_fmadd_ps(KL(2), q_1(gb + (q - lo)), v);
    v8i idx = _mm256_add_epi32(S32(q), KJ(2)),
        slk = _mm256_min_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(sk + q))),
                               _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(sk + q + l - 1)))),
        dist = q_12 ? _mm256_sub_epi32(KJ(1), idx) : _mm256_sub_epi32(idx, KJ(1));
    v = _mm256_blendv_ps(v, la(NEG), c2f((_mm256_cmpgt_epi32(dist, slk) | _mm256_cmpgt_epi32(idx, KJ(0)))));
    if (tgt < -1e29f)
      q_2 = vmax(q_2, v);
    else {
      u32 m = mk(_mm256_cmp_ps(v, KL(7), _CMP_EQ_OQ));
      if (m) {
        *pos = q + __builtin_ctz(m);
        return tgt;
      }
    }
  }
  return hmax(q_2);
}
double ag_, sHi_;
bool one0, eqN_;
char detGrp(int M) {
  double a = (double)M / max(1, N), b = 0, c = curC * invB, d = 0, e = 0, g = 0;
  ll h = 0, k = 0;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      if (i != j) b += R0[i * MX + j], g += S0[i * MX + j], k += S0[i * MX + j] >= 72.f, h++;
  double r = b / max(1LL, h), s = sHi_ = (double)k / max(1LL, h);
  ag_ = g / max(1.0, N * (N - 1.0));
  if (s <= .2) fa7 = 0;
  int w[MX];
  double l[MX];
  int z = 0;
  for (int i = 0; i < N; i++)
    w[i] = max(1, rw0[i] - lw0[i] + 1), z += lw0[i] == rw0[i], d += (l[i] = log(max(1e-9, O0[i] / max(1.0, P0[i]))));
  sort(w, w + N);
  int m = w[N / 2], x = w[N - 1];
  double u = (double)x / max(1, N), v = (double)m / max(1, x), y = (double)z / max(1, N);
  d /= max(1, N);
  for (int i = 0; i < N; i++) e += (l[i] - d) * (l[i] - d);
  double q = sqrt(e / max(1, N));
  if (a >= 3.8) return 'C';
  if (a >= 1.5 && c < .8) return 'E';
  if (m <= 24 && u <= .25) return (c >= .78 && r < .5 && q >= 1.8) ? 'D' : 'E';
  if (s < .15 && u <= .75 && c < .78) return 'E';
  if (u <= .3 && c >= .8 && y < .02) return 'C';
  if (c < .66 && r < .52 && s >= .15) return 'A';
  if (u <= .65 && c >= .9 && s >= .15) return 'B';
  if (s < .15) return c >= .8 ? 'D' : 'B';
  return (c >= .84 || y >= .04 || v < .3) ? 'D' : 'B';
}

// Each prefix set defines the same accumulated output and remaining constraints.
constexpr int LK_ = 2048;
u16 lRt[MX + 1][LK_];
int lCnt;
u64 lMix[MX + 1];
void lInit() {
  u64 x = 79246813;
  for (int i = 0; i < N; i++) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    lMix[i] = x;
  }
}
void lTake(const int* ord, bool rev = 0) {
  if (lCnt == LK_) return;
  lRt[0][lCnt] = rev;
  for (int t = 1; t <= N; t++) lRt[t][lCnt] = perm_[ord[t]];
  lCnt++;
}
// Pricing. Positions are split into epochs of EL; inside an epoch all vectors and the kernel are
// compact over the nodes whose windows meet it. Arc messages live only in the windows of their nodes and are stored per arc over the positions.
const int MA = 2048, BM = 61000, BX = BM + BM / 4 + 64, EL = 16, NE = MX / EL + 1, MW = MX + 8;
alignas(64) float K[MX * MX], LK[MX * MX], g[MW][MW], f[MW][MW], b[MW][MW], mc[MW][MW], uc[MW][MW], ac[MW][MW],
    mu[MW][MX], q_38[MW][MX], ls[MX + 3][MX], muT[MX][MW], adT[MX][MW], LU[MA][MW], LV[MA][MW], q_33[MX], pn[MX],
    q_29[MX], cT[NE][MW], cP[NE][MW], cO[NE][MW], tv[MW];
alignas(64) int en[NE][MW], em[NE][MW], cL[NE][MW], cR[NE][MW];
int ne, es[NE], ko[NE], au[MA], av[MA], nA, n8, act[MX + 8];
float* Kp;  // shares its memory with pa, the parents of the beam: prices and beams never run at the same time
double lamb[MX], A[MX + 3], P[MX + 3], stp[MX], pv[MX], T, ic, cps;

AI v8 vexp(v8 x) {
  x = vmax(V(-87.f), vmin(V(87.f), x));
  v8 k = _mm256_floor_ps(x * V(1.44269504f) + V(.5f)), r = x - k * V(.693147181f);
  return (V(1) + r * (V(1) + r * (V(.5f) + r * (V(.16666667f) + r * (V(.04166667f) + r * V(.00833333f)))))) *
         c2f(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(k), S32(127)), 23));
}
AI v8 vlog(v8 x) {
  v8i j = f2i(x), q = _mm256_srai_epi32(_mm256_sub_epi32(j, S32(0x3f3504f3)), 23);
  x = c2f(_mm256_sub_epi32(j, _mm256_slli_epi32(q, 23)));
  v8 z = (x - V(1)) / (x + V(1)), w = z * z;
  return _mm256_cvtepi32_ps(q) * V(.693147181f) + z * (V(2) + w * (V(.6666667f) + w * (V(.4f) + w * V(.285714f))));
}
AI float hsum(v8 s) {
  __m128 x = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  x = _mm_hadd_ps(x, x);
  x = _mm_hadd_ps(x, x);
  return _mm_cvtss_f32(x);
}
AI v8 rv(v8 x) {
  x = _mm256_permute_ps(x, 0x1B);
  return _mm256_permute2f128_ps(x, x, 1);
}
// running sum before each lane, c: running total (all lanes)
AI v8 psum(v8 x, v8& c) {
  v8 o = c;
  x = x + c2f(_mm256_slli_si256(f2i(x), 4));
  x = x + c2f(_mm256_slli_si256(f2i(x), 8));
  x = x + _mm256_permute_ps(_mm256_permute2f128_ps(x, x, 8), 255) + c;
  c = _mm256_permute_ps(_mm256_permute2f128_ps(x, x, 0x11), 255);
  v8 y = _mm256_permute2f128_ps(o, x, 0x20);
  return c2f(_mm256_alignr_epi8(f2i(x), f2i(y), 12));
}
// 8x8 transpose: d[k][i]=s[i][k]
AI void t8(const float* const* s, float* const* d) {
  for (int h = 0; h < 8; h += 4) {
    auto r = [&](int i) AIL {
      return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(s[i] + h)), _mm_loadu_ps(s[i + 4] + h), 1);
    };
    v8 p = r(0), q = r(1), u = r(2), w = r(3), a = _mm256_unpacklo_ps(p, q), c = _mm256_unpackhi_ps(p, q),
       e = _mm256_unpacklo_ps(u, w), z = _mm256_unpackhi_ps(u, w);
    st(d[h], _mm256_shuffle_ps(a, e, 0x44));
    st(d[h + 1], _mm256_shuffle_ps(a, e, 0xEE));
    st(d[h + 2], _mm256_shuffle_ps(c, z, 0x44));
    st(d[h + 3], _mm256_shuffle_ps(c, z, 0xEE));
  }
}
// compact rows of epoch positions <-> rows per node
#pragma GCC optimize "O3"
typedef double v4d __attribute__((__vector_size__(32)));
typedef u64 v4l __attribute__((__vector_size__(32)));
typedef float v4f __attribute__((__vector_size__(16)));
template <class T, class U>
AI T bc(U x) {
  return __builtin_bit_cast(T, x);
}
AVXF void dlA(float* o, float* a, int n, double c = 1) {
  for (int i = n; i < n + 3; i++) a[i] = 1;
  for (int i = 0; i < n; i += 4) {
    v4d x = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
    v4l q = bc<v4l>(x), e = (q + 0x95f619980c433LL) >> 52;
    v4d m = bc<v4d>(q - ((e - 1023) << 52)), u = (m - 1) / (m + 1), w = u * u, p = w * 0;
    for (int j = 13; j > 0; j -= 2) p = w * p + 1. / j;
    _mm_storeu_ps(
        o + i,
        _mm256_cvtpd_ps(((bc<v4d>(e | (1075ULL << 52)) - 4503599627371519.) * .6931471805599453 + (u + u) * p) * c));
  }
}
AI void deA(float* o, const float* a, int n, float t) {
  for (int i = 0; i < n; i += 4) {
    v4f f = _mm_loadu_ps(a + i);
    f = f / t;
    v4d x = _mm256_cvtps_pd(f), k = (x / .6931471805599453 + 6755399441055744.) - 6755399441055744.,
        r = x - k * .6931471805599453, p = k * 0 + 1;
    for (int j = 9; j; j--) p = r * (1. / j) * p + 1;
    v4f y = _mm256_cvtpd_ps(p * bc<v4d>(bc<v4l>(k + 4503599627371519.) << 52));
    y = y < 1.f ? 1.f - y : 0.f;
    _mm_storeu_ps(o + i, y);
  }
}
AVXF void toNode(float (*s)[MW], float (*d)[MW]) {
  for (int e = 0; e < ne; e++)
    for (int p = e * EL; p <= min(N, e * EL + EL - 1); p += 8)
      for (int j = 0; j < es[e]; j += 8) {
        const float* x[8];
        float* y[8];
        for (int k = 0; k < 8; k++) x[k] = s[p + k] + j, y[k] = d[en[e][j + k]] + p;
        t8(x, y);
      }
}
AVXF void toPos(float (*s)[MW], float (*d)[MW]) {
  for (int e = 0; e < ne; e++)
    for (int p = e * EL; p <= min(N, e * EL + EL - 1); p += 8)
      for (int j = 0; j < es[e]; j += 8) {
        const float* x[8];
        float* y[8];
        for (int k = 0; k < 8; k++) x[k] = s[en[e][j + k]] + p, y[k] = d[p + k] + j;
        t8(x, y);
      }
}
AVXF void gath(float* o, const float* s, const int* ix, int n) {
  for (int j = 0; j < n; j += 8) sp_(o + j, _mm256_i32gather_ps(s, lU_(ix + j), 4));
}
// o = sum of c[i]*row i over the listed rows
AVXF void q_25(float* o, int S, const float* M, const float* c, int n) {
  memset(o, 0, S * 4);
  for (int i = 0; i < n; i += 4) {
    const float* k[4];
    v8 d[4];
    for (int r = 0; r < 4; r++) {
      int j = i + r < n ? act[i + r] : 0;
      k[r] = M + j * S;
      d[r] = V(i + r < n ? c[j] : 0.f);
    }
    for (int y = 0; y < S; y += 8) {
      v8 s = la(o + y);
      for (int r = 0; r < 4; r++) s = _mm256_fmadd_ps(d[r], la(k[r] + y), s);
      sp_(o + y, s);
    }
  }
}
// o[i] = row i times h for the n listed rows
AVXF void pull(float* o, int S, const float* M, const float* h, int n) {
  if (!n) return;
  alignas(16) float z[4];
  for (int r = 0; r < 4; r++) act[n + r] = act[n - 1];
  for (int i = 0; i < n; i += 4) {
    const float* k[4];
    v8 a[4];
    for (int r = 0; r < 4; r++) k[r] = M + act[i + r] * S, a[r] = V(0);
    for (int y = 0; y < S; y += 8) {
      v8 x = la(h + y);
      for (int r = 0; r < 4; r++) a[r] = _mm256_fmadd_ps(x, la(k[r] + y), a[r]);
    }
    v8 b = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3]));
    _mm_store_ps(z, _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1)));
    for (int r = 0; r < 4; r++) o[act[i + r]] = z[r];
  }
}
// Sparse copy of the kernels behind Kp: 8 columns (d=0, forward) or rows (d=1) at once, every step holds one number and its place for each of them.
// Kept is what brings at least CUT of the best way into or out of an agent somewhere in the epoch (number times best potential). Exact kernels in the last sweep, and where they are cheaper
// o=x*y: returns the sum, m the maximum
AVXF float mul(float* o, const float* x, const float* y, int e) {
  v8 s = V(0);
  for (int i = 0; i < e; i += 8) {
    v8 t = la(x + i) * la(y + i);
    sp_(o + i, t);
    s = s + t;
  }
  return hsum(s);
}
AVXF void scl(float* o, int e, float c) {
  v8 z = V(c);
  for (int i = 0; i < e; i += 8) sp_(o + i, la(o + i) * z);
}
AVXF float vmx(const float* o, int e) {
  v8 u = la(o);
  for (int i = 0; i < e; i += 8) u = vmax(u, la(o + i));
  return hmax(u);
}
AVXF int above(const float* o, int e, float t) {
  int n = 0;
  v8 z = V(t);
  for (int i = 0; i < e; i += 8)
    for (u32 m = mk(gt(la(o + i), z)); m; m &= m - 1) act[n++] = i + __builtin_ctz(m);
  return n;
}
// node potentials at position p relative to their maximum, g=exp of them
AVXF bool msg(int p, int e) {
  v8i q = S32(p);
  v8 a = V((float)A[p]), c = V((float)P[p + 1]), m = V(-1e30f);
  float *u = uc[p], *G = g[p];
  const float* d = ac[p];
  int S = es[e];
  for (int x = 0; x < S; x += 8) {
    v8i o = (_mm256_cmpgt_epi32(lU_(cL[e] + x), q) | _mm256_cmpgt_epi32(q, lU_(cR[e] + x)));
    v8 t = _mm256_blendv_ps(la(cT[e] + x) + la(d + x) - la(cP[e] + x) * a + la(cO[e] + x) * c, V(-1e30f), c2f(o));
    sp_(u + x, t);
    m = vmax(m, t);
  }
  float mm = hmax(m);
  if (mm < -1e29f) return 0;
  m = V(mm);
  for (int x = 0; x < S; x += 8) {
    v8 t = la(u + x) - m;
    sp_(u + x, t);
    sp_(G + x, _mm256_and_ps(vexp(t), gt(t, V(-24.f))));
  }
  return 1;
}
AVXF void gWide(int p, int S) {
  for (int x = 0; x < S; x += 8) {
    v8 t = la(uc[p] + x);
    sp_(g[p] + x, _mm256_and_ps(vexp(vmax(t, V(-32.f))), gt(t, V(-1e20f))));
  }
}
float mb[MW];
// no immediate returns x->y->x for the strong pairs. Links 2i and 2i+1 are a pair. Per epoch: lN_ links, lX_, lY_: places of x and y in the epoch, lK_: number of the link, lW_: its K, lB_ / lC_: its place in the list of the epoch before / after (MC: not there, always 0)
const int MC = 2048;
float a13s_[MC + 8];
int ESP = 0, tcK_[MC + 8], nP = 0, lN_[NE];
float zz_[MW];
alignas(64) int pi_[MC + 8], pj_[MC + 8], lX_[NE][MC + 8], lY_[NE][MC + 8], lK_[NE][MC + 8], lB_[NE][MC + 8],
    lC_[NE][MC + 8];
alignas(64) float pk[MC + 8], lW_[NE][MC + 8], q_23[MW][MC + 8], G2[MW][MC + 8], co_[MC + 8], t2_[MC + 8], rS_[MW],
    cS_[MW], hS_[MW];
vector<pair<float, int>> locV2_;
bool useLoc_ = 0, keepLoc_ = 0;
AVXF void pairs2() {
  nP = 0;
  static vector<pair<float, int>> v;
  v.clear();
  if (useLoc_ && (ESP & 5))
    v = locV2_;
  else {
    for (int y = 0; y < n8; y++) cS_[y] = 1;
    for (int it = 0; it < 8; it++) {
      memset(hS_, 0, sizeof hS_);
      for (int x = 0; x < N; x++) {
        const float* k = K + x * MX;
        v8 a = V(0);
        for (int y = 0; y < n8; y += 8) a = a + la(k + y) * la(cS_ + y);
        a = V(rS_[x] = 1 / max(1e-30f, hsum(a)));
        for (int y = 0; y < n8; y += 8) sp_(hS_ + y, la(hS_ + y) + a * la(k + y));
      }
      for (int y = 0; y < N; y++) cS_[y] = 1 / max(1e-30f, hS_[y]);
    }
    for (int x = 0; x < N; x++)
      for (int y = 0; y < x; y++) {
        float q = rS_[x] * K[x * MX + y] * cS_[y] * rS_[y] * K[y * MX + x] * cS_[x];
        if (q > .0005f) v.push_back({-q, x * MX + y});
      }
  }
  int cap = (ESP & 4) && N > 200 ? 256 : MC / 2;
  if ((int)v.size() > cap) nth_element(v.begin(), v.begin() + cap, v.end()), v.resize(cap);
  for (auto& c : v)
    for (int d = 0; d < 2; d++) {
      int x = c.second / MX, y = c.second % MX;
      if (d) swap(x, y);
      pi_[nP] = x;
      pj_[nP] = y;
      pk[nP++] = K[x * MX + y];
    }
  static int q_5[NE + 1][MC + 8], w[MX + 1];
  fill(q_5[ne], q_5[ne] + nP, MC);
  for (int e = ne; e--;) {
    fill(w, w + N, -1);
    for (int j = 0; j < es[e]; j++) w[en[e][j]] = j;
    int n = 0;
    for (int k = 0; k < nP; k++) {
      int x = w[pi_[k]], y = w[pj_[k]];
      if (x < 0 || y < 0)
        q_5[e][k] = MC;
      else
        q_5[e][k] = n, lX_[e][n] = x, lY_[e][n] = y, lK_[e][n] = k, lC_[e][n] = q_5[e + 1][k], lW_[e][n++] = pk[k];
    }
    for (; n & 7; n++) lX_[e][n] = lY_[e][n] = 0, lK_[e][n] = lC_[e][n] = MC, lW_[e][n] = 0;
    lN_[e] = n;
  }
  for (int e = 0; e < ne; e++)
    for (int a = 0; a < lN_[e]; a++) lB_[e][a] = e && lK_[e][a] < MC ? q_5[e - 1][lK_[e][a]] : MC;
}
AI v8 gt_(const float* p, const int* i) { return _mm256_i32gather_ps(p, lU_(i), 4); }
int sQ[2][NE][MW / 8 + 2], kT;
bool rb_;
float CUT;
AVXF void spl(float* o, const float* h, int d, int e) {
  const int* q = sQ[d][e];
  for (int i = 0; i < es[e]; i += 8, q++) {
    v8 a = V(0);
    for (const float* p = Kp + q[0]; p < Kp + q[1]; p += 16) a = _mm256_fmadd_ps(la(p), gt_(h, (const int*)p + 8), a);
    sp_(o + i, a);
  }
}
AVXF void spb() {
  int w = (kT + 15) & ~15, *Ki = (int*)Kp;
  static u64 B8[64][64];
  v8 C = V(CUT);
  for (int e = 0; e < ne; e++) {
    int S = es[e], n = 0;
    const float* M = Kp + ko[e];
    memset(hS_, 0, S * 4);
    memset(cS_, 0, S * 4);
    for (int p = max(1, e * EL); p <= min(N, e * EL + EL - 1); p++)
      for (int y = 0; y < S; y += 8) sp_(hS_ + y, vmax(la(hS_ + y), la(g[p] + y)));
    for (int x = 0; x < S; x++) {
      v8 z = V(0), a = V(hS_[x]) * C;
      for (int y = 0; y < S; y += 8) {
        v8 v = la(M + x * S + y);
        z = vmax(z, v * la(hS_ + y));
        sp_(cS_ + y, vmax(la(cS_ + y), v * a));
      }
      rS_[x] = CUT * hmax(z);
    }
    for (int x = 0; x < S; x++) {
      v8 rx = V(rS_[x]), gx = V(hS_[x]);
      for (int y = 0; y < S; y += 8) {
        v8 v = la(M + x * S + y);
        u32 b = mk(_mm256_or_ps(gt(v * la(hS_ + y), rx), gt(v * gx, la(cS_ + y))));
        ((u8*)&B8[x / 8][y / 8])[x & 7] = b;
        n += __builtin_popcount(b);
      }
    }
    if (n > .15 * S * S || w + 16 * n + S * S / 4 > 57e3 * (N + 2)) {
      sQ[0][e][0] = -1;
      continue;
    }
    for (int d = 0; d < 2; d++)
      for (int i = 0; i <= S; i += 8) {
        sQ[d][e][i / 8] = w;
        int k[8] = {}, m = 0;
        if (i == S) break;
        for (int j = 0; j < S; j += 8)
          for (u64 b = d ? B8[i / 8][j / 8] : B8[j / 8][i / 8]; b; b &= b - 1) {
            int q = __builtin_ctzll(b), x = q / 8, y = q & 7, r = d ? x : y, t = w + k[r]++ * 16 + r;
            m = max(m, k[r]);
            Kp[t] = M[((d ? i : j) + x) * S + (d ? j : i) + y];
            Ki[t + 8] = j + (d ? y : x);
          }
        for (int r = 0; r < 8; r++)
          while (k[r] < m) {
            int t = w + k[r]++ * 16 + r;
            Kp[t] = Ki[t + 8] = 0;
          }
        w += 16 * m;
      }
  }
}
AI v8 sw_(const float* p) { return _mm256_permute_ps(la(p), 0xB1); }  // every link gets the value of its reverse
inline void sub2(float* t, const int* y, int n) {
  for (int k = 0; k < n; k++) t[y[k]] = max(0.f, t[y[k]] - co_[k]);
}
AVXF void fwd2(int p, const float* c, int e) {
  const float* o = q_23[p - 1];
  if (p == e * EL) gath(t2_, o, lB_[e], lN_[e]), o = t2_;
  for (int k = 0; k < lN_[e]; k += 8) {
    v8 w = la(lW_[e] + k), r = sw_(o + k), a = gt_(c, lX_[e] + k);
    sp_(co_ + k, w * vmin(r, a));
    sp_(q_23[p] + k, w * gt_(g[p], lY_[e] + k) * vmax(V(0), a - r));
  }
  sub2(f[p], lY_[e], lN_[e]);
}
AVXF void bwd2(int p, float* o, int e, float* q) {
  for (int k = 0; k < lN_[e]; k += 8) {
    v8 w = la(lW_[e] + k) * gt_(g[p + 1], lY_[e] + k), r = sw_(G2[p + 1] + k), a = gt_(b[p + 1], lY_[e] + k);
    sp_(co_ + k, w * vmin(r, a));
    sp_(q + k, w * vmax(V(0), a - r));
  }
  sub2(o, lX_[e], lN_[e]);
}
AVXF float marg2(int p, int e) {
  v8 s = V(0);
  for (int k = 0; k < lN_[e]; k += 8) {
    v8 x = la(q_23[p] + k) * sw_(G2[p] + k);
    s = s + x;
    sp_(co_ + k, x);
  }
  sub2(mc[p], lY_[e], lN_[e]);
  return hsum(s);
}
// longer memory of the walk
int CM = 0, wl_[NE][MX + 1];
vector<pair<int, float>> cw_[NE];
#ifdef LOCAL
double tc_ = 0, ts_ = 0;
int nc_ = 0, ns_ = 0;
#endif

AVXF void measureLoc2() {
  locV2_.clear();
  for (int e = 0; e < ne; e++) {
    fill(wl_[e], wl_[e] + N + 1, -1);
    for (int j = 0; j < es[e]; j++)
      if (en[e][j] < N) wl_[e][en[e][j]] = j;
  }
  if (ESP & 4) {
    memset(LK, 0, sizeof LK);
    static pair<float, int> bx[MX], by[MX];
    auto top = [](pair<float, int>* a, int& n) {
      if (n > 48) nth_element(a, a + 48, a + n), n = 48;
    };
    for (int p = 1; p <= N - 2; p++) {
      float sc = zz_[p] > 0 && mb[p] > 0 && mb[p + 1] > 0 ? (float)(1. / ((double)zz_[p] * mb[p] * mb[p + 1])) : 0;
      if (!(sc > 0)) continue;
      int e0 = p / EL, e1 = (p + 1) / EL, e2 = (p + 2) / EL, nx = 0, ny = 0;
      for (int j = 0; j < es[e0]; j++)
        if (mc[p][j] > 2e-4f) {
          int x = en[e0][j], i2 = wl_[e2][x];
          if (x < N && i2 >= 0 && mc[p + 2][i2] > 2e-4f)
            bx[nx++] = {-mc[p][j] * mc[p + 2][i2], x}, rS_[x] = f[p][j] * g[p + 2][i2] * b[p + 2][i2] * sc;
        }
      for (int j = 0; j < es[e1]; j++)
        if (mc[p + 1][j] > 2e-4f) {
          int y = en[e1][j];
          if (y < N) by[ny++] = {-mc[p + 1][j], y}, cS_[y] = g[p + 1][j];
        }
      top(bx, nx);
      top(by, ny);
      for (int i = 0; i < nx; i++) {
        int x = bx[i].second;
        float wx = rS_[x], *r = LK + x * MX;
        for (int j = 0; j < ny; j++) {
          int y = by[j].second;
          r[y] += wx * cS_[y];
        }
      }
    }
    for (int u = 1; u < N; u++)
      for (int v = 0; v < u; v++) {
        float q = (LK[u * MX + v] + LK[v * MX + u]) * K[u * MX + v] * K[v * MX + u];
        if (q > .0005f) locV2_.push_back({-q, u * MX + v});
      }
    return;
  }
  static vector<pair<int, int>> q_cd;
  q_cd.clear();
  for (int x = 0; x < N; x++) {
    const float* kx = K + x * MX;
    for (int y = 0; y < x; y++) {
      if (Lw[x] > Rw[y] + 1 || Lw[y] > Rw[x] + 1) continue;
      if (kx[y] * K[y * MX + x] > 1e-11f) q_cd.push_back({x, y});
    }
  }
  int nc = (int)q_cd.size();
  if (!nc) return;
  static float scP[MW];
  for (int p = 1; p <= N - 2; p++) {
    int e0 = p / EL;
    double Z = 0;
    for (int j = 0; j < es[e0]; j++) Z += f[p][j] * b[p][j];
    scP[p] = (Z > 0 && mb[p] > 0 && mb[p + 1] > 0) ? (float)(1. / (Z * mb[p] * mb[p + 1])) : 0.f;
  }
  for (int ci = 0; ci < nc; ci++) {
    if (nc > 20000 && !(ci & 1023) && now() > 4.25) break;
    int x = q_cd[ci].first, y = q_cd[ci].second;
    float kk = K[x * MX + y] * K[y * MX + x];
    int pLo = max(1, min(Lw[x], Lw[y])), pHi = min(N - 2, max(Rw[x], Rw[y]));
    float acc = 0.f;
    for (int p = pLo; p <= pHi; p++) {
      int e0 = p / EL, e1 = (p + 1) / EL, e2 = (p + 2) / EL;
      int ix0 = wl_[e0][x], iy1 = wl_[e1][y], ix2 = wl_[e2][x];
      if (ix0 >= 0 && iy1 >= 0 && ix2 >= 0) acc += f[p][ix0] * g[p + 1][iy1] * g[p + 2][ix2] * b[p + 2][ix2] * scP[p];
      int iy0 = wl_[e0][y], ix1 = wl_[e1][x], iy2 = wl_[e2][y];
      if (iy0 >= 0 && ix1 >= 0 && iy2 >= 0) acc += f[p][iy0] * g[p + 1][ix1] * g[p + 2][iy2] * b[p + 2][iy2] * scP[p];
    }
    acc *= kk;
    if (acc > .0005f) locV2_.push_back({-acc, x * MX + y});
  }
}
bool sweep(bool q_48) {
  float iT = (float)(1 / T), m, z;
  for (int x = 0; x < N; x++) q_33[x] = (float)(lamb[x] * iT);
  for (int e = 0; e < ne; e++) {
    gath(cT[e], q_33, en[e], es[e]);
    for (int p = max(1, e * EL); p <= min(N, e * EL + EL - 1); p++)
      if (!msg(p, e)) return 0;
  }
  if (!q_48 && rb_ && (ESP & 1)) spb(), rb_ = 0;
  for (int e = 0; e < ne; e++) {
    int S = es[e];
    const float* M = Kp + ko[e];
    for (int p = max(1, e * EL); p <= min(N, e * EL + EL - 1); p++) {
      if (p == 1) {
        z = 0;
        for (int x = 0; x < S; x++) z += f[1][x] = g[1][x];
        if (!(z > 0)) return 0;
        scl(f[1], S, 1 / z);
        memset(q_23[1], 0, nP * 4 + 32);
        continue;
      }
      const float* c = f[p - 1];
      if (p == e * EL) {
        f[p - 1][es[e - 1]] = 0;
        gath(tv, c, em[e], S);
        c = tv;
      }
      auto fw = [&](bool s) {
        if (s && sQ[0][e][0] >= 0)
          spl(f[p], c, 0, e);
        else
          q_25(f[p], S, M, c, above(c, S, 1e-7f));
        if (nP) fwd2(p, c, e);
        z = mul(f[p], f[p], g[p], S);
      };
      fw(!q_48 && (ESP & 1));
      if (!(z > 1e-30f)) gWide(p, S), fw(0);
      if (!(z > 0)) return 0;
      scl(f[p], S, 1 / z);
      if (nP) scl(q_23[p], lN_[e], 1 / z);
    }
  }
  alignas(64) static float h[MW];
  int e = N / EL;
  for (int x = 0; x < es[e]; x++) b[N][x] = 1;
  memset(G2[N], 0, nP * 4 + 32);
  for (int p = N - 1; p >= 1; p--) {
    int S = es[e];
    mul(h, g[p + 1], b[p + 1], S);
    bool q_6 = p / EL == e;
    float* o = q_6 ? b[p] : tv;
    auto bw = [&](bool s) {
      if (s && sQ[0][e][0] >= 0)
        spl(o, h, 1, e);
      else {
        int n = S;
        if (q_6 && !q_48)
          memset(o, 0, S * 4), n = above(g[p], S, 0);
        else
          for (int j = 0; j < S; j++) act[j] = j;
        pull(o, S, Kp + ko[e], h, n);
      }
      if (nP) bwd2(p, o, e, q_6 ? G2[p] : t2_);
      m = vmx(o, S);
    };
    bw(!q_48 && (ESP & 1));
    if (!(m > 1e-30f)) bw(0);
    if (!(m > 0)) return 0;
    scl(o, S, 1 / m);
    mb[p] = m;
    if (nP) {
      scl(q_6 ? G2[p] : t2_, lN_[e], 1 / m);
      if (!q_6) gath(G2[p], t2_, lC_[e - 1], lN_[e - 1]);
    }
    if (o == tv) {
      memset(b[p], 0, es[e - 1] * 4 + 4);
      for (int j = 0; j < S; j++)
        if (em[e][j] < es[e - 1]) b[p][em[e][j]] = tv[j];
      e--;
    }
  }
  for (int e = 0; e < ne; e++)
    for (int p = max(1, e * EL); p <= min(N, e * EL + EL - 1); p++) {
      z = mul(mc[p], f[p], b[p], es[e]);
      if (nP) z -= marg2(p, e);
      if (!(z > 0)) return 0;
      zz_[p] = z;
      scl(mc[p], es[e], 1 / z);
    }
  return 1;
}
void setRef(const int* r, int H) {
  static double a[MX + 3], c[MX + 3];
  a[1] = c[1] = 0;
  for (int p = 1; p <= N; p++) a[p + 1] = a[p] + Ov[r[p]], c[p + 1] = c[p] + Pv[r[p]];
  for (int p = 1; p <= N + 1; p++) {
    int k = min(H, min(p - 1, N + 1 - p));
    double s = 0, t = 0;
    for (int d = -k; d <= k; d++) s += a[p + d], t += c[p + d];
    A[p] = s / (2 * k + 1);
    P[p] = t / (2 * k + 1);
  }
}
void initPL() {
  for (int e = 0; e < NE; e++) cw_[e].clear();
  if (!Kp) Kp = (float*)_mm_malloc(max<size_t>(sizeof(float) * NE * 504 * 504, 3ULL * (N + 2) * BX), 64);
  static int iv[MX];
  for (int i = 0; i < N; i++) iv[perm_[i]] = i;
  n8 = (N + 7) & ~7;
  ne = N / EL + 1;
  Lw[N] = Rw[N] = 0;
  nA = 0;
  for (int u = 0; u < N; u++)
    for (int v : suc0[u])
      if (rw0[u] >= lw0[v] && nA < MA) au[nA] = iv[u], av[nA++] = iv[v];
  static float sp_[2 * MX + 4];
  for (int d = 0; d < 2 * N + 4; d++) sp_[d] = -log1pf(expf(min(60.f, (d - N - 0.5f) / 15)));  // softplus by distance
  for (int x = 0; x < N; x++)
    memset(adT[x], 0, sizeof adT[x]), lamb[x] = (Pv[x] * A[x + 1] - Ov[x] * P[x + 2]) * ic, stp[x] = .6, pv[x] = 0;
  for (int a = 0; a < nA; a++) {
    int u = au[a], v = av[a];
    for (int q = Lw[v] & ~7; q <= (Rw[v] | 7); q++) adT[v][q] += LV[a][q] = sp_[clamp(u - q + N, 0, 2 * N + 1) + 2];
    for (int q = Lw[u] & ~7; q <= (Rw[u] | 7); q++) adT[u][q] += LU[a][q] = sp_[clamp(q - v + N, 0, 2 * N + 1)];
    lamb[u] -= 10 / refQG * sp_[u + 1 - v + N];
    lamb[v] -= 10 / refQG * sp_[u - v + 1 + N];
  }
}
// one damped update of all arc messages
AVXF void arcs() {
  alignas(32) static float tU[MW], tV[MW];
  for (int x = 0; x < N; x++) memset(muT[x] + (Lw[x] & ~7), 0, ((Rw[x] | 7) + 1 - (Lw[x] & ~7)) * 4);
  toNode(mc, muT);
  for (int x = 0; x < N; x++) memset(adT[x] + (Lw[x] & ~7), 0, ((Rw[x] | 7) + 1 - (Lw[x] & ~7)) * 4);
  for (int a = 0; a < nA; a++) {
    int u = au[a], v = av[a], a0 = Lw[u] & ~7, q_19 = Rw[u], b0 = Lw[v] & ~7, b1 = Rw[v];
    float *U = LU[a], *Z = LV[a];
    const float *mU = muT[u], *mV = muT[v];
    v8 c = V(0), d = V(0);
    for (int q = a0; q <= b1; q += 8) {
      if (q <= q_19)
        sp_(tU + q, psum(vexp(V(0) - q_1(U + q)) * q_1(mU + q), c));
      else
        sp_(tU + q, c);
    }
    for (int q = b1 & ~7; q >= a0; q -= 8) {
      if (q >= b0)
        sp_(tV + q, rv(psum(rv(vexp(V(0) - q_1(Z + q)) * q_1(mV + q)), d)));
      else
        sp_(tV + q, d);
    }
    c = V(1) / vmax(c, V(1e-30f));
    d = V(1) / vmax(d, V(1e-30f));
    float *x = adT[u], *y = adT[v];
    for (int q = b0; q <= b1; q += 8) {
      v8 o = q_1(Z + q);
      o = o + V(.15f) * (vlog(vmax(la(tU + q) * c, V(1e-33f))) - o);
      st(Z + q, o);
      st(y + q, q_1(y + q) + o);
    }
    for (int q = a0; q <= q_19; q += 8) {
      v8 o = q_1(U + q);
      o = o + V(.15f) * (vlog(vmax(la(tV + q) * d, V(1e-33f))) - o);
      st(U + q, o);
      st(x + q, q_1(x + q) + o);
    }
  }
  toPos(adT, ac);
}
// nodes of each epoch: those within e^-30 of the best one at some position of it (or the one before it), at the current prices
u64 eb[MX];
AVXF void support() {
  alignas(32) static float Af[MW], Pf[MW], mm[MW], io[MW];
  for (int q = 0; q < MW; q++) mm[q] = -1e30f, io[q] = q;
  for (int p = 1; p <= N; p++) Af[p] = (float)A[p], Pf[p] = (float)P[p + 1];
  for (int r = 0; r < 2; r++)
    for (int x = 0; x < N; x++) {
      v8 l = V(q_33[x]), a = V(pn[x]), c = V(q_29[x]), lo = V(Lw[x] - .5f), hi = V(Rw[x] + .5f);
      u64 z = 0;
      for (int q = Lw[x] & ~7; q <= Rw[x]; q += 8) {
        v8 i = la(io + q), t = l + q_1(adT[x] + q) - a * la(Af + q) + c * la(Pf + q);
        t = _mm256_blendv_ps(V(-1e30f), t, _mm256_and_ps(gt(i, lo), gt(hi, i)));
        if (!r)
          sp_(mm + q, vmax(la(mm + q), t));
        else if (u32 k = mk(gt(t - la(mm + q), V(-30.f)))) {
          z |= 1ULL << (q / EL);
          if ((k >> 7) && (q + 8) % EL == 0) z |= 1ULL << (q / EL + 1);
        }
      }
      eb[x] = z;
    }
}
void epochs() {
  support();
  int q_5 = 0;
  for (int e = 0; e < ne; e++) {
    int n = 0, *s = en[e];
    for (int x = 0; x < N; x++)
      if (eb[x] >> e & 1) s[n++] = x;
    int S = es[e] = max(8, (n + 7) & ~7);
    for (int j = n; j < S; j++) s[j] = N;
    for (int j = 0; j < S; j++) cL[e][j] = Lw[s[j]], cR[e][j] = Rw[s[j]];
    bool q_24 = 0;
    if (e) {
      static int wh[MX + 1];
      fill(wh, wh + N + 1, es[e - 1]);
      for (int j = 0; j < es[e - 1]; j++)
        if (en[e - 1][j] < N) wh[en[e - 1][j]] = j;
      for (int j = 0; j < S; j++) em[e][j] = wh[s[j]];
      q_24 = CM < 2 && S == es[e - 1] && !memcmp(s, en[e - 1], S * 4);
    }
    ko[e] = q_24 ? ko[e - 1] : q_5;
    if (!q_24) q_5 += S * S;
    gath(cP[e], pn, s, S);
    gath(cO[e], q_29, s, S);
  }
  kT = q_5;
  toPos(adT, ac);
}
AVXF void kern(float wm, float iT) {
  v8 m = V(wm), t = V(iT);
  for (int x = 0; x < N; x++) {
    for (int y = 0; y < n8; y += 8) sp_(K + x * MX + y, vexp((la(W + x * MX + y) - m) * t));
    K[x * MX + x] = 0;
    if (ESP && N > 200) {
      int ox = perm_[x];
      for (int y = 0; y < N; y++)
        if (imp0[ox][perm_[y]]) K[x * MX + y] = 0;
    }
    for (int y = N; y < n8 + 1; y++) K[x * MX + y] = 0;
  }
  memset(K + N * MX, 0, MX * 4);
  for (int e = 0; e < ne; e++)
    if (!e || ko[e] != ko[e - 1])
      for (int i = 0; i < es[e]; i++) gath(Kp + ko[e] + i * es[e], K + en[e][i] * MX, en[e], es[e]);
}
// new kernels: arc x->y times the chance that y was not among the CM agents before x (with TC the step just before is exact already)
AVXF void clo(bool again) {
  alignas(64) static float Pm[504 * 504], Qm[504 * 504], Om[504 * 504], Hm[504 * 504], Mo[504 * 504], cs_[MW];
  for (int e = 0; e < ne; e++) {
    int S = es[e], lo = max(1, e * EL), hi = min(N, e * EL + EL - 1), t = (lo + hi + 1) / 2, B = S * S * 4;
    if (hi <= lo) continue;
    float* M = Kp + ko[e];
    const float* c = f[t - 1];
    for (int z = 0; z < S; z++)
      for (int x = 0; x < S; x += 8) sp_(Pm + z * S + x, V(c[z]) * la(M + z * S + x));
    if (nP)
      for (int a = 0; a < lN_[e]; a++) {
        float& r = Pm[lX_[e][a] * S + lY_[e][a]];
        r = max(0.f, r - lW_[e][a] * min(q_23[t - 1][a ^ 1], c[lX_[e][a]]));
      }
    memset(cs_, 0, S * 4);
    for (int z = 0; z < S; z++)
      for (int x = 0; x < S; x += 8) sp_(cs_ + x, la(cs_ + x) + la(Pm + z * S + x));
    for (int x = 0; x < S; x += 8) sp_(cs_ + x, V(1) / vmax(la(cs_ + x), V(1e-30f)));
    for (int z = 0; z < S; z++)
      for (int x = 0; x < S; x += 8) sp_(Pm + z * S + x, la(cs_ + x) * la(Pm + z * S + x));
    memcpy(Qm, Pm, B);
    memcpy(Hm, Pm, B);
    if (nP)
      for (int a = 0; a < lN_[e]; a++)
        Hm[lY_[e][a] * S + lX_[e][a]] = 0;  // the step just before: exact for the strong pairs
    for (int j = 0; j < CM - 1; j++) {
      for (int y = 0; y < S; y++) {
        q_25(Om + y * S, S, Pm, Qm + y * S, above(Qm + y * S, S, .005f));
        for (int x = 0; x < S; x += 8) sp_(Hm + y * S + x, la(Hm + y * S + x) + la(Om + y * S + x));
      }
      memcpy(Qm, Om, B);
    }
    memcpy(Mo, M, B);
    auto& cw = cw_[e];
    cw.clear();
    for (int i = 0; i < S; i++) gath(M + i * S, K + en[e][i] * MX, en[e], S);
    for (int y = 0; y < S; y++)
      for (int x = 0; x < S; x += 8)
        for (u32 m = mk(gt(la(Hm + y * S + x), V(.003f))); m; m &= m - 1) {
          int i = x + __builtin_ctz(m);
          float k0 = M[i * S + y], w = max(.02f, 1 - Hm[y * S + i]);
          float v = again ? .5f * (k0 * w + Mo[i * S + y]) : k0 * w;
          M[i * S + y] = v;
          if (v < .99f * k0 && en[e][i] < N && en[e][y] < N)
            cw.push_back({perm_[en[e][i]] * MX + perm_[en[e][y]], v / k0});
        }
    if (nP)
      for (int a = 0; a < lN_[e]; a++)
        if (lK_[e][a] < MC) lW_[e][a] = M[lX_[e][a] * S + lY_[e][a]];
  }
}
// rows over all nodes for the beam: marginals, and potentials in the whole windows
AVXF void full() {
  for (int x = 0; x < N; x++) memset(muT[x], 0, sizeof muT[x]);
  toNode(mc, muT);
  for (int p = 0; p < N + 8; p++) memset(q_38[p], 0, n8 * 4);
  for (int x = 0; x < n8; x += 8)
    for (int q = 0; q <= N; q += 8) {
      const float* s[8];
      float* d[8];
      for (int k = 0; k < 8; k++) s[k] = adT[x + k] + q, d[k] = q_38[q + k] + x;
      t8(s, d);
      for (int k = 0; k < 8; k++) s[k] = muT[x + k] + q, d[k] = mu[q + k] + x;
      t8(s, d);
    }
  for (int p = 1; p <= N; p++) {
    v8i q = S32(p);
    v8 a = V((float)A[p]), c = V((float)P[p + 1]), m = V(-1e30f);
    float* u = q_38[p];
    for (int x = 0; x < n8; x += 8) {
      v8i o = (_mm256_cmpgt_epi32(lU_(Lw + x), q) | _mm256_cmpgt_epi32(q, lU_(Rw + x)));
      v8 t = _mm256_blendv_ps(q_1(q_33 + x) + la(u + x) - q_1(pn + x) * a + q_1(q_29 + x) * c, V(-1e30f), c2f(o));
      sp_(u + x, t);
      m = vmax(m, t);
    }
    m = V(hmax(m));
    for (int x = 0; x < n8; x += 8) sp_(u + x, la(u + x) - m);
  }
}
// mean gain of nw random walks drawn from the pricing solution
AVXF double walkG() {
  alignas(32) static float z[MW];
  double s = 0;
  for (int r = 0; r < 24; r++) {
    int x = 0, q_57 = -1;
    for (int p = 1; p <= N; p++) {
      int e = p / EL, n = es[e], j = 0;
      const int* d = en[e];
      v8 c = V(0);
      for (int i = 0; i < n; i += 8) {
        v8 w = p == 1 ? la(mc[1] + i) : _mm256_i32gather_ps(K + x * MX, lU_(d + i), 4) * la(g[p] + i) * la(b[p] + i),
           y = psum(w, c) + w;
        sp_(z + i, y);
      }
      int y = 0, tr = 0;
      do {
        j = 0;
        float u = _mm256_cvtss_f32(c) * (float)(rnd32() / 4294967296.0);
        while (j < n - 1 && !(z[j] > u)) j++;
        while (j && d[j] >= N) j--;
        y = d[j];
      } while (p > 2 && y == q_57 && tr++ < 30);
      q_57 = p > 1 ? x : -1;
      if (p > 1) s += S0[perm_[x] * MX + perm_[y]];
      x = y;
    }
  }
  return s / 24;
}
// refQG such that a solution found with it has Q+G=refQG: secant steps on the gain of the pricing solution (k=0) or of the best beam path (k=1). gU: last ln(refQG), gF: its error, gS: slope of the error
double gU[2], gF[2], gS[2];
int gN[2];
double fixG(int k, double G) {
  double u = log(refQG), e = log(max(1e-9, Qsum + G)) - u;
  if (!gN[k]++)
    gS[k] = k && gS[0] < -1.4 ? 2.5 * gS[0] : -1;
  else if (fabs(u - gU[k]) > .01 * (k + 1))
    gS[k] = clamp((e - gF[k]) / (u - gU[k]), -30.0, -1.0);
#ifdef LOCAL
  if (getenv("DBG"))
    fprintf(stderr, "\n   %s refQG/N %.3f G/N %.2f error %+.4f slope %.2f", k ? "paths" : "walks", refQG / N, G / N, e,
            gS[k]);
#endif
  gU[k] = u;
  gF[k] = e;
  double d = clamp(-e / gS[k], -.7, .7);
  if (!k && gN[0] == 1 && fabs(d) < .03) d = d < 0 ? -.03 : .03;
  return exp(u + d);
}
// Pairs x->y with arc probability > PAM: joint chance of being placed against the product of the single chances.
// Value of a pair = al (x placed) + be (y placed) + ga (both), up to a constant; 0 if the arc would leave the agent placed last.
const int MP = 2048;
int nPs = 0;
float PAM = 0.0953f;
int pN, pI[MP + 8], pJ[MP + 8];
alignas(64) float sO[MX];
alignas(64) float aPr[MP + 8], pR[MW][MP + 8], pU[MW][MP + 8];
alignas(64) float LKT[MX * MX], LG[4][MX * MX], WX[MX * MX];
float cw[28];
float ca_[MC + 8], ct_[MC + 8];
int pc_[MP + 8];
void arcC(int q, const float* u, const float* h, float z) {
  int e = (q + 1) / EL;
  memset(ct_, 0, nP * 4);
  for (int a = 0; a < lN_[e]; a++) {
    int k = lK_[e][a], r = a ^ 1;
    if (k < MC)
      ct_[k] = lW_[e][a] * max(0.f, u[pi_[k]] - q_23[q][(q + 1) % EL ? r : lB_[e][r]]) *
               max(0.f, h[pj_[k]] - z * g[q + 1][lY_[e][a]] * G2[q + 1][r]);
  }
}
AVXF void pairInit() {
  alignas(64) static float AR[MX * MX], AT[MX * MX], h[MX], u[MX];
  static float pe_[MP + 8];
  bool cm = CM > 1;
  if (cm) memset(AT, 0, sizeof AT);
  memset(AR, 0, sizeof AR);
  pN = 0;
  auto rows = [&](int q) {
    memset(h, 0, sizeof h);
    memset(u, 0, sizeof u);
    double Z = 0;
    int e = q / EL;
    for (int j = 0; j < es[e]; j++) u[en[e][j]] = f[q][j], Z += f[q][j] * b[q][j];
    if (nP) Z = zz_[q];
    float z = (float)(1 / (Z * mb[q]));
    e = (q + 1) / EL;
    for (int j = 0; j < es[e]; j++) h[en[e][j]] = g[q + 1][j] * b[q + 1][j] * z;
    h[N] = u[N] = 0;
    if (nP) arcC(q, u, h, z);
  };
  memset(ca_, 0, sizeof ca_);
  for (int q = 1; q <= N - 1; q++) {
    rows(q);
    for (int k = 0; k < nP; k++) ca_[k] += ct_[k];
    for (int x = 0; x < N; x++)
      if (u[x] > 1e-5f) {
        v8 v = V(u[x]);
        float* o = AR + x * MX;
        for (int y = 0; y < n8; y += 8) sp_(o + y, _mm256_fmadd_ps(v, la(h + y), la(o + y)));
      }
    if (cm && (q == N - 1 || (q + 2) % EL == 0)) {
      int e = (q + 1) / EL, S = es[e], *d = en[e];
      const float* M = Kp + ko[e];
      for (int i = 0; i < S; i++)
        if (d[i] < N)
          for (int j = 0; j < S; j++)
            if (d[j] < N) AT[d[i] * MX + d[j]] += AR[d[i] * MX + d[j]] * M[i * S + j];
      memset(AR, 0, sizeof AR);
    }
  }
  for (int k = 0; k < nP; k++) {
    if (cm)
      AT[pi_[k] * MX + pj_[k]] = ca_[k];
    else
      AR[pi_[k] * MX + pj_[k]] = ca_[k] / pk[k];
  }
  for (int x = 0; x < N; x++)
    for (int y = 0; y < N; y++) {
      float t = cm ? AT[x * MX + y] : AR[x * MX + y] * K[x * MX + y];
      LK[x * MX + y] = t;
      if (x != y && t > PAM && pN < MP) pI[pN] = x, pJ[pN] = y, aPr[pN++] = t;
    }
  nPs = 0;
  for (int k = 0; k < pN; k++) nPs += aPr[k] > .25f;
  for (int k = pN; k & 7; k++) pI[k] = pJ[k] = aPr[k] = 0;
  memset(pU[N], 0, sizeof pU[N]);
  memset(pU[N + 1], 0, sizeof pU[N]);
  memset(pR[N], 0, sizeof pR[N]);
  static short ix[MX * MX];
  if (nP) {
    for (int k = 0; k < nP; k++) ix[pi_[k] * MX + pj_[k]] = k + 1;
    for (int k = 0; k < pN; k++) pc_[k] = ix[pI[k] * MX + pJ[k]] - 1;
    for (int k = 0; k < nP; k++) ix[pi_[k] * MX + pj_[k]] = 0;
  } else
    for (int k = 0; k < pN; k++) pc_[k] = -1;
  for (int k = 0; k < nP; k++) tcK_[k] = -1;
  if (ESP && N > 200) {
    for (int k = 0; k < pN; k++) ix[pI[k] * MX + pJ[k]] = k + 1;
    for (int k = 0; k < nP; k++) tcK_[k] = ix[pj_[k] * MX + pi_[k]] - 1;
    for (int k = 0; k < pN; k++) ix[pI[k] * MX + pJ[k]] = 0;
  }
  for (int q = N - 1; q >= 1; q--) {
    rows(q);
    if (cm && (q == N - 1 || (q + 2) % EL == 0)) {
      int e = (q + 1) / EL;
      for (int k = 0; k < pN; k++) {
        int i = wl_[e][pI[k]], j = wl_[e][pJ[k]];
        pe_[k] = i < 0 || j < 0 ? 0 : Kp[ko[e] + i * es[e] + j];
      }
    }
    for (int k = 0; k < pN; k++) {
      float t = pc_[k] >= 0 ? ct_[pc_[k]] : u[pI[k]] * (cm ? pe_[k] : K[pI[k] * MX + pJ[k]]) * h[pJ[k]];
      pR[q][k] = t;
      pU[q][k] = pU[q + 1][k] + t;
    }
  }
}
double rmsv;  // how far the expected visits are from 1 (rms of the log)
double tl;
bool tOut_ = 0;

bool stage(double tau, int q_27, bool q_4, double tend) {
  tl = tau;
  bool cw = CM > 1 && !cw_[1].empty(), k6 = (ESP & 2) && one0;
  if (k6) q_27 = !q_4 ? 1 : q_27 == 30 ? cw ? 24 : 26 : q_27;
  if (CM > 1 && q_4 && !cw) q_27 += 10;
  T = tau / refQG;
  float wm = -1e30f, iT = (float)(1 / T);
  for (int x = 0; x < N; x++)
    wm = max(wm, vmx(W + x * MX, n8)), q_33[x] = (float)(lamb[x] * iT), pn[x] = (float)(Pv[x] * ic * iT),
    q_29[x] = (float)(Ov[x] * ic * iT);
  epochs();
  kern(wm, iT);
  if (((ESP & 1) || ((ESP & 4) && q_4)) && N > 200) {
    if (keepLoc_ && !locV2_.empty()) {
      useLoc_ = 1;
      pairs2();
    } else {
      useLoc_ = 0;
      nP = 0;
    }
  } else {
    useLoc_ = 0;
    pairs2();
  }
  if (CM > 1)
    for (int e = 0; e < ne; e++) {
      fill(wl_[e], wl_[e] + N + 1, -1);
      for (int j = 0; j < es[e]; j++)
        if (en[e][j] < N) wl_[e][en[e][j]] = j;
    }
  if (cw) {
    static int iv[MX];
    for (int i = 0; i < N; i++) iv[perm_[i]] = i;
    for (int e = 0; e < ne; e++) {
      int S = es[e];
      float* M = Kp + ko[e];
      for (auto& c : cw_[e]) {
        int i = wl_[e][iv[c.first / MX]], j = wl_[e][iv[c.first % MX]];
        if (i >= 0 && j >= 0) M[i * S + j] *= c.second;
      }
      if (nP)
        for (int a = 0; a < lN_[e]; a++)
          if (lK_[e][a] < MC) lW_[e][a] = M[lX_[e][a] * S + lY_[e][a]];
    }
  }
  static double pLb[MX], vel[MX];
  fill(vel, vel + N, 0.);
  double ks = k6 || (ESP & 1), gd = ks ? .8 : .6;
  bool hadOk = 0, q_0 = 1;
  for (int it = 0; it < q_27; it++) {
    const double time_ = now();
    if (time_ > 4.45 || (time_ > 4.25 && time_ > tend)) {
      tOut_ = 1;
      return 0;
    }
    bool late = time_ > tend, end = q_4 && (late || it == q_27 - 1 || ((ESP & 1) && it > 6 && rmsv < .02));
    rb_ |= !(it % 10);
    CUT = q_4 ? 3e-3f : 1e-2f;
    if (!sweep(end)) {
      if (!hadOk) return 0;
      memcpy(lamb, pLb, sizeof(double) * N);
      q_0 = sweep(1);
      break;
    }
    hadOk = 1;
    if (end || late) break;
    memcpy(pLb, lamb, sizeof(double) * N);
    if ((ESP & 1) && N > 200 && q_4 && !useLoc_) {
      measureLoc2();
      useLoc_ = 1;
      pairs2();
      continue;
    }
    static double vis[MX];
    for (int x = 0; x < N; x++) vis[x] = 0;
    for (int e = 0; e < ne; e++) {
      memset(tv, 0, es[e] * 4);
      for (int p = max(1, e * EL); p <= min(N, e * EL + EL - 1); p++)
        for (int j = 0; j < es[e]; j++) tv[j] += mc[p][j];
      for (int j = 0; j < es[e]; j++)
        if (en[e][j] < N) vis[en[e][j]] += tv[j];
    }
    rmsv = 0;
    for (int x = 0; x < N; x++) {
      double lv = log(min(4.0, max(.25, vis[x])));
      rmsv += lv * lv;
      stp[x] = lv * pv[x] < 0 ? max(.004, stp[x] * gd) : (lv * pv[x] > 0 ? min(.6, stp[x] * 1.08) : stp[x]);
      pv[x] = lv;
      lamb[x] += vel[x] = ks * .5 * vel[x] - stp[x] * T * lv;
    }
    rmsv = sqrt(rmsv / N);
    if (nA) arcs();
    if ((ESP & 4) && N > 200 && q_4 && !useLoc_ && it == 0) {
      measureLoc2();
      useLoc_ = 1;
      pairs2();
    }
    if (CM > 1 && q_4 && (it == (k6 ? 2 - cw : 4) || (it == (k6 ? 5 : 9) && !cw)) && it < q_27 - 4) {
#ifdef LOCAL
      double t0 = now();
      clo(cw || it > 4);
      rb_ = 1;
      tc_ += now() - t0;
      nc_++;
#else
      clo(cw || it > 4);
      rb_ = 1;
#endif
      for (int x = 0; x < N; x++) stp[x] = .3, pv[x] = vel[x] = 0;
    }
  }
  if (q_0 && q_4) full(), pairInit();
  return q_0;
}
// Beam over the priced order. States of a layer are grouped by their last agent; a group shares one short candidate list, cut with the best state of the group. The sets hold slots (256 bits).
// 32 states at a time: candidate scores in 8 bits (unit u_, about 1% of the cut distance), drift of the look-ahead in 8 bits (unit T/8), values of the states in 16 bits (unit T/256).
const int BC = BM * 5 / 2 + 20000;  // BC: room for candidates
struct alignas(32) VS {
  u64 w[4];
};
struct XS {
  short q_9, acc;
  u32 hl;
};  // hl: hash << 9 | last agent
VS V1[BX], V2[BX], ga[MX + 1];
XS X1[BX], X2[BX];
short WI[MX][MX + 8];
u8* pa;
short lyA[MX + 1][MX + 1];
int lyS[MX + 1][MX + 1], lyN[MX + 1];  // parents; agents, first states and number of the groups of each layer
u32 li_[BC + 64], o2_[BC + BX + 64], ch[2048 + 32], zb[MX], ht[1 << 18];
XS cz[BX + 32];
int bn[32], cy[MX + 1];
alignas(32) u16 cnt[16384];
alignas(32) u16 cnt2[16384];
u32 ps2[16384],
    c3_[16384];  // cnt: candidates by agent and class (in two halves) // candidates by score class; by agent
alignas(64) float lA[MX + 8][MA], lT[MA][MW], lZ[MA], Rv[MX], dO[MX], dP[MX], sw[MX], un[MX], rf[MX], cg[MW], q_39[MW];
int nm, mn[MX], sl_[MX + 1], ys_[256];
bool sd_[MX + 1];
const VS* q_22;
const XS* cx;
const float *WM, *cD;
const int *dH, *dA;
// log of the chance that a node comes later (rev: earlier) than each position, from the marginals; far tails continue with the potentials
AVXF void tails(bool rev) {
  for (int x = 0; x < n8; x += 8) sp_(ls[rev ? 0 : N + 1] + x, V(-1e6f));
  for (int s = 0; s < N; s++) {
    int p = rev ? s + 1 : N - s;
    const float *m = mu[p], *u = q_38[p], *o = ls[rev ? p - 1 : p + 1];
    v8 a = V(0), c = a;
    for (int x = 0; x < n8; x += 8) {
      v8 y = la(m + x), z = la(u + x),
         k = _mm256_and_ps(gt(y, V(1e-18f)), _mm256_and_ps(gt(V(1e-4f), y), gt(z, V(-1e6f))));
      a = a + _mm256_and_ps(k, vlog(y) - z);
      c = c + _mm256_and_ps(k, V(1));
    }
    float n = hsum(c);
    v8 C = V(n > 0 ? hsum(a) / n : -5);
    for (int x = 0; x < n8; x += 8) {
      v8 y = la(m + x), z = la(u + x),
         l = _mm256_blendv_ps(_mm256_blendv_ps(V(-1e6f), vmin(V(-41.4f), z + C), gt(z, V(-1e6f))), vlog(y),
                              gt(y, V(1e-18f))),
         q = la(o + x), h = vmax(q, l), d = vmin(q, l) - h;
      sp_(ls[p] + x, h + _mm256_and_ps(gt(d, V(-25.f)), vlog(V(1) + vexp(d))));
    }
  }
}
// the same for the second node of every arc, with and without the arc's message
AVXF void arcTails(bool rev) {
  for (int a = 0; a < nA; a++) {
    int w = rev ? au[a] : av[a], l0 = Lw[w] & ~7, l1 = Rw[w] & ~7;
    const float *m = muT[w], *L = rev ? LU[a] : LV[a];
    float* o = lT[a];
    v8 c = V(0), d = c, z = c;
    if (rev) {
      for (int q = 0; q < l0; q += 8) st(o + q, z);
      for (int q = l0; q <= l1; q += 8) {
        v8 x = q_1(m + q), y = x * vexp(V(0) - q_1(L + q)), s = psum(x, c) + x, t = psum(y, d) + y;
        z = _mm256_and_ps(gt(s, V(1e-12f)), vlog(t / s));
        st(o + q, z);
      }
      z = V(o[l1 + 7]);
      for (int q = l1 + 8; q <= N + 1; q += 8) st(o + q, z);
    } else {
      for (int q = (N + 1) & ~7; q > l1; q -= 8) st(o + q, z);
      for (int q = l1; q >= l0; q -= 8) {
        v8 x = rv(q_1(m + q)), y = x * rv(vexp(V(0) - q_1(L + q))), s = psum(x, c) + x, t = psum(y, d) + y;
        z = _mm256_and_ps(gt(s, V(1e-12f)), vlog(t / s));
        st(o + q, rv(z));
      }
      z = V(o[l0]);
      for (int q = l0 - 8; q >= 0; q -= 8) st(o + q, z);
    }
    lZ[a] = _mm256_cvtss_f32(z);
  }
  for (int a = 0; a < nA; a += 8)
    for (int q = 0; q <= N + 1; q += 8) {
      const float* s[8];
      float* d[8];
      for (int k = 0; k < 8; k++) s[k] = lT[a + k] + q, d[k] = lA[q + k] + a;
      t8(s, d);
    }
}
// per-step numbers of all nodes; first half before the arcs, second half after them
AVXF float prep(int p, int pn_, int p0) {
  v8i q = S32(p);
  v8 m = V(-1e30f), t = V((float)T);
  double a = A[p], c = P[p + 1];
  for (int y = 0; y < N; y++) rf[y] = (float)(lamb[y] - (Pv[y] * a - Ov[y] * c) * ic);
  for (int x = 0; x < n8; x += 8) {
    v8 o = c2f((_mm256_cmpgt_epi32(lU_(Lw + x), q) | _mm256_cmpgt_epi32(q, lU_(Rw + x))));
    m = vmax(m, _mm256_blendv_ps(la(rf + x), V(-1e30f), o));
    v8 z = vmax(V(-60.f), vmin(V(0), la(ls[pn_] + x) - la(ls[p0] + x))), u = t * z,
       r = _mm256_blendv_ps(V(1) - vexp(z), V(0) - z * (V(1) + z * (V(.5f) + z * V(.16666667f))), gt(z, V(-.03f)));
    v8 w = vlog(vmax(r, V(6.1e-6f)));
    sp_(un + x, u);
    sp_(sw + x, _mm256_and_ps(_mm256_cmp_ps(z, V(-12.f), _CMP_GE_OQ), t * w) - u);
  }
  return hmax(m);
}
AVXF void prep2(int p, bool rev, float rm, double mO, double mP) {
  v8i q = S32(p);
  v8 t = V((float)T);
  int e = p / EL;
  const float *v = rev ? f[p] : b[p], *u = uc[p];
  for (int y = 0; y < N; y++) dO[y] = (float)((Ov[y] - mO) * ic), dP[y] = (float)(Pv[y] - mP);
  for (int x = 0; x < n8; x += 8) sp_(cg + x, V(-70.f));
  for (int j = 0; j < es[e]; j += 8) {
    v8 z = la(v + j), l = vlog(z);
    if (rev) l = l - la(u + j);
    sp_(q_39 + j, _mm256_blendv_ps(V(-70.f), l, gt(z, V(1e-30f))));
  }
  for (int j = 0; j < es[e]; j++) cg[en[e][j]] = q_39[j];
  for (int x = 0; x < n8; x += 8) {
    v8 o = c2f((_mm256_cmpgt_epi32(lU_(Lw + x), q) | _mm256_cmpgt_epi32(q, lU_(Rw + x))));
    sp_(Rv + x, _mm256_blendv_ps(la(rf + x) - V(rm) + t * V(1 + cw[2]) * la(cg + x) + la(sw + x), V(-1e30f), o));
  }
}
#define BIT(q, y) ((q)[(y) >> 3] >> ((y) & 7))
const int DE = 10, DC = 16;
float cl[MX + 8], cq[MP + 8];
int nCh[MX], cgO[MX][DC], cgK[MX][DC];
int qN, qA, qs[MX], qi[MX], qa[MP], qc[MP], eN[MX], eO[MX][DE];
float hK[MX], cV[MX], eW[MX][DE];
alignas(64) float kal[MP + 8], kbe[MP + 8], kga[MP + 8], kc1[MP + 8];
AVXF void pairCoef(int p, bool rev) {
  float* s = sO;
  static const float q_56[MP + 8] = {0};
  v8 o = V(1 - 1e-4f), l = V(1e-4f), O = V(0), I = V(1), c = V((float)((1 + cw[0]) * T)), it = V((float)(1 / T));
  for (int x = 0; x < n8; x += 8) sp_(s + x, vmin(o, vmax(l, vexp(la(un + x) * it))));
  const float* R = rev ? (p > 1 ? pR[p - 1] : q_56) : pR[p];
  for (int k = 0; k < pN; k += 8) {
    v8 a = la(aPr + k), nU = rev ? (p > 1 ? vmax(O, la(pU[1] + k) - la(pU[p - 1] + k)) : O) : la(pU[p + 1] + k),
       r = la(R + k), na = vmax(I - a, l), nV = vmax(O, a - nU - r), q_8 = _mm256_i32gather_ps(s, lU_(pI + k), 4),
       q_28 = _mm256_i32gather_ps(s, lU_(pJ + k), 4);
    v8 r1 = vmin(na, vmax(O, rev ? q_8 - nU - r : q_8 - nU)), r2 = vmin(na, vmax(O, rev ? q_28 - nU : q_28 - nU - r)),
       e = V(1e-6f), q_6 = I / na;
#define LR(j, q) c* vmin(V(4), vmax(V(-4), vlog(vmax(j, e) / vmax(q, e))))
    v8 c0 = LR(nU + r1 * r2 * q_6, q_8 * q_28), c1 = LR((na - r1) * r2 * q_6, (I - q_8) * q_28),
       c2 = LR(r1 * (na - r2) * q_6, q_8 * (I - q_28)),
       c3 = LR(nV + (na - r1) * (na - r2) * q_6, (I - q_8) * (I - q_28));
    sp_(kal + k, c1 - c0);
    sp_(kbe + k, c2 - c0);
    sp_(kga + k, c3 - c1 - c2 + c0);
    sp_(kc1 + k, rev ? c2 : c1);
  }
}
// linear parts go into sw and the constants of the agent placed last into hK
float g0_[MX], gb_[2][MP + 8];
void pairLin(int p, bool rev) {
  pairCoef(p, rev);
  {
    float t = cw[4] * (float)T;
    for (int k = 0; k < pN; k++) {
      float u = t * gb_[0][k], v = t * gb_[1][k];
      kal[k] -= u;
      kbe[k] -= v;
      kga[k] += u + v;
      kc1[k] -= rev ? v : u;
    }
    for (int x = 0; x < N; x++) sw[x] += t * g0_[x];
  }
  memset(hK, 0, sizeof hK);
  for (int k = 0; k < pN; k++) sw[pI[k]] += kal[k], sw[pJ[k]] += kbe[k], hK[rev ? pJ[k] : pI[k]] -= kc1[k];
}
// Every state carries the look-ahead of its placed agents as "charges": cl per agent, cq per pair, ct3 per triple. Here the pairs are split and the drift since the last charge is listed.
// Charges are multiples of U8=T/8, so the 8-bit tables below lose nothing: what is rounded off stays in the drift of the next layer.
// A pair with one settled agent goes into sw or Rv (its charge moves to cl). For a candidate y: undecided partners with their bonus (eO,eW), cV: sum of the positive ones, and the pair charges it brings (cgO,cgK)
u8 zs[MX];
short zl[MX];
float ps_[MX], wt_[129], U8, I8;  // U8: unit of the charges, I8=1/U8
int nT, tB[64], C0_, nB_, sB[MX], stops0_[192 + MP + 2], lo0_, up0_;
short wB[MX];
alignas(32) i8 tt[64][64];
v8i qV[MP];  // drift tables by byte of the set (low and high half byte), agents with large drift
AI float q8(float x) { return U8 * rintf(max(-127.f, min(127.f, x * I8))); }
AVXF void q_43(int nc) {
  alignas(32) static u8 ct[MX];
  memset(ct, 0, sizeof ct);
  int k = min(nc, 96);
  v8i b = _mm256_set1_epi64x(0x8040201008040201LL),
      h = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
                           3);
  for (int i = 0; i < k; i++) {
    const int* w = (const int*)q_22[(ll)i * nc / k].w;
    for (int j = 0; j < 8; j++) {
      v8i* c = (v8i*)ct + j;
      sA_(c, _mm256_sub_epi8(*c, eq8((_mm256_shuffle_epi8(S32(w[j]), h) & b), b)));
    }
  }
  if (!wt_[64])
    for (int i = 0; i < 129; i++) {
      float q = i / 128.f;
      wt_[i] = 2 * sqrtf(max(.02f, q * (1 - q)));
    }
  for (int y = 0; y < N; y++) ps_[y] = sd_[y] ? 1.f : sl_[y] < 0 ? 0.f : ct[sl_[y]] / (float)k;
}
struct PQ {
  int a, c, ma, mc;
};
PQ pq[MP];  // a pair of the drift: rows and masks of both agents
AVXF void pairSplit(int p, bool rev, const u8* q_34, const u8* q_29) {
  qN = qA = 0;
  memset(qi, -1, sizeof qi);
  float e = .03f * (float)T, e2 = .0581f * (float)T, cz = 0;
  auto st_ = [&](int x) { return BIT(q_34, x) & 1 ? 2 : BIT(q_29, x) & 1; };
  auto ag = [&](int x) {
    if (qi[x] < 0) qi[x] = qA, qs[qA++] = sl_[x];
    return qi[x];
  };
  for (int y = 0; y < N; y++) eN[y] = nCh[y] = 0, cV[y] = 0, Rv[y] += hK[y];
  alignas(32) static float hA[MP + 8], hD[MP + 8];
  static int hK_[MP + 1];
  int nh = 0;
  if (p < N + rev && p > rev) {
    for (int k = 0; k < pN; k++) {
      int a = rev ? pJ[k] : pI[k], b = rev ? pI[k] : pJ[k];
      if (st_(a) < 2 && mu[p][a] > 1e-12f) {
        float h = min(1.f, pR[p - rev][k] / mu[p][a]), q = sO[b], u = rev ? pU[1][k] - pU[p][k] : pU[p][k],
              o = clamp(h + (1 - h) * clamp((q - u) / max(1e-4f, 1 - aPr[k]), 0.f, 1.f), 1e-4f, .9999f);
        hK_[nh] = k;
        hA[nh] = o / q;
        hD[nh++] = (1 - o) / (1 - q);
      }
    }
    if (nh) dlA(hA, hA, nh), dlA(hD, hD, nh);
  }
  hK_[nh] = -1;
  int hi = 0;
  auto q_42 = [&](int y, int o, int so, float w, int k) {
    if (so == 2)
      Rv[y] += w;
    else if (so) {
      if (fabsf(w) > e && eN[y] < DE) eO[y][eN[y]] = o, eW[y][eN[y]++] = w, cV[y] += max(0.f, w);
      if (nCh[y] < DC) cgO[y][nCh[y]] = o, cgK[y][nCh[y]++] = k;
    }
  };
  for (int k = 0; k < pN; k++) {
    int x = pI[k], y = pJ[k], i = st_(x), j = st_(y);
    if ((i & j) == 2) continue;
    float G = kga[k];
    if (i < 2) q_42(x, y, j, rev ? G : -kbe[k], k);
    if (j < 2) q_42(y, x, i, rev ? -kal[k] : G, k);
    if (hK_[hi] == k) {
      int a = rev ? y : x, b = rev ? x : y, v = rev ? i : j;
      float A = (float)T * clamp(hA[hi], -4.f, 4.f), D = (float)T * clamp(hD[hi++], -4.f, 4.f);
      if (v == 2)
        Rv[a] += D;
      else if (!v)
        Rv[a] += A;
      else {
        int z = 0;
        while (z < eN[a] && eO[a][z] != b) z++;
        if (z < DE) {
          if (z == eN[a]) eN[a]++, eO[a][z] = b, eW[a][z] = 0;
          float& w = eW[a][z];
          Rv[a] += A;
          cV[a] -= max(0.f, w);
          w += D - A;
          cV[a] += max(0.f, w);
        }
      }
    }
    if (i == 2)
      sw[y] += G, cl[y] += cq[k], cq[k] = 0;
    else if (j == 2)
      sw[x] += G, cl[x] += cq[k], cq[k] = 0;
    else if (!i || !j)
      cq[k] = q8(G);
    else if (fabsf(G - cq[k]) * wt_[(int)(64 * (ps_[x] * ps_[y] + min(ps_[x], ps_[y])))] > e2) {
      float d = q8(G - cq[k]);
      if (d != 0) qa[qN] = ag(x), qc[qN] = ag(y), cz += d * ps_[x] * ps_[y], qV[qN++] = S8(rintf(d * I8)), cq[k] += d;
    }
  }
  for (int x = 0; x < N; x++) zs[x] = st_(x), zl[x] = zs[x] == 1 ? sl_[x] : 256;
  // agents whose weight has drifted: for every byte of the set two tables over the subsets of 4 agents, centred; drift above 4 T goes in 16 bits
  for (int y = 0; y < N; y++)
    if (!st_(y)) cl[y] = sw[y];
  nT = nB_ = 0;
  for (int b = 0; b < 32; b++) {
    alignas(32) i8* q = tt[nT];
    bool a = 0;
    for (int h = 0; h < 2; h++) {
      int d[4], s = 0;
      float m = 0;
      for (int r = 0; r < 4; r++) {
        d[r] = 0;
        int x = ys_[8 * b + 4 * h + r];
        if (x >= 0 && st_(x) == 1) {
          float v = (sw[x] - cl[x]) * I8;
          if (fabsf(v) > 31) {
            sB[nB_] = 8 * b + 4 * h + r;
            v = rintf(min(4000.f, max(-4000.f, v)));
            wB[nB_++] = (short)(32 * min(1000.f, max(-1000.f, v)));
            cl[x] += v * U8;
          } else
            d[r] = (int)rintf(v), cl[x] += d[r] * U8, s += d[r] != 0, m += d[r] * ps_[x];
        }
      }
      a |= s > 0;
      int c = (int)rintf(m);
      for (int v = 0; v < 16; v++) {
        int z = -c;
        for (int r = 0; r < 4; r++) z += (v >> r & 1) * d[r];
        q[32 * h + v] = q[32 * h + 16 + v] = (i8)z;
      }
    }
    if (a) tB[nT++] = b;
  }
  for (int j = 0; j < qN; j++) {
    int a = qs[qa[j]] & 511, c = qs[qc[j]] & 511;
    pq[j] = {min(a >> 3, 32) * 32, min(c >> 3, 32) * 32, (a & 7) * 32, (c & 7) * 32};
  }
  C0_ = (int)rintf(min(100.f, max(-100.f, -cz * I8)));
  auto rg = [&](const i8* q, int& l, int& r) AIL {
    const __m128i x = _mm_load_si128((const __m128i*)q), o = _mm_set1_epi8(127), m = _mm_set1_epi16(255);
    auto f = [&](__m128i y) AIL {
      return _mm_cvtsi128_si32(_mm_minpos_epu16(_mm_and_si128(_mm_min_epu8(y, _mm_srli_epi16(y, 8)), m))) & 65535;
    };
    r = 127 - f(_mm_sub_epi8(o, x));
    l = f(_mm_add_epi8(o, x)) - 127;
  };
  int lo = C0_, up = C0_, k_ = 0;
  auto pl = [&](int a, int b, int i) {
    if (lo + a < -127 || up + b > 127) stops0_[k_++] = i, lo = up = 0;
    lo += a;
    up += b;
  };
  for (int j = 0; j < nT; j++) {
    int l0, r0, l1, r1;
    rg(tt[j], l0, r0);
    rg(tt[j] + 32, l1, r1);
    if (l0 + l1 < -127 || r0 + r1 > 127) {
      int k = nT++;
      tB[k] = tB[j];
      memset(tt[k], 0, 32);
      memcpy(tt[k] + 32, tt[j] + 32, 32);
      memset(tt[j] + 32, 0, 32);
      l1 = r1 = 0;
    }
    int a = min(l0, l0 + l1), b = max(r0, r0 + r1);
    if (lo + a < -127 || up + b > 127) stops0_[k_++] = j, lo = up = 0;
    lo += l0 + l1;
    up += r0 + r1;
  }
  for (int j = 0; j < qN; j++) {
    int w = (i8)_mm256_extract_epi8(qV[j], 0);
    pl(min(0, w), max(0, w), nT + j);
  }
  lo0_ = lo;
  up0_ = up;
  stops0_[k_] = 1 << 30;
}
// Orphans: an open agent c whose likely partners (4 strongest arcs of one side) are already placed. G: what it costs beyond the pair terms; exact and without drift. rl: charges that an agent brings when it is placed
int oN[MX][2], oP[MX][2][4];
struct SE {
  i8 t[16], h[2];
  short a[4], o, q, z;
};
vector<SE> rl[MX];
struct OE {
  const i8* t;
  int b, n, o, q, z, a[4], i[4];
};
void orInit() {
  static float F[MX][2][4];
  static int id[MP];
  const float A = genv("OA", 1.4), d = genv("OD", 1.1), B = genv("OB", 14), OQ = genv("OQ", .02);
  memset(oN, 0, sizeof oN);
  for (auto& v : rl) v.clear();
  zs[MX - 2] = 0;
  zs[MX - 1] = 2;
  zl[MX - 1] = zl[MX - 2] = 256;
  for (int k = 0; k < pN; k++) id[k] = k;
  sort(id, id + pN, [](int a, int b) { return aPr[a] > aPr[b]; });
  for (int i = 0; i < pN; i++)
    for (int k = id[i], e = 0; e < 2; e++) {
      int c = e ? pI[k] : pJ[k], &n = oN[c][e];
      if (n < 4) oP[c][e][n] = e ? pJ[k] : pI[k], F[c][e][n++] = min(1.f, aPr[k]);
    }
  auto put = [&](int a, int c, int e, int r, int o, int q, int z, auto f) {
    SE s;
    for (int j = 0; j < 4; j++) s.a[j] = j < oN[c][e] && j != r ? oP[c][e][j] : MX - 2;
    s.o = o < 0 ? MX - 2 : o;
    s.q = q < 0 ? MX - 2 : q;
    s.z = z < 0 ? MX - 1 : z;
    s.h[0] = s.h[1] = 0;
    for (int v = 0; v < 16; v++) {
      int w = f(v);
      s.t[v] = w = max(-127, min(127, w));
      s.h[0] = min<int>(s.h[0], w);
      s.h[1] = max<int>(s.h[1], w);
    }
    if (s.h[0] || s.h[1]) rl[a].push_back(s);
  };
  for (int c = 0; c < N; c++)
    for (int e = 0; e < 2; e++) {
      int g[16], n = oN[c][e];
      for (int v = 0; v < 16; v++) {
        float L = 0;
        for (int j = 0; j < n; j++)
          if (v >> j & 1) L = min(1.f, L + F[c][e][j]);
        g[v] = (int)rintf(max(-126.f, A * (logf(max(.02f, d - L)) + L - logf(d)) * (float)T * I8));
      }
      if (n) put(c, c, e, 4, -1, -1, -1, [&](int v) { return -g[v]; });
      for (int r = 0; r < n; r++)
        put(oP[c][e][r], c, e, r, c, -1, -1, [&](int v) { return g[v | 1 << r] - g[v & ~(1 << r)]; });
    }
  if (B > 0)
    for (int i = 0; i < N; i++)
      for (int x = 0; x < oN[i][1]; x++) {
        int j = oP[i][1][x], y = 0;
        while (y < oN[j][0] && oP[j][0][y] != i) y++;
        if (y == oN[j][0]) continue;
        int t[4][4] = {};
        for (int k = 0; k < oN[i][1]; k++)
          for (int l = 0; l < oN[j][0]; l++)
            if (k != x && l != y && F[i][1][x] * F[i][1][k] * F[j][0][l] > OQ)
              t[k][l] = (int)rintf(B * (float)T * I8 * F[i][1][x] * F[i][1][k] * F[j][0][l]);
        auto S = [&](int k, int v) {
          int w = 0;
          for (int l = 0; l < 4; l++) w += (v >> l & 1) * t[k][l];
          return w;
        };
        for (int k = 0; k < oN[i][1]; k++) {
          int a = oP[i][1][k];
          put(a, j, 0, 4, i, j, -1, [&](int v) { return S(k, v); });
          put(i, j, 0, 4, j, -1, a, [&](int v) { return -S(k, v); });
        }
        for (int l = 0; l < oN[j][0]; l++) {
          int a = oP[j][0][l];
          put(a, i, 1, 4, i, j, -1, [&](int v) {
            int w = 0;
            for (int k = 0; k < 4; k++)
              if (k < oN[i][1] && oP[i][1][k] != a) w += (v >> k & 1) * t[k][l];
            return w;
          });
          put(j, i, 1, 4, i, -1, a, [&](int v) {
            int w = 0;
            for (int k = 0; k < 4; k++) w += (v >> k & 1) * t[k][l];
            return -w;
          });
        }
      }
}
float gh[MX + 1], g0[MX + 1], g1[MX + 1], ua, mx_, u_, iu_, bm_[BX / 32 + 2];
int Q_, hi_, mvI;  // ua: unit of the time offsets; cut: best score mx_ minus Q_ units u_; mvI: best value of the layer
alignas(32) v8i RW[BX / 32 + 2][37],
    BT[8];  // the group in work, 32 states per row: bytes of the sets, zero, values, time offsets. BT: bits
int dp[MX + 2], dS[2 * MX * DC];
i8 dW[2 * MX * DC];  // charges that the agent placed last brings: partners, pairs of partners
bool all_;
bool mf[MX];
int pb[MX], pe[MX], pl[MX * 64], y0_, y1_, e0[MX + 1], eR[MX * (DE + 3)];
v8i eM[MX * (DE + 3)], eV[MX * (DE + 3)];  // bonus of the candidates
struct KC {
  int y, r, b, f, p0, p1, e0, e1;
};
KC kc[MX];  // a candidate of the group: agent, place of its bit, must come now, predecessors, bonus terms
u64 PK[256];
alignas(32) v8i PK32[256];
AI u32 cell(u32 d) { return (d << 5 | d >> 27) & 16383; }
int liN_;
AVXF void hist() {
  memset(cnt, 0, 64 * N);
  memset(cnt2, 0, 64 * N);
  int j = 0;
  for (; j + 1 < liN_; j += 2) cnt[cell(li_[j])]++, cnt2[cell(li_[j + 1])]++;
  if (j < liN_) cnt[cell(li_[j])]++;
  v8i s[4] = {};
  for (int i = 0; i < 4 * N; i++) {
    v8i v = _mm256_add_epi32(_mm256_cvtepu16_epi32(((const __m128i*)cnt)[i]),
                             _mm256_cvtepu16_epi32(((const __m128i*)cnt2)[i]));
    sU_(c3_ + 8 * i, v);
    s[i & 3] = _mm256_add_epi32(s[i & 3], v);
  }
  memcpy(bn, s, sizeof bn);
}
// candidates of one block; PK: packs the marked ones of 8 to the front
AI v8i has_(const v8i* R, int r, int b) { return eq8((R[r] & BT[b]), BT[b]); }
AI v8i q_11(const v8i* R, int s) { return has_(R, s >> 3, s & 7); }  // s: slot, 256: none
int sn(int y) { return sl_[y] < 0 ? 256 : sl_[y]; }
// bytes of the sets of 32 states
AVXF void rows(const VS* s, v8i* R) {
  for (int h = 0; h < hi_; h++) {
    v8i a[16], b[16];
    const __m128i* z = (const __m128i*)s + h;
#pragma GCC unroll 16
    for (int k = 0; k < 16; k++)
      a[k] =
          _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128(z + 2 * k)), _mm_load_si128(z + 2 * k + 32), 1);
#pragma GCC unroll 2
    for (int q = 0; q < 2; q++) {
#pragma GCC unroll 8
      for (int k = 0; k < 8; k++)
        b[2 * k] = _mm256_unpacklo_epi8(a[k], a[k + 8]), b[2 * k + 1] = _mm256_unpackhi_epi8(a[k], a[k + 8]);
#pragma GCC unroll 8
      for (int k = 0; k < 8; k++)
        a[2 * k] = _mm256_unpacklo_epi8(b[k], b[k + 8]), a[2 * k + 1] = _mm256_unpackhi_epi8(b[k], b[k + 8]);
    }
#pragma GCC unroll 16
    for (int k = 0; k < 16; k++) sA_(R + 16 * h + k, a[k]);
  }
}
AI int top16(v8i x) {
  __m128i a = _mm_max_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
  return 32767 - (int)(_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(a, _mm_set1_epi16(32767)))) & 65535);
}
// rows of a group, its values with the drift of the look-ahead and the charges of the agent placed last; best value and range of the time offsets
u8 fl_[2 * MX * DC + 512];  // range of every half table; fl_: before this charge the 8-bit sum is moved into 16 bits
AVXF void sums(int g, int s0, int q_8) {
  int d0 = dp[g], d1 = dp[g + 1];
  int it = 0, lo = lo0_, up = up0_;
  auto pl = [&](int a, int b) {
    bool f = lo + a < -127 || up + b > 127;
    fl_[it++] = f;
    if (f) lo = up = 0;
    lo += a;
    up += b;
  };
  auto p1 = [&](int w) { pl(min(0, w), max(0, w)); };
  for (int d = d0; d < d1; d++) p1(dW[d]);
  static OE oE[256];
  int nE = 0;
  for (const SE& e : rl[cx[s0].hl & 511])
    if (zs[e.o] < 2 && zs[e.q] < 2 && zs[e.z] && nE < 256) {
      OE& q = oE[nE++];
      q.t = e.t;
      pl(e.h[0], e.h[1]);
      q.o = zl[e.o];
      q.q = zl[e.q];
      q.z = zl[e.z];
      q.b = q.n = 0;
      for (int j = 0; j < 4; j++) {
        int o = e.a[j], t = zs[o];
        if (t > 1)
          q.b |= 1 << j;
        else if (t)
          q.a[q.n] = zl[o], q.i[q.n++] = j;
      }
    }
  v8i F = S8(15);
  v8i hb = S16(-32768), a0 = S16(32767), q_19 = hb;
  for (int i = s0, b = 0; i < q_8; i += 32, b++) {
    int c = min(32, q_8 - i);
    const VS* s = q_22 + i;
    const XS* x = cx + i;
    alignas(32) static VS q_32[32];
    alignas(32) static XS q_58[32];
    if (c < 32) {
      for (int k = 0; k < 32; k++) q_32[k] = s[min(k, c - 1)], q_58[k] = x[min(k, c - 1)];
      s = q_32;
      x = q_58;
    }
    v8i *R = RW[b], z = S8(C0_), z0 = Z0(), z1 = z0;
    if (i + 32 < q_8) {
      for (int k = 0; k < 16; k++) __builtin_prefetch((const char*)(q_22 + i + 32) + 64 * k);
      for (int k = 0; k < 4; k++) __builtin_prefetch((const char*)(cx + i + 32) + 64 * k);
    }
    rows(s, R);
    const u8* fp = fl_;
    const int* sp = stops0_;
    auto fl = [&]() AIL {
      z0 = _mm256_add_epi16(z0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(z)));
      z1 = _mm256_add_epi16(z1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(z, 1)));
      z = Z0();
    };
    auto ad = [&](v8i x_) AIL {
      if (__builtin_expect(*fp++, 0)) fl();
      z = _mm256_add_epi8(z, x_);
    };
#define SEG(c, o, X_)                  \
  {                                    \
    int j = 0;                         \
    for (;;) {                         \
      const int e = min(c, *sp - (o)); \
      for (; j < e; j++) {             \
        X_                             \
      }                                \
      if (j == c) break;               \
      fl();                            \
      sp++;                            \
    }                                  \
  }
    v8i O = Z0();
    SEG(nT, 0, v8i a = R[tB[j]];
        z = _mm256_add_epi8(_mm256_add_epi8(z, _mm256_shuffle_epi8(lA_(tt[j]), (a & F))),
                            _mm256_shuffle_epi8(lA_(tt[j] + 32), (_mm256_srli_epi16(a, 4) & F)));) {
      const char *r = (const char*)R, *m = (const char*)BT;
      SEG(qN, nT, const PQ& q = pq[j];
          z = _mm256_add_epi8(z,
                              (eq8((an_(lA_(r + q.a), lA_(m + q.ma)) | an_(lA_(r + q.c), lA_(m + q.mc))), O) & qV[j]));)
    }
    for (int d = d0; d < d1; d++) {
      int s = dS[d];
      ad((eq8(an_(R[s >> 3], BT[s & 7]), O) & S8(dW[d])));
    }
    for (int d = 0; d < nE; d++) {
      const OE& o = oE[d];
      v8i m = (S8(o.b) | q_11(R, o.o));
      if (o.q < 256) m = (m | q_11(R, o.q));
      if (o.z < 256) m = (m | (q_11(R, o.z) ^ S8(-1)));
      for (int r = o.n; r--;) m = (m | (q_11(R, o.a[r]) & BT[o.i[r]]));
      ad(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)o.t)), m));
    }
    fl();
    {
      v8i K = S16(1000), M = S16(-1000);
      z0 = _mm256_max_epi16(M, _mm256_min_epi16(K, z0));
      z1 = _mm256_max_epi16(M, _mm256_min_epi16(K, z1));
    }
    v8i D[4];
    for (int k = 0; k < 4; k++)
      D[k] = _mm256_permute4x64_epi64(
          f2i(_mm256_shuffle_ps(q_1((const float*)(x + 8 * k)), q_1((const float*)(x + 8 * k + 4)), 0x88)), 0xD8);
    for (int h = 0; h < 2; h++) {
      v8i p = D[2 * h], q = D[2 * h + 1],
          a = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(p, 16), _mm256_srai_epi32(q, 16)), 0xD8),
          v = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(p, 16), 16),
                                                          _mm256_srai_epi32(_mm256_slli_epi32(q, 16), 16)),
                                       0xD8);
      v = _mm256_adds_epi16(v, _mm256_slli_epi16(h ? z1 : z0, 5));
      for (int j = 0; j < nB_; j++) {
        v8i w = q_11(R, sB[j]);
        if (wB[j] > 0) w = (w ^ S8(-1));
        v = _mm256_adds_epi16(v, (_mm256_cvtepi8_epi16(h ? _mm256_extracti128_si256(w, 1) : _mm256_castsi256_si128(w)) &
                                  S16(wB[j] > 0 ? -wB[j] : wB[j])));
      }
      R[33 + h] = v;
      R[35 + h] = a;
      a0 = _mm256_min_epi16(a0, a);
      q_19 = _mm256_max_epi16(q_19, a);
    }
    alignas(32) short q[32];
    sA_(q, R[33]);
    sA_(q + 16, R[34]);
    {
      const v8i* X = (const v8i*)x;
      alignas(32) static XS t3[32];
      XS* o = c < 32 ? t3 : cz + i;
      for (int k = 0; k < 8; k++)
        sU_(o + 4 * k,
            _mm256_blend_epi16(lU_(X + k), _mm256_cvtepu16_epi64(_mm_loadl_epi64((const __m128i*)(q + 4 * k))), 0x11));
      if (c < 32) memcpy(cz + i, t3, 8 * c);
    }
    v8i m = _mm256_max_epi16(R[33], R[34]);
    hb = _mm256_max_epi16(hb, m);
    bm_[b] = (top16(m) - mvI) * U8 / 32;
  }
  gh[g] = (top16(hb) - mvI) * U8 / 32;
  g1[g] = (float)top16(q_19);
  g0[g] = -(float)top16(_mm256_subs_epi16(Z0(), a0));
}
// best score among the children of state s (last agent l)
AVXF float best1(int s, int l, float r = -1e30f) {
  const float* w = WM + l * MX;
  float b = (cz[s].q_9 - mvI) * U8 / 32, a = cx[s].acc * ua;
  int f = 0;
  auto q_6 = [&](int y) {
    int k = sl_[y];
    return k >= 0 && (q_22[s].w[k >> 6] >> (k & 63) & 1);
  };
  for (int z = 0; z < nm; z++) f += !q_6(mn[z]);
  v8 vt = V(max(-1e28f, r - b - 1e-2f * (1 + fabsf(r))));
  for (int y = y0_; y < y1_; y += 8)
    for (u32 m = mk(gt(la(Rv + y) + la(w + y) + q_1(cV + y) - V(a) * la(cD + y), vt)); m; m &= m - 1) {
      int z = y + __builtin_ctz(m);
      if (q_6(z) || f != mf[z]) continue;
      bool k = 1;
      for (int e = pb[z]; e < pe[z]; e++) {
        int u = pl[e];
        k &= u < 256 && (q_22[s].w[u >> 6] >> (u & 63) & 1);
      }
      if (!k) continue;
      float u = a * cD[z];
      asm("" : "+x"(u));
      float v = Rv[z] + w[z] + b - u;
      for (int e = 0; e < eN[z]; e++)
        if (q_6(eO[z][e])) v += eW[z][e];
      if (v > r) r = v, vt = V(r - b - 1e-2f * (1 + fabsf(r)));
    }
  return r;
}
// candidates above the cut from the states s0..s1-1 (all with last agent l, group g). One short candidate list per group, sorted by upper bound
AVXF int expand(int g, int l, int s0, int q_8, int n, int cap, int b = 0) {
  float q_50 = mx_ - Q_ * u_, tl = all_ ? -1e30f : q_50;
  const float* w = WM + l * MX;
  v8 A0 = V(g0[g] * ua), A1 = V(g1[g] * ua), H = V(tl - gh[g]);
  int L = 0;
  static int q_21[MX], so[MX];
  static float ub[MX], su[MX];
  float hi = -1e30f, lo = 1e30f;
  u8 ms[MX / 8] = {0};
  for (int y = y0_; y < y1_; y += 8) {
    v8 c = la(cD + y), s = la(Rv + y) + la(w + y) + q_1(cV + y) - vmin(A0 * c, A1 * c);
    sp_(q_39 + y, s);
    ms[y >> 3] = mk(gt(s, H));
  }
  for (int h = 0; h < MX; h += 64) {
    u64 m;
    memcpy(&m, ms + h / 8, 8);
    for (; m; m &= m - 1) {
      int y = h + __builtin_ctzll(m), z = sl_[y];
      ub[L] = q_39[y];
      q_21[L] = y;
      L += z < 0 || !(ga[g].w[z >> 6 & 3] >> (z & 63) & 1);
    }
  }  // without the agents that all states of the group have
  if (!L) return n;
  for (int k = 0; k < L; k++) hi = max(hi, ub[k]), lo = min(lo, ub[k]);
  int ct[18] = {0};
  float f = 15 / max(1e-12f, hi - lo), u = -1e30f;
  for (int k = 0; k < L; k++) ct[(int)((hi - ub[k]) * f) + 1]++;
  for (int k = 0; k < 16; k++) ct[k + 1] += ct[k];
  for (int k = 0; k < L; k++) so[ct[(int)((hi - ub[k]) * f)]++] = k;
  static v8i tb[MX];
  int r = (int)(g1[g] - g0[g]) + 1;
  v8 a0 = A0 + V(r * ua / 16) * _mm256_setr_ps(.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f),
     q_19 = a0 + V(r * ua / 2);  // score of candidate k for 16 classes of the time offset
  for (int k = L; k--;) {
    int q = so[k], y = so[k] = q_21[q];
    {
      int z = sn(y);
      kc[k] = {y, z >> 3, z & 7, mf[y], pb[y], pe[y], e0[y], e0[y + 1]};
    }
    su[k] = u = max(u, ub[q]);
    v8 c = V(cD[y] * iu_), z = V((Rv[y] + w[y] - q_50) * iu_ - 127);
    v8i x = _mm256_permute4x64_epi64(
        _mm256_packs_epi32(_mm256_cvtps_epi32(z - c * a0), _mm256_cvtps_epi32(z - c * q_19)), 0xD8);
    tb[k] = _mm256_broadcastsi128_si256(_mm_packs_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
  }
  v8i sc = S16(lrintf(1024 * U8 * iu_)), mv = S16((mvI - (int)rintf(127 * 32 * u_ * I8))), am = S16((int)g0[g]),
      mu = S16(min(65535, (1 << 20) / r)), O = Z0(), FC = S8(0xFC), Qv = S8(Q_);
  for (int i = s0 + 32 * b; i < q_8; i += 32, b++) {
    const v8i* R = RW[b];
    float B = bm_[b];
    if (su[0] + B <= tl) continue;
    u32 vm = q_8 - i < 32 ? (1u << (q_8 - i)) - 1 : ~0u;
    u32 M0 = vm, M1 = 0;
    auto half = [&](int h) AIL { return _mm256_mulhrs_epi16(_mm256_subs_epi16(R[33 + h], mv), sc); };
    auto lev = [&](int h) AIL { return _mm256_mulhi_epu16(_mm256_sub_epi16(R[35 + h], am), mu); };
    v8i bs = _mm256_permute4x64_epi64(_mm256_packs_epi16(half(0), half(1)), 0xD8),
        lv = _mm256_permute4x64_epi64(_mm256_packus_epi16(lev(0), lev(1)), 0xD8);
    if (nm) {
      v8i q = O;
      for (int z = 0; z < nm; z++) q = _mm256_sub_epi8(q, (q_11(R, sn(mn[z])) ^ S8(-1)));
      M1 = vm & m8(eq8(q, S8(1)));
      M0 &= m8(eq8(q, O));
    }
    int nb = 0;
    v8i ib = _mm256_add_epi32(S32(i << 9), _mm256_setr_epi32(0, 512, 1024, 1536, 2048, 2560, 3072, 3584));
    for (int k = 0; k < L && su[k] + B > tl; k++) {
      const KC& z_ = kc[k];
      int y = z_.y;
      u32 m = m8(eq8((R[z_.r] & BT[z_.b]), O)) & (z_.f ? M1 : M0);
      for (int e = z_.p0; e < z_.p1; e++) m &= m8(q_11(R, pl[e]));
      if (!m) continue;
      v8i v = _mm256_adds_epi8(bs, _mm256_shuffle_epi8(tb[k], lv));
      int e = z_.e0;
#define ONE(i) (eq8(an_(R[eR[e + i]], eM[e + i]), O) & eV[e + i])
      do {
        v = _mm256_adds_epi8(_mm256_adds_epi8(v, _mm256_adds_epi8(ONE(0), ONE(1))), _mm256_adds_epi8(ONE(2), ONE(3)));
      } while ((e += 4) < z_.e1);

      if (all_) v = _mm256_max_epi8(v, S8(1));
      m &= m8(_mm256_cmpgt_epi8(v, O));
      if (!m) continue;
      v8i qv = (_mm256_max_epi8(O, _mm256_subs_epi8(Qv, v)) & FC), b0 = _mm256_add_epi32(ib, S32(y));
      u32* cb = li_ + n;
      __m128i ql = _mm256_castsi256_si128(qv), qh = _mm256_extracti128_si256(qv, 1);
      auto pk_ = [&](u32 t, __m128i x, int o) AIL {
        sU_(cb + nb, _mm256_permutevar8x32_epi32(
                         (_mm256_slli_epi32(_mm256_cvtepu8_epi32(x), 25) | _mm256_add_epi32(b0, S32(o))), PK32[t]));
        nb += __builtin_popcount(t);
      };
      pk_(m & 255, ql, 0);
      pk_(m >> 8 & 255, _mm_srli_si128(ql, 8), 4096);
      pk_(m >> 16 & 255, qh, 8192);
      pk_(m >> 24, _mm_srli_si128(qh, 8), 12288);
    }
    n += nb;
    if (n > cap) {
      liN_ = n;
      hist();
      int c = 0, z = 0, m = 0;
      while (z + bn[c] < cap / 2) z += bn[c++];
      z = cap / 2 - z;
      Q_ = min(Q_, 4 * c + 4);
      for (int j = 0; j < n; j++) {
        u32 d = li_[j];
        int k = d >> 27;
        if (k < c || (k == c && z-- > 0)) li_[m++] = d;
      }
      n = m;
      return expand(g, l, s0, q_8, n, cap, b + 1);
    }
  }  // too many: the worst classes go
  return n;
}
float swm = 1, nz_ = 0;
bool full_;  // swm: weight of the look-ahead; full_: no state was cut
// FRESH: terms that depend only on the agent, learned from the ancestors of winners: strong links into it, successors, predecessors (each as distance from the mean in standard deviations)
float fx_[7][MX], Ey[MX], Sy[MX];
void freeT(bool rev) {
  static float I[MX], O[MX];
  memset(fx_, 0, sizeof fx_);
  const float* w = rev ? WT : W;
  for (int x = 0; x < N; x++) {
    fx_[2][x] = lamb[x];
    fx_[3][x] = Pv[x];
    fx_[4 + rev][x] = min(6, sH[x + 1] - sH[x]);
    fx_[5 - rev][x] = min(6, pH[x + 1] - pH[x]);
    double a = 0, b = 0, c = 0;
    for (int p = 1; p <= N; p++) {
      double m = mu[p][x];
      c += m;
      a += m * p;
      b += m * p * p;
    }
    a /= c;
    Ey[x] = a;
    Sy[x] = sqrt(max(4.0, b / c - a * a));
    I[x] = O[x] = 0;
  }
  for (int k = 0; k < pN; k++) {
    int x = pI[k], y = pJ[k];
    float a = aPr[k];
    fx_[rev][x] += a * a;
    fx_[!rev][y] += a * a;
    O[x] += a;
    I[y] += a;
  }
  for (int x = 0; x < N; x++) fx_[6][x] = I[x] + O[x];
  for (int j = 0; j < 7; j++) {
    double a = 0, v = 1e-30;
    for (int x = 0; x < N; x++) a += fx_[j][x];
    a /= N;
    for (int x = 0; x < N; x++) v += (fx_[j][x] - a) * (fx_[j][x] - a) / N;
    for (int x = 0; x < N; x++) fx_[j][x] = clamp((fx_[j][x] - a) / sqrt(v), -3.0, 3.0);
  }
  auto h = [&](int x, float a, float b) { return max(0.f, .5f - min(I[x] - a, O[x] - b)); };
  for (int x = 0; x < N; x++) g0_[x] = h(x, 0, 0);
  for (int k = 0; k < pN; k++)
    gb_[0][k] = h(pJ[k], aPr[k], 0) - g0_[pJ[k]], gb_[1][k] = h(pI[k], 0, aPr[k]) - g0_[pI[k]];
  if (rev) trM(LK, LKT);
  const float* KL = rev ? LKT : LK;
  for (int y = 0; y < N; y++) {
    float *g0 = LG[0] + y * MX, m = -1e30f, q = -9;
    for (int x = 0; x < N; x++) g0[x] = KL[y * MX + x] + 1e-5f;
    dlA(g0, g0, N, .4342944819032518);
    for (int x = 0; x < N; x++)
      if (x != y)
        g0[x] += 2, m = max(m, w[y * MX + x]), q = max(q, g0[x]);
      else
        g0[x] = 0;
    for (int x = 0; x < N; x++)
      LG[1][y * MX + x] = clamp((m - w[y * MX + x]) * .2f / (float)T, 0.f, 4.f), LG[2][y * MX + x] = g0[x] - q;
  }
  trM(LG[0], LG[3]);
  for (int x = 0; x < N; x++)
    LK[N * MX + x] = LK[x * MX + N] = LKT[N * MX + x] = LKT[x * MX + N] = LG[0][N * MX + x] = LG[1][N * MX + x] =
        LG[2][N * MX + x] = LG[3][N * MX + x] = 0;
}
u8* hp_;
bool hf_, hw_ = 1;  // hf_: hindsight on (off on tests 10 and 23, no gain there)
// joint hindsight: every 20th layer the states are kept, 40 layers later a sample of the states walks back to them. One ridge regression: what do these ancestors have more often than their ranking class (placed agents, last agent)?
struct HS {
  int n, y[256];
  VS v[BX], *vp;
  char c[BX];
} hb_[5];
u8 hc_[BX];
float hu_[2][2][MX / 10 + 3][MX], hr_[2][MX / 10 + 3][MX], hx_[MX];
AVXF void cntB(const VS* vs, const int* ix, int n, u16* o) {
  v8i b = _mm256_set1_epi64x(0x8040201008040201LL),
      h = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
                           3);
  for (int i0 = 0; i0 < n; i0 += 255) {
    v8i c[8] = {};
    int i1 = min(n, i0 + 255);
    for (int i = i0; i < i1; i++) {
      const int* w = (const int*)vs[ix[i]].w;
#pragma GCC unroll 8
      for (int j = 0; j < 8; j++) c[j] = _mm256_sub_epi8(c[j], eq8(_mm256_shuffle_epi8(S32(w[j]), h) & b, b));
    }
    for (int j = 0; j < 8; j++)
      sU_(o + 32 * j, _mm256_add_epi16(lU_(o + 32 * j), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(c[j])))),
          sU_(o + 32 * j + 16,
              _mm256_add_epi16(lU_(o + 32 * j + 16), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(c[j], 1))));
  }
}
AVXF void hind2(int s, int m, bool rev) {
  const HS& h = hb_[s / 10 % 5];
  const VS* hv = h.vp;
  static int x[8240], q_21[512], y[2048], bk[2048], ch[257], co[256];
  static u64 seen[BX / 64 + 2], bv[256][32];
  alignas(32) static float C[512][512];
  static float g[512];
  static short la_[BX];
  int n = h.n, G = lyN[s] > 256 ? 0 : lyN[s], k = 0, A = 0;
  for (int i = 0; i < m; i += 1 + m / 8000) x[k++] = i;
  m = k;
  for (int q = s + 40; q > s; q--) {
    const u8* z = pa + 3LL * BX * q;
    int k2 = 0;
    for (int j = m; j < m + 48; j++) x[j] = 0;
    for (int i = 0; i < m; i++) {
      __builtin_prefetch(z + 3 * x[i + 48]);
      int p;
      memcpy(&p, z + 3 * x[i], 4);
      p &= 262143;
      u64 &w = seen[p >> 6], t = 1ULL << (p & 63);
      x[k2] = p;
      k2 += !(w & t);
      w |= t;
    }
    for (int i = 0; i < k2; i++) seen[x[i] >> 6] = 0;
    m = k2;
  }
  for (int j = 0; j < G; j++) fill(la_ + lyS[s][j], la_ + (j + 1 < G ? lyS[s][j + 1] : n), j);
  for (int i = 0; i < 2048; i++) y[i] = (ll)i * n >> 11;
  float u[32] = {}, a[32] = {};
  memset(ch, 0, 132);
  for (int i = 0; i < m; i++) a[h.c[x[i]]]++;
  for (int i = 0; i < 2048; i++) ch[h.c[y[i]] + 1]++, u[h.c[y[i]]]++;
  for (int c = 0; c < 32; c++) ch[c + 1] += ch[c], co[c] = ch[c];
  for (int i = 0; i < 2048; i++) bk[co[h.c[y[i]]]++] = y[i];
  alignas(32) static u16 e0[512], zc[32][512], ts[512];
  memset(e0, 0, sizeof e0);
  memset(zc, 0, sizeof zc);
  memset(ts, 0, sizeof ts);
  cntB(hv, x, m, e0);
  for (int c = 0; c < 32; c++)
    if (int q = ch[c + 1] - ch[c]) cntB(hv, bk + ch[c], q, zc[c]);
  if (G) {
    for (int i = 0; i < m; i++) e0[256 + la_[x[i]]]++;
    for (int i = 0; i < 2048; i++) zc[h.c[y[i]]][256 + la_[y[i]]]++;
  }
  for (int c = 0; c < 32; c++)
    for (int j = 0; j < 256 + G; j++) ts[j] += zc[c][j];
  int A0 = 0;
  for (int j = 0; j < 256 + G; j++) {
    int t = ts[j];
    if (j == 256) A0 = A;
    if (t < 12 || t > 2036 || (j < 256 && h.y[j] < 0)) continue;
    float e = e0[j];
    for (int c = 0; c < 32; c++)
      if (a[c] > 0) e -= a[c] * (zc[c][j] + t / 512.f) / (u[c] + 4);
    g[A] = e / (m + 20);
    C[A][A] = t;
    q_21[A++] = j;
  }
  if (!G) A0 = A;
  if (A0 > 1) {
    int ho = hi_;
    hi_ = 2;
    for (int i = 0; i < 2048; i += 32) {
      alignas(32) VS tmp[32];
      alignas(32) v8i R[32];
      for (int k = 0; k < 32; k++) tmp[k] = hv[y[i + k]];
      rows(tmp, R);
      for (int r = 0; r < 32; r++) {
        v8i z = R[r];
        for (int j = 8; j--; z = _mm256_add_epi8(z, z)) ((u32*)bv[8 * r + j])[i >> 5] = m8(z);
      }
    }
    hi_ = ho;
    for (int p = 0; p < A0; p++)
      for (int r = 0; r < p; r++) {
        int t = 0;
        const u64 *q = bv[q_21[p]], *z = bv[q_21[r]];
        for (int i = 0; i < 32; i++) t += __builtin_popcountll(q[i] & z[i]);
        C[r][p] = t / 2048.f - C[p][p] * C[r][r] / 4194304;
      }
  }
  if (A > A0) {
    ch[0] = 0;
    for (int g_ = 0; g_ < G; g_++) ch[g_ + 1] = ch[g_] + ts[256 + g_], co[g_] = ch[g_];
    for (int i = 0; i < 2048; i++) bk[co[la_[y[i]]]++] = y[i];
    for (int p = A0; p < A; p++) {
      int g_ = q_21[p] - 256;
      if (A0) {
        alignas(32) u16 cg_[256] = {};
        cntB(hv, bk + ch[g_], ts[256 + g_], cg_);
        for (int r = 0; r < A0; r++) C[r][p] = cg_[q_21[r]] / 2048.f - C[p][p] * C[r][r] / 4194304;
      }
      for (int r = A0; r < p; r++) C[r][p] = -C[p][p] * C[r][r] / 4194304;
    }
  }
  for (int p = 0; p < A; p++) C[p][p] = C[p][p] / 2048 * (1 - C[p][p] / 2048) + .01f;
  for (int p = 0; p < A; p++)
    for (int r = p + 1; r < A; r++) {
      float f = C[p][r] / C[p][p];
      g[r] -= f * g[p];
      for (int c = r & ~7; c < A; c += 8) sp_(C[r] + c, _mm256_fnmadd_ps(V(f), la(C[p] + c), la(C[r] + c)));
    }
  for (int p = A; p--;) {
    float t = g[p];
    for (int c = p + 1; c < A; c++) t -= C[p][c] * g[c];
    g[p] = t / C[p][p];
    int j = q_21[p];
    hu_[rev][j > 255][s / 10][perm_[j < 256 ? h.y[j] : lyA[s][j - 256]]] += clamp(g[p], -3.f, 3.f);
  }
}
const char *WQ[] = {"DFBLJKPSPX[OepjGJOLQO,-6uYosW>SUTNOTC81NRSOPFMLJMMPMHJLQROQKPQONNPMPQ^fVf_k@E\\TLbVPOi}MQD\\",
                    "8I7LJHRSO^ZTm~eIJMNOO747rYbn]HVRTMQST@?PPPTMIKNFKJRHGJHNPSOKSQOQQPMQO`fQdVqCOYXU^UOOfxMDMU",
                    "@HJMLLRSPa\\VitdILPNOS609g_dr_CTQPOPTIA9OQQRPKMMHJLPIGJKPPRSLPRSPNOMPP^dRR]_L@_VRdWPOOOOOOO"},
           *WS = *WQ;
int gl[MX + 1], gs[MX + 2], st_[MX + 1], q_13[MX + 1], oa[MX + 1], c1st[MX + 1];
VS* ch_c1;
XS* ch_x1;
u8* ch_pr;
AVXF int chAll(int ng, u64* q4, u64* a4_, bool rev, float rm, float i2, int& bv) {
  int m = 0;
  const VS* __restrict c0_ = q_22;
  VS* __restrict c1 = ch_c1;
  XS* __restrict q_18 = ch_x1;
  u8* __restrict pr = ch_pr;
  u32* __restrict htp = ht;
  u8* __restrict hp = hp_;
  struct alignas(32) CB {
    XS za[72], q_30[72];
    int sa[72], wa[72];
    u32 ta[72], ia[72];
  };
  static CB B_;
  v8i K_ = lA_(q4), N0 = S32(-1), o0 = Z0();
  for (int g = 0; g < ng; g++) {
    int y = gl[g], i0 = oa[y], i1 = min(st_[y], i0 + min(65535, BX - 1 - m));
    gs[g] = m;
    const short* wi = WI[y];
    int dy = q_13[g] < 0 ? -32000 : (int)rintf(max(-32000.f, (rf[y] - rm + cl[y]) * i2)) - mvI,
        q_55 = (int)rintf(cD[y] * ua * i2 * 16384), da = (int)rintf((rev ? dP[y] : dO[y]) / ua);
    u32 zh = zb[y];
    alignas(32) u64 a4[4] = {0, 0, 0, 0};
    if (q_13[g] >= 0) a4[q_13[g] >> 6] = 1ULL << (q_13[g] & 63);
    v8i b0 = lA_(a4), n0 = S32(-1);
    int lg = 8;
    while ((1 << lg) < 2 * (i1 - i0)) lg++;
    memset(htp, 0, 4 << lg);
    u32 hm = (1u << lg) - 1;
    c1st[g] = o2_[i0] >> 27;
    int g0_ = m;
    v8i Dy = S32(dy), Cc = S32(q_55), Da = S32(da), Zh = S32(zh << 9), Y_ = S32(y), LA = S32(511), Hm = S32(hm),
        R_ = _mm256_set1_epi64x(8192), Lo = S32(65535), Bv = S32(bv);
    for (int i = i0; i < i1; i += 64) {
      int c = min(64, i1 - i);
      CB* __restrict bp = &B_;
      for (int j = 0; j < c; j++) {
        int s = bp->sa[j] = o2_[i + j] >> 9 & 262143;
        XS z = cz[s];
        bp->za[j] = z;
        __builtin_prefetch(c0_ + s);
        bp->wa[j] = wi[z.hl & 511];
      }
      for (int j = c; j & 7; j++) bp->za[j] = bp->za[0], bp->wa[j] = bp->wa[0];
      for (int j = 0; j < c; j += 8) {
        v8i A = lA_(bp->za + j), B2 = lA_(bp->za + j + 4);
        v8i va = _mm256_permute4x64_epi64(f2i(_mm256_shuffle_ps(c2f(A), c2f(B2), 0x88)), 0xD8),
            hl = _mm256_permute4x64_epi64(f2i(_mm256_shuffle_ps(c2f(A), c2f(B2), 0xDD)), 0xD8);
        v8i ac = _mm256_srai_epi32(va, 16), p0 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(ac, Cc), R_), 14),
            p1 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(ac, 32), Cc), R_), 14),
            pd = _mm256_blend_epi32(p0, _mm256_slli_epi64(p1, 32), 0xAA);
        v8i v = _mm256_max_epi32(
            S32(-32000),
            _mm256_sub_epi32(
                _mm256_add_epi32(_mm256_add_epi32(_mm256_srai_epi32(_mm256_slli_epi32(va, 16), 16), lA_(bp->wa + j)),
                                 Dy),
                pd));
        v8i a2 = _mm256_max_epi32(S32(-32767), _mm256_min_epi32(S32(32767), _mm256_add_epi32(ac, Da))),
            lo = ((v & Lo) | _mm256_slli_epi32(a2, 16)), h9 = (an_(LA, hl) ^ Zh), h = _mm256_srli_epi32(h9, 9),
            hi = (h9 | Y_);
        Bv = _mm256_max_epi32(Bv, v);
        v8i u0 = _mm256_unpacklo_epi32(lo, hi), u1 = _mm256_unpackhi_epi32(lo, hi);
        sA_(bp->q_30 + j, _mm256_permute2x128_si256(u0, u1, 0x20));
        sA_(bp->q_30 + j + 4, _mm256_permute2x128_si256(u0, u1, 0x31));
        sA_(bp->ia + j, (h & Hm));
        sA_(bp->ta + j, _mm256_slli_epi32((_mm256_srli_epi32(h, 8) | S32(32768)), 16));
      }
      for (int j = 0; j < c; j++) {
        u32 t_ = bp->ta[j];
        u32& e = htp[bp->ia[j]];
        int s = bp->sa[j];
        v8i v0 = ((lA_(c0_ + s) & K_) | b0);
        n0 = (n0 & v0);
        o0 = (o0 | v0);
        if (__builtin_expect((e ^ t_) < 65536, 0)) {
          int q = g0_ + (e & 65535);
          if (bp->q_30[j].q_9 > q_18[q].q_9) {
            sA_(c1 + q, v0);
            memcpy(q_18 + q, bp->q_30 + j, 8);
            memcpy(pr + 3 * q, &s, 2);
            pr[3 * q + 2] = s >> 16;
            if (__builtin_expect(hp != 0, 0)) hp[q] = o2_[i + j] >> 27;
          }
          continue;
        }
        e = t_ | (m - g0_);
        sA_(c1 + m, v0);
        u64 z;
        memcpy(&z, bp->q_30 + j, 8);
        memcpy(q_18 + m, &z, 8);
        memcpy(pr + 3 * m, &s, 4);
        if (__builtin_expect(hp != 0, 0)) hp[m] = o2_[i + j] >> 27;
        m++;
      }
    }
    {
      alignas(32) int q[8];
      sA_(q, Bv);
      for (int k = 0; k < 8; k++) bv = max(bv, q[k]);
    }
    sA_(ga + g, n0);
    N0 = (N0 & n0);
  }
  sA_(q4, N0);
  sA_(a4_, o0);
  return m;
}
AVXF bool beam(int BW, double tend, bool rev, int takeL, int* q_46, double& bF) {
  bool hon = takeL && hf_;
  if (hon) memcpy(hr_, hu_[rev], sizeof hr_);
  full_ = 1;
  freeT(rev);
  pa = (u8*)Kp;
  if (!zb[0]) {
    for (auto& z : zb) z = rnd32() >> 9;
    for (int b = 0; b < 8; b++) BT[b] = S8((1 << b));
    for (int x = 0; x < 256; x++) {
      int j = 0;
      for (int r = 0; r < 8; r++)
        if (x >> r & 1) PK[x] |= (u64)r << 8 * j++;
      PK32[x] = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(PK + x)));
    }
  }
  tails(rev);
  arcTails(rev);
  U8 = (float)max(T, genv("UMIN", 4) / refQG) / 8;
  I8 = 1 / U8;
  orInit();
  float i2 = 32 * I8;
  static int mh[MX + 3], ml[MX];
  memset(mh, 0, sizeof mh);
  for (int x = 0; x < N; x++) mh[(rev ? Lw[x] : Rw[x]) + 1]++;
  for (int p = 0; p < N + 1; p++) mh[p + 1] += mh[p];
  for (int x = 0; x < N; x++) ml[mh[rev ? Lw[x] : Rw[x]]++] = x;
  memset(mf, 0, sizeof mf);
  for (int y = 0; y < MX; y++) sl_[y] = -1, sd_[y] = 0;
  for (int x = 0; x < 256; x++) ys_[x] = -1;
  WM = rev ? WT : W;
  dH = rev ? sH : pH;
  dA = rev ? sA : pA;
  cD = rev ? dO : dP;
  hi_ = 1;
  mvI = 0;
  memset(dp, 0, sizeof dp);
  {
    float m = 0;
    for (int y = 0; y < N; y++) m = max(m, (float)(rev ? Pv[y] : Ov[y] * ic));
    ua = m * 64 / 32767;
    for (int i = 0; i < 5; i++) hb_[i].vp = hb_[i].v;
  }
  VS *c0 = V1, *c1 = V2;
  XS *x0 = X1, *q_18 = X2;
  int nc = 1, ng = 1, ntop = 1, tg[8] = {0}, m = 0;
  gl[0] = N;
  gs[0] = 0;
  gs[1] = 1;
  memset(V1, 0, 32);
  X1[0] = {0, 0, (u32)N};
  ga[0] = V1[0];
  u64 q_34[8] = {}, oo[8] = {};
  double t0 = now();
  if (t0 > 4.45) return 0;
  BW = min(BW, BM);
  int BW0 = BW;
  if (cps > 0) BW = (int)max(60.0, min((double)BW, (tend - t0) / (cps * N)));
  ll work = 0;
  float q_7 = 1e30f, dr = .1f;
  for (int step = 1; step <= N; step++) {
    int p = rev ? N + 1 - step : step, q_ = rev ? p - 1 : p + 1;
    float rm = prep(p, q_, rev ? N : 1);
    float lu_ = 2.f * step / N, t_ = (float)T;
    int k_ = lu_ >= 1;
    auto iw = [&](int j) { return ((1 - lu_ + k_) * WS[3 * j + k_] + (lu_ - k_) * WS[3 * j + k_ + 1] - 79) / 40.f; };
    for (int j = 0; j < 28; j++) cw[j] = iw(j);
    float hg_[2] = {.8f * (1 + iw(28)), .8f * (1 + iw(29))};
    alignas(32) static float o_[MW], B_[MX], F_[MX];
    deA(o_, un, N, t_);
    memset(B_, 0, N * 4);
    memset(F_, 0, N * 4);
    q_22 = c0;
    cx = x0;
    q_43(nc);
    if (step % 32 == 1) {
      if (step == 1 && rev) trM(LK, LKT);
      const float *Vm = rev ? WT : W, *Cm = rev ? W : WT, *KL = rev ? LKT : LK;
      int p0_ = rev ? p - 31 : p, p1_ = p0_ + 31;
      static u8 ac_[MX + 1];
      memset(ac_, 0, N + 1);
      for (int y = 0; y < N; y++)
        if (!sd_[y] && Rw[y] >= p0_ && Lw[y] <= p1_) ac_[y] = 3;
      for (int g = 0; g < ng; g++) ac_[gl[g]] |= 1;
      for (int y = 0; y <= N; y++)
        if (ac_[y]) {
          if (ac_[y] & 1)
            for (int x = 0; x < n8; x += 8) {
              int e = y * MX + x;
              sp_(WX + e, la(Vm + e) + V(t_) * (V(cw[23]) * la(LG[0] + e) + V(cw[24]) * la(KL + e) +
                                                V(cw[25]) * la(LG[1] + e) + V(cw[26]) * la(LG[2] + e)));
            }
          if (ac_[y] & 2) {
            for (int x = 0; x < n8; x += 16) {
              int e = y * MX + x;
              auto q_ = [&](int d) AIL {
                return _mm256_cvtps_epi32(
                    vmin(V(32000), vmax(V(-32000), (la(Cm + e + d) + V(t_ * cw[27]) * la(LG[3] + e + d)) * V(i2))));
              };
              sU_(WI[y] + x, _mm256_permute4x64_epi64(_mm256_packs_epi32(q_(0), q_(8)), 0xD8));
            }
            WI[y][N] = 0;
          }
        }
      WM = WX;
      memset(a13s_, 0, sizeof a13s_);
    }
    if (ESP && N > 200 && nP) {
      for (int k = 0; k < nP; k++)
        if (a13s_[k] != 0) {
          int l_ = rev ? pj_[k] : pi_[k], a_ = rev ? pi_[k] : pj_[k];
          WX[l_ * MX + a_] -= a13s_[k];
          a13s_[k] = 0;
        }
      if (p < N + rev && p > rev) {
        for (int k = 0; k < nP; k++) {
          int j = tcK_[k];
          if (j < 0) continue;
          int l_ = rev ? pj_[k] : pi_[k], a_ = rev ? pi_[k] : pj_[k];
          if (mu[p][a_] > 1e-12f) {
            float pr_ = rev ? pR[p - 1][j] : pR[p][j];
            float hx = min(.85f, pr_ / mu[p][a_]);
            if (hx > .05f) {
              float bon = t_ * min(1.5f, -logf(1.f - hx));
              a13s_[k] = bon;
              WX[l_ * MX + a_] += bon;
            }
          }
        }
      }
    }
    for (int a = 0; a < nA; a++) {
      int u = rev ? av[a] : au[a], w = rev ? au[a] : av[a];
      float l = t_ * lA[q_][a];
      sw[u] += l + un[w] - t_ * lZ[a];
      sw[w] -= l;
      B_[w] += 1 - ps_[u];
      F_[u] += o_[w];
    }
    static float l2_[MW], lr_[MW];
    for (int x = 0; x < N; x++) {
      float c = clamp(ps_[x], .02f, .98f), e = clamp(o_[x], .02f, .98f);
      l2_[x] = c;
      lr_[x] = e * (1 - c) / (c * (1 - e));
    }
    dlA(l2_, l2_, N, 1 / .6931471805599453);
    dlA(lr_, lr_, N);
    for (int x = 0; x < N; x++) {
      float q = o_[x], s = ps_[x], d = q - s, z = clamp((rev ? Ey[x] - p : p - Ey[x]) / Sy[x], -2.5f, 2.5f);
      float a = 0;
      for (int j = 0; j < 7; j++) a += cw[16 + j] * fx_[j][x];
      sw[x] += t_ * (a + cw[5] * z + cw[6] * (z * z - 1) + cw[7] * (4 * q * (1 - q) - .5f) + cw[8] * d +
                     cw[9] * 2 * d * fabsf(d) - cw[10] * min(0.f, l2_[x] + 1) + cw[11] * lr_[x] +
                     cw[12] * (s > 0 && s < 1 ? s - .5f : 0) + cw[13] * z * (fx_[0][x] + fx_[1][x]) +
                     cw[14] * min(3.f, B_[x]) + cw[15] * min(3.f, F_[x]));
    }
    VS* sv_v = 0;
    if (hon) {
      int l = step - 1;
      if (hw_ && l % 10 == 0) {
        if (l > 40) hind2(l - 40, nc, rev);
        if (l && l < N - 40) {
          HS& h = hb_[l / 10 % 5];
          h.n = nc;
          memcpy(h.y, ys_, 1024);
          memcpy(h.c, hc_, nc);
          sv_v = h.vp;
          h.vp = c0;
        }
      }
      float z = min((N - 41) / 10 * 1.f, max(1.f, step / 10.f)), f = z - (int)z,
            v = min(1.f, 1 - (step - (N - 41) / 10 * 10) / 28.f);
      for (int x = 0; x < N; x++) {
        auto a = [&](int k) {
          const float* q = hr_[k][(int)z] + perm_[x];
          return (float)T * hg_[k] * max(0.f, v) * clamp(q[0] + f * (q[MX] - q[0]), -3.f, 3.f);
        };
        sw[x] += a(0);
        hx_[x] = a(1);
      }
    }
    hp_ = hon && hw_ && step % 10 == 0 ? hc_ : 0;
    for (int x = 0; x < N; x++) sw[x] *= swm * (1 + cw[1]);
    pairLin(p, rev);
    const u8 *A1 = (const u8*)q_34, *O1 = (const u8*)oo;
    nm = 0;
    for (int e = mh[p - 1]; e < mh[p]; e++)
      if (int y = ml[e]; !(BIT(A1, y) & 1)) mf[mn[nm++] = y] = 1, sw[y] = BIT(O1, y) & 1 ? cl[y] : 0;
    prep2(p, rev, rm, A[p + 1] - A[p], P[p + 1] - P[p]);
    if (hon)
      for (int y = 0; y < N; y++) Rv[y] += hx_[y];
    if (nz_ > 0)
      for (int y = 0; y < N; y++) Rv[y] += nz_ * (float)T * (rnd32() * 2.33e-10f - .5f);
    pairSplit(p, rev, A1, O1);
    int c_ = 0;
    for (int y = 0; y < N; y++)
      if (Rv[y] > -1e28f) {
        bool z = BIT(A1, y) & 1;
        pb[y] = c_;
        for (int e = dH[y]; e < dH[y + 1]; e++) {
          int u = dA[e];
          z |= !(BIT(O1, u) & 1);
          if (!(BIT(A1, u) & 1)) pl[c_++] = sn(u);
        }
        pe[y] = c_;
        if (z) Rv[y] = -1e30f;
      }
    y0_ = N;
    y1_ = 0;
    for (int y = 0; y < N; y++)
      if (Rv[y] > -1e28f) y0_ = min(y0_, y), y1_ = y + 1;
    y0_ &= ~7;
    // best score from the 8 best states, cut distance from the last layers
    mx_ = -1e30f;
    for (int i = 0; i < ntop; i++) {
      int g = tg[i];
      sums(g, gs[g], gs[g] + 1);
      mx_ = best1(gs[g], gl[g], mx_);
    }
    if (mx_ < -1e29f) {
      for (int g = 0; g < ng; g++) {
        sums(g, gs[g], gs[g + 1]);
        for (int i = gs[g]; i < gs[g + 1]; i++) mx_ = best1(i, gl[g], mx_);
      }
      if (mx_ < -1e29f) return 0;
    }
    int n = 0, cap = BW > 9000 ? BW / 2 * 5 : BW * 5;
    float D0 = 60 * (float)T, DX = 95 * min(6.f, (32700 + mvI) / 4064.f) * U8;
    float D = 0, dm = 0;
    double ne = 0;
    for (int tr = 0;; tr++) {
      n = 0;
      bool pre = q_7 < 1e29f && !tr;
      D = min(DX, pre ? q_7 : tr == 1 && dm > 0 ? 1.6f * dm : q_7 < 1e29f ? DX : D0);
      dm = D;
      all_ = tr > 1 && q_7 < 1e29f;
      u_ = max(U8, D / 95);
      iu_ = 1 / u_;
      Q_ = D >= DX ? 127 : (int)(D * iu_ + .5f);
      int ne_ = 0;
      for (int y = 0; y < N; y++) {
        e0[y] = ne_;
        if (Rv[y] > -1e28f) {
          for (int e = 0; e < eN[y]; e++) {
            int w = (int)rintf(eW[y][e] * iu_), s = sn(eO[y][e]);
            if (w) eR[ne_] = s >> 3, eM[ne_] = BT[s & 7], eV[ne_++] = S8(max(-127, min(127, w)));
          }
          while (ne_ == e0[y] || ne_ & 3) eR[ne_] = 32, eM[ne_] = BT[0], eV[ne_++] = Z0();
        }
      }
      e0[N] = ne_;
      // the groups come in scattered order; after every 16th part of the states the distance D of the cut is corrected towards TA*BW candidates (their number grows like D^EL)
      int sp = max(1, (int)(.618 * ng)), sn_ = 0, nx_ = nc / 16;
      while (__gcd(sp, ng) > 1) sp++;
      ne = 0;
      for (int q = 0, g = 0; q < ng; q++, g = (g + sp) % ng) {
        const float* z_ = WM + gl[(g + sp) % ng] * MX;
        for (int k = y0_; k < y1_; k += 16) __builtin_prefetch(z_ + k);
        sums(g, gs[g], gs[g + 1]);
        int n0 = n;
        n = expand(g, gl[g], gs[g], gs[g + 1], n, cap);
        ne = n < n0 ? n : ne + n - n0;
        sn_ += gs[g + 1] - gs[g];
        if (pre && sn_ >= nx_ && q < ng - 1) {
          nx_ = sn_ + nc / 16;
          double r = min(4.0, max(.25, 1.12f * BW * sn_ / (max(1.0, ne) * nc)));
          r = pow(r, sn_ / (sn_ + .1 * nc));
          ne *= r;
          D *= (float)pow(r, 1 / 3.8f);
          dm = max(dm, D);
          Q_ = max(1, min(127, (int)(D * iu_ + .5f)));
        }
      }
      if (tr > 1 || n >= .7 * min(BW, nc * 2) || (q_7 > 1e29f && D >= D0)) break;
      tr += !tr && Q_ > 120;
    }
    liN_ = n;
    if (!n) return 0;
    hist();
    if (step == N) {
      int q_5[33] = {0};
      for (int b = 0; b < 32; b++) q_5[b + 1] = q_5[b] + bn[b];
      for (int j = 0; j < n; j++) {
        int k = q_5[li_[j] >> 27]++;
        if (k < 2048) ch[k] = li_[j];
      }
      nc = min(n, 2048);
      break;
    }
    // candidates by agent, best classes first, as many as give BW different states. cy counts also what was thrown away for lack of room: count again then
    int wt = (int)min(BX - 2.f, BW / (1 - dr)), q_5 = 0, q_37 = 0, h0 = hi_;
    float dc = 0;
    int bc = 32, e1 = n;
    for (int b = 0; b < 32; b++) {
      int k = min(bn[b], wt - q_37);
      q_37 += k;
      if (q_37 >= wt) {
        full_ = 0;
        dc = 4 * (b + (float)k / bn[b]) * u_;
        bc = b;
        if (k < bn[b]) {
          v8i v = S32(b);
          int z = 0, j = 0;
          for (; j + 8 <= n; j += 8) {
            int c = __builtin_popcount(mk(c2f(_mm256_cmpeq_epi32(_mm256_srli_epi32(lU_(li_ + j), 27), v))));
            if (z + c > k) break;
            z += c;
          }
          for (; j < n; j++)
            if ((int)(li_[j] >> 27) == b && z++ == k) break;
          e1 = j;
        }
        break;
      }
    }
    // places by agent, then class; what lies beyond the cut goes into a spare area
    for (int y = 0; y < N; y++) {
      const u32* q = c3_ + 32 * y;
      u32* p = ps2 + 32 * y;
      oa[y] = q_5;
      for (int c = 0; c < 32; c++) {
        if (c <= bc)
          p[c] = q_5, q_5 += q[c];
        else
          p[c] = BC + 64;
      }
      cy[y] = q_5 - oa[y];
    }
    for (int j = 0; j < e1; j++) {
      u32 d = li_[j];
      o2_[ps2[cell(d)]++] = d;
    }
    for (int y = 0; y < N; y++) {
      st_[y] = bc < 32 ? (int)ps2[32 * y + bc] : oa[y] + cy[y];
      if (bc < 32) ps2[32 * y + bc] = BC + 64;
    }
    if (bc < 32)
      for (int j = e1; j < n; j++) {
        u32 d = li_[j];
        o2_[ps2[cell(d)]++] = d;
      }
    if (dc > 0 || q_7 < 1e29f) {
      float d = q_7 < 1e29f && n < cap ? D * (float)pow(min(8.0, max(.2, 1.12f * BW / max(1.0, ne))), 1 / 3.8f) : dc;
      q_7 = min(760 * U8, q_7 > 1e29f ? 1.05f * d : .5f * (q_7 + d));
    }
    work += nc;
    // free the slots of settled agents, give slots to agents that enter now; the charges of the agent placed last wait for the sums of the next layer
    alignas(32) u64 q4[4] = {~0ULL, ~0ULL, ~0ULL, ~0ULL}, a4[4];
    int f = 0, nd = 0, bv = -40000;
    m = ng = 0;
    for (int y = 0; y < N; y++)
      if (st_[y] > oa[y]) gl[ng++] = y;
    for (int g = 0; g < ng; g++) {
      int y = gl[g];
      dp[g] = nd;
      for (int d = 0; d < nCh[y]; d++) {
        int w = (int)rintf(cq[cgK[y][d]] * I8);
        for (; w;) {
          int a = max(-127, min(127, w));
          dS[nd] = sn(cgO[y][d]);
          dW[nd++] = (i8)a;
          w -= a;
        }
      }
    }
    dp[ng] = nd;
    for (int s = 0; s < 256; s++)
      if (int y = ys_[s]; y >= 0 && sd_[y]) q4[s >> 6] &= ~(1ULL << (s & 63)), ys_[s] = sl_[y] = -1;
    for (int g = 0; g < ng; g++)
      if ((q_13[g] = sl_[gl[g]]) < 0) {
        while (f < 256 && ys_[f] >= 0) f++;
        if (f < 256) ys_[q_13[g] = f] = gl[g];
      }  // no slot left: the states of this group get a very low value and die in the next layer
    ch_c1 = c1;
    ch_x1 = q_18;
    ch_pr = pa + 3LL * BX * step;
    m = chAll(ng, q4, a4, rev, rm, i2, bv);
    gs[ng] = m;
    mvI = bv;
    dr = .5f * dr + .5f * (1 - m / (float)max(1, q_37));
    for (int g = 0; g < ng; g++) sl_[gl[g]] = q_13[g];
    for (int s = 0; s < 256; s++)
      if (int y = ys_[s]; y >= 0) {
        if (q4[s >> 6] >> (s & 63) & 1)
          sd_[y] = 1, q_34[y >> 6] |= 1ULL << (y & 63);
        else if (!(a4[s >> 6] >> (s & 63) & 1))
          ys_[s] = sl_[y] = -1;
      }
    memcpy(oo, q_34, 64);
    hi_ = 1;
    for (int s = 0; s < 256; s++)
      if (int y = ys_[s]; y >= 0) oo[y >> 6] |= 1ULL << (y & 63), hi_ = max(hi_, 1 + (s >> 7));
    hi_ = max(hi_, h0);
    for (ntop = 0; ntop < min(8, ng); ntop++) {
      int b = -1;
      for (int g = 0; g < ng; g++)
        if (c1st[g] < 200 && (b < 0 || c1st[g] < c1st[b])) b = g;
      if (b < 0) break;
      tg[ntop] = b;
      c1st[b] = 999;
    }
    lyN[step] = ng;
    for (int g = 0; g < ng; g++) lyA[step][g] = gl[g], lyS[step][g] = gs[g];
    swap(c0, c1);
    if (sv_v) c1 = sv_v;
    swap(x0, q_18);
    nc = m;
    if ((step & 7) == 0 && work > 2 * BW0) {
      double nw_ = now();
      if (nw_ > 4.45) return 0;
      double c = max(1e-11, (nw_ - t0) / work);
      BW = (int)max(60.0, min((double)BW0, (tend - now()) / (c * (N - step))));
    }
  }
  cps = (now() - t0) / max(1LL, work);
  static int w[MX + 2], o[MX + 2];
  bF = -1e300;
  for (int i = 0; i < min(nc, takeL ? 2048 : 64); i++) {
    static int lk[MX + 1];
    int k = ch[i] >> 9 & 262143;
    w[rev ? 1 : N] = ch[i] & 511;
    if (!i) fill(lk, lk + N + 1, -1);
    for (int s = N - 1; s && lk[s] != k; s--) {
      lk[s] = k;
      w[rev ? N + 1 - s : s] = lyA[s][upper_bound(lyS[s], lyS[s] + lyN[s], k) - lyS[s] - 1];
      memcpy(&k, pa + 3LL * (BX * (ll)s + k), 4);
      k &= 262143;
    }

#ifdef LOCAL
    {
      static int se[MX];
      static int sq = 0;
      sq++;
      for (int p = 1; p <= N; p++) {
        if (se[w[p]] == sq) {
          fprintf(stderr, "NOT A PERMUTATION: agent %d twice\n", w[p]);
          _Exit(7);
        }
        se[w[p]] = sq;
      }
    }
#endif
    if (i < takeL) lTake(w, rev);
    for (int p = 1; p <= N; p++) o[p] = perm_[w[p]];
    double F = evalF(o);
    if (F > bF) bF = F, memcpy(q_46 + 1, w + 1, sizeof(int) * N);
  }

  return bF > -1e17;
}
// The plan of one run: prices from the current order, two small beams, then wide beams in both directions at falling tau until the time is over
#pragma GCC optimize "O2"
// new numbering = the order o, so that likely neighbours get neighbouring numbers; prices and arc data move along
void renum(int* o) {
  locV2_.clear();
  static int q_53[MX], iv[MX], mp[MX];
  static double t[MX];
  static float d[MX][MW];
  memcpy(q_53, perm_, sizeof q_53);
  memcpy(ord_ + 1, o + 1, sizeof(int) * N);
  reindex();
  for (int i = 0; i < N; i++) iv[perm_[i]] = i;
  for (int i = 0; i < N; i++) mp[i] = iv[q_53[i]];
  for (double* a : {lamb, stp, pv}) {
    for (int i = 0; i < N; i++) t[mp[i]] = a[i];
    memcpy(a, t, sizeof(double) * N);
  }
  memcpy(d, adT, sizeof d);
  for (int i = 0; i < N; i++) memcpy(adT[mp[i]], d[i], sizeof d[i]);
  for (int a = 0; a < nA; a++) au[a] = mp[au[a]], av[a] = mp[av[a]];
  memcpy(o + 1, ord_ + 1, sizeof(int) * N);
}
int again = 0;
#ifdef LOCAL
double PT(double F) { return 100 * exp(F) / (Qsum + 100. * (N - 1)); }
#endif
bool rounds(double w, float sm, double tend) {
  bool f6 = ag_ > 15 && ag_ < 42;
  ESP = (N >= 450 && ag_ < 15) ? 1 : f6 ? 2 : (ag_ >= 42 && N > 200 && eqN_) ? 4 : 0;
  locV2_.clear();
  hf_ = N >= 100;
  memset(hu_, 0, sizeof hu_);
  swm = sm;
  CM = f6 ? 5 : 0;
  int B1 = (int)genv("B1", fa7 == 2   ? 3000
                           : fa7 == 4 ? 2400
                                      : 4000),
      I2 = (int)genv("I2", fa7 == 4 ? 19 : 30),
      I3 = (int)genv("I3", ESP & 1    ? 12
                           : fa7 == 4 ? 16
                                      : 30);
  if (ag_ >= 42) PAM = .19f;
  u32 q_52 = _mm_getcsr();
  _mm_setcsr(q_52 | 0x8040);
  memcpy(ord_ + 1, bestOrd + 1, sizeof(int) * N);
  reindex();
  bestF = bval(curF, curC);
  ic = curC <= B ? invB : ibl;
  cps = 0;
  static int o1[MX + 2], o2[MX + 2];
  memcpy(o1 + 1, ord_ + 1, sizeof(int) * N);
  lCnt = 0;
  lTake(ord_);
  double F1 = bestF, bb = -1e300;
  double F0_ = bestF;
  int bd = 0;
  bool q_0 = 1;
  setRef(o1, 12);
  double bG = 0;
  // prices that ran away start again from temperature 14
  for (double t0 = again > 1 ? 14 : 10, q_32 = (w + 1) / 10;; t0 = 14, q_32 = (w + 1) / 14, reindex()) {
    initPL();
    gN[0] = gN[1] = 0;
    gS[0] = -1;
    q_0 = 1;
    for (int s = 0; s < 5; s++)
      if (q_0) {
        q_0 = stage(t0 * pow(q_32, s * .25),
                    s == 4 ? (int)genv("I1", ESP & 1    ? 20
                                             : fa7 == 4 ? 25
                                                        : 30)
                           : (ESP & 1 ? 4 : 6),
                    s == 4, tend - .25);
        if (q_0 && s < 4) setW(fixG(0, walkG()));
      }
    if (t0 > 10 || tOut_ || (q_0 && rmsv < .4)) break;
  }
  WS = WQ[f6 ? 1 : ag_ < 15 && N >= 450 ? 2 : 0];
  bool q_3 = !again && one0;
  bool WR_ = !(fa7 || again || f6);
  double q = nPs / (double)N;
  bool hot = 0;
  static double lg[MX];
  static vector<float> mg, mh;
  double cool = 1;
  bool gd = !q_3 && !f6;  // the last good prices (by agent) and arc messages
  auto keep = [&] {
    if (gd) {
      for (int i = 0; i < N; i++) lg[perm_[i]] = lamb[i];
      mg.assign(LU[0], LU[0] + nA * MW);
      mh.assign(LV[0], LV[0] + nA * MW);
    }
  };
  auto back = [&] {
    for (int i = 0; i < N; i++) lamb[i] = lg[perm_[i]], stp[i] = .3, pv[i] = 0, memset(adT[i], 0, sizeof adT[i]);
    copy(mg.begin(), mg.end(), LU[0]);
    copy(mh.begin(), mh.end(), LV[0]);
    for (int a = 0; a < nA; a++) {
      int u = au[a], v = av[a];
      for (int q = Lw[v] & ~7; q <= (Rw[v] | 7); q++) adT[v][q] += LV[a][q];
      for (int q = Lw[u] & ~7; q <= (Rw[u] | 7); q++) adT[u][q] += LU[a][q];
    }
  };
  if (WR_ && q_0) {
    hot = rmsv > .055;
    w = q < .1 && rmsv < .03 ? 1 : hot ? 8.5 : max(3.6, min(6.5, w + 1 - (1.35 - q) * 10));
    if (w < 1.5) q_0 = stage(3, 10, 0, tend - .25), keep();
    keepLoc_ = (ESP & 1) || w >= .75 * tl;
    auto f = [&] { return stage(w, 20, 1, tend - .25) && (hot || rmsv < .2); };
    q_0 = q_0 && (f() || (w < 1.5 && gd && (back(), w = 2, f())));
    keepLoc_ = 0;
  }
#ifdef LOCAL
  if (getenv("TRC"))
    fprintf(stderr, " [pairs/N %.2f rms %.3f T %.1f @%.2f] [%d clo %.1f ms]", q, rmsv, w, now(), nc_,
            nc_ ? 1e3 * tc_ / nc_ : 0.);
#endif
  double bR = -1e300;
  auto go = [&](int W, int d) {
    double F = -1e300;
    if (q_0 && beam(W, tend, d, 300, o2, F)) {
      if (F > bb) {
        bb = F;
        bd = d;
      }
      if (F > bR) {
        bR = F;
        bG = 0;
        for (int p = 1; p <= N - 1; p++) bG += S0[perm_[o2[p]] * MX + perm_[o2[p + 1]]];
      }
      if (F > F1) F1 = F, memcpy(o1 + 1, o2 + 1, sizeof(int) * N);
    }
#ifdef LOCAL
    if (getenv("TRC"))
      fprintf(stderr, " (%d clo %.1f ms rms %.3f @%.2f)", nc_, nc_ ? 1e3 * tc_ / nc_ : 0., rmsv, now()),
          fprintf(stderr, " %d%c %.4f @%.2f %.0fns", W, d ? 'b' : 'f', PT(F), now(), cps * 1e9);
#endif
  };
  if (q_3)
    hw_ = 1, go((int)max(60.0, min((f6 ? 8e3 : 4e4), 32e3 * (tend - now()))), 0);
  else
    go(B1, 0), go(B1, 1), cps = 0;
  if ((q_3 || !f6) && again < 2 && bb < F0_ - .003) q_0 = 0;
  keep();
  for (int r = q_3 * 2; q_0; r += 1 + q_3) {
    if (r == 2 && gd && w > 2 && cool == 1) cool = genv("CO", .8);
    double e = cps * N * BM, tl = tend - now();
    if (tl < (q_3 * r > 2 ? (f6 ? .45 : .6) : .45) * e || (q_3 && r > (f6 ? 6 : 4))) break;
    if (!(r & 1) && !(q_3 && f6 && r < 3)) {
      double q = bR > -1e17 ? fixG(1, bG) : 0;
      bR = -1e300;
      renum(o1);
      if (q > 0) setW(q);
      setRef(o1, r ? 8 : 12);
      q_0 = WR_ ? stage(hot ? w : w * cool,
                        hot ? 60
                        : r ? I3
                            : I2,
                        1, tend - .1)
                : stage(r ? max(genv("TN", fa7 == 2   ? 3.3
                                           : fa7 == 4 ? 3.8
                                                      : 4.4),
                                w - (q_3 || f6 ? 0 : .4) * r)
                          : w,
                        r ? I3 : I2, 1, tend - .1);
      if (gd && q_0) {
        double t = T * refQG, l = t < 1.5 ? genv("RC", .2) : genv("RL", .12);
        if (rmsv > l) {
          if (cool < 1) t = w;
          cool = .9999;
          for (int z = 0; z < 4 && q_0 && rmsv > l; z++) {
            if (z) t *= 1.5;
            back();
            q_0 = stage(1.5 * t + 1.5, 10, 0, tend - .1) && stage(t, 20, 1, tend - .1);
          }
          w = t;
        }
        if (q_0 && rmsv <= l)
          keep();
        else {
          q_0 = 0;
          break;
        }
      }
    }
    nz_ = r > 1 + q_3 * 2 && !(q_3 && f6) ? 2 : 0;
    hw_ = !q_3 || r < (f6 ? 6 : 4);
    go(q_3 && f6 && r < 3 ? 8000 : q_3 && !f6 && r < 4 ? 40000 : BM, q_3 ? r == 2 ? 1 : bd : r & 1 ? !bd : bd);
    if (full_ && r > 1) break;
  }
  nz_ = 0;
  _mm_setcsr(q_52);
  bool tk = F1 > F0_;
  if (gS[0] < -1.4) fixQ = refQG;
  memcpy(ord_ + 1, (tk ? o1 : bestOrd) + 1, sizeof(int) * N);
  reindex();
  double bf = bval(curF, curC);
  if (bf > bestF) {
    bestF = bf;
    memcpy(bestOrd + 1, ord_ + 1, sizeof(int) * N);
  }
  return tk && q_0;
}
AVXF void trM(const float* A, float* B) {
  for (int i = 0; i <= N; i += 8)
    for (int j = 0; j <= N; j += 8) {
      const float* s[8];
      float* d[8];
      for (int k = 0; k < 8; k++) s[k] = A + (i + k) * MX + j, d[k] = B + (j + k) * MX + i;
      t8(s, d);
    }
}
void saveBest() {
  bestF = bval(curF, curC);
  memcpy(bestOrd + 1, ord_ + 1, sizeof(int) * N);
}

// 2048 annealing moves. A function of its own: modes added elsewhere cannot change its machine code
#pragma GCC optimize "O3"
__attribute__((noinline, target("avx2,fma,popcnt"),
               optimize("fp-contract=off"))) void moves(double T, float thrBase, int XS, const int* XT, const int* LX,
                                                        const int (*RL)[4]) {
  for (int n = 0; n < 2048; n++) {
    u64 rr = rnd();
    int a = 1 + (int)((rr >> 44) * N >> 20);
    if ((int)(rr & 255) < XS) {
      int l = LX[(rr >> 16) & 15], p = a, R = XT[(rr >> 8) & 7];
      if (p + l > N + 1) continue;
      int hi = min(N + 1 - l, p + R), lo = max(1, p - R);
      for (int z = 0; z < l; z++) {
        int x = ord_[p + z];
        hi = min(hi, p + (int)sr[p + z]);
        lo = max(lo, p - (int)sl[p + z]);
        auto h = link1[x];
        int v = pos_[h.q_17], w = pos_[h.q_16];
        hi = min(hi, v >= p + l ? v - l : N);
        lo = max(lo, w < p ? w + 1 : 1);
        if (h.more) {
          for (int k = sH[x]; k < sH[x + 1]; k++) {
            int u = pos_[sA[k]];
            if (u >= p + l) hi = min(hi, u - l);
          }
          for (int k = pH[x]; k < pH[x + 1]; k++) {
            int u = pos_[pA[k]];
            if (u < p) lo = max(lo, u + 1);
          }
        }
      }
      u64 r2 = rnd();
      const float* gb = GB + ((r2 >> 16) & 65535);
      float Tf = (float)T;
      __builtin_prefetch(gb + 1000);
      float q_36 = -1e30f, v2 = -1e30f;
      if (hi >= p + l + 1) q_36 = swscan(p + l + 1, hi, p, l, 0, Tf, gb, -1e30f, 0);
      if (lo <= p - l - 1) v2 = swscan(lo, p - l - 1, p, l, 1, Tf, gb + 512, -1e30f, 0);
      if (max(q_36, v2) > Tf * gb[1000]) {
        int q = 0;
        if (q_36 >= v2)
          swscan(p + l + 1, hi, p, l, 0, Tf, gb, q_36, &q);
        else
          swscan(lo, p - l - 1, p, l, 1, Tf, gb + 512, v2, &q);
        if (q) {
          bool q_0 = 1;
          int dd = abs(q - p), i = min(p, q), j = max(p, q);  // blocks U=[i,i+l), V=[j,j+l) swap, middle stays
          for (int z = 0; z < l && q_0; z++) {
            int u = ord_[i + z], w = ord_[j + z];
            if (sr[i + z] < dd || sl[j + z] < dd) q_0 = 0;
            for (int k = sH[u]; k < sH[u + 1]; k++) {
              int t = pos_[sA[k]];
              if (t >= i + l && t < j + l) q_0 = 0;
            }
            for (int k = pH[w]; k < pH[w + 1]; k++) {
              int t = pos_[pA[k]];
              if (t >= i && t < j) q_0 = 0;
            }
          }
          if (q_0) {
            int u0 = ord_[i], u1 = ord_[i + l - 1], w0 = ord_[j], w1 = ord_[j + l - 1];
            double OU = PO[i + l] - PO[i], PU = PI[i + l] - PI[i], OW = PO[j + l] - PO[j], PW = PI[j + l] - PI[j],
                   OM = PO[j] - PO[i + l], PM = PI[j] - PI[i + l],
                   dc = PU * (OM + OW) - OU * (PM + PW) + OW * PM - OM * PW, d;
            if (j == i + l)
              d = (double)W[ord_[i - 1] * MX + w0] + W[w1 * MX + u0] + W[u1 * MX + ord_[j + l]] - ew[i] - ew[j] -
                  ew[j + l];
            else
              d = (double)W[ord_[i - 1] * MX + w0] + W[w1 * MX + ord_[i + l]] + W[ord_[j - 1] * MX + u0] +
                  W[u1 * MX + ord_[j + l]] - ew[i] - ew[i + l] - ew[j] - ew[j + l];
            for (int z = 0; z < l; z++) swap(ord_[i + z], ord_[j + z]);
            rebuild(i, j + l);
            curF += d - dc * invB;
            curC += dc;
            if (bval(curF, curC) > bestF + 1e-9) saveBest();
          }
        }
      }
      continue;
    }
    const float* Wpv = W + ord_[a - 1] * MX;
    u32 pm = passmask(a, thrBase - ew[a], (float)(1.5 * T), XP + ((rr >> 8) & 65535));
    {
      int mxl = min(N - 1, N + 1 - a);
      if (mxl < 16) pm &= (1u << mxl) - 1;
    }
    for (; pm; pm &= pm - 1) {
      int l = __builtin_ctz(pm) + 1, b = a + l;
      float w1 = Wpv[ord_[b]] - ew[a] - ew[b];
      rr = rnd();
      int Rg = RL[l][(rr >> 8) & 3];
      __builtin_prefetch(GB + ((rr >> 16) & 65535) + 1000);
      int cR = min(N + 1, b + Rg), sL = max(1, a - Rg);
      {
        int mr = 1000, ml = 1000;
        for (int p = a; p < b; p++) {
          mr = min<int>(mr, sr[p]);
          ml = min<int>(ml, sl[p]);
          int x = ord_[p];
          auto h = link1[x];
          int v = pos_[h.q_17], w = pos_[h.q_16];
          cR = min(cR, v >= b ? v : N + 1);
          sL = max(sL, w < a ? w + 1 : 1);
          if (h.more) {
            for (int k = sH[x]; k < sH[x + 1]; k++) {
              int q = pos_[sA[k]];
              if (q >= b && q < cR) cR = q;
            }
            for (int k = pH[x]; k < pH[x + 1]; k++) {
              int q = pos_[pA[k]];
              if (q < a && q >= sL) sL = q + 1;
            }
          }
        }
        cR = min(cR, b + mr);
        sL = max(sL, a - ml);
      }
      if (cR > b) cR = limR(b, cR, l);
      if (sL < a) sL = limL(a, sL, l);
      if (cR <= b && sL >= a) continue;
      int x0 = ord_[a], q_18 = ord_[b - 1];
      double OX = PO[b] - PO[a], PX = PI[b] - PI[a];
      float lm = (float)(1 / 1.5);
      float c0 = (float)((double)w1 - lm * min(0.f, w1 + thrBase) + (PO[a] * PX - OX * PI[a]) * ibl),
            al = (float)(-PX * ibl), q_10 = (float)(OX * ibl);
      const float* gb = GB + ((rr >> 16) & 65535);
      float Tf = (float)T, bv = Tf * gb[1000];
      int bs = 0;
      const float *rw = W + q_18 * MX, *cl = WT + x0 * MX;
      bs = pickGap(a, b, cR, sL, rw, cl, c0, al, q_10, Tf, gb, thrBase, lm, bv);
      if (!bs) continue;
      int A_, B_, C_;
      if (bs > b) {
        A_ = a;
        B_ = b;
        C_ = bs;
      } else {
        A_ = bs;
        B_ = a;
        C_ = b;
      }
      int y0 = ord_[B_], y1 = ord_[C_ - 1], n2 = ord_[C_], p2 = ord_[A_ - 1], z0 = ord_[A_], z1 = ord_[B_ - 1];
      double d = (double)W[p2 * MX + y0] + W[y1 * MX + z0] + W[z1 * MX + n2] - ew[A_] - ew[B_] - ew[C_];
      double dc = (PO[C_] - PO[B_]) * (PI[B_] - PI[A_]) - (PO[B_] - PO[A_]) * (PI[C_] - PI[B_]);
      double dF = d - dc * invB;
      int lx = B_ - A_, ly = C_ - B_;
      if (lx <= ly) {
        memcpy(tmpb, ord_ + A_, lx * 4);
        memmove(ord_ + A_, ord_ + B_, ly * 4);
        memcpy(ord_ + A_ + ly, tmpb, lx * 4);
      } else {
        memcpy(tmpb, ord_ + B_, ly * 4);
        memmove(ord_ + A_ + ly, ord_ + A_, lx * 4);
        memcpy(ord_ + A_, tmpb, ly * 4);
      }
      rebuild(A_, C_);
      curF += dF;
      curC += dc;
      if (bval(curF, curC) > bestF + 1e-9) saveBest();
      break;
    }
  }
}
// A beam is weak in its own last layers. The last L places (forward beam) or the first L (backward beam) of the best finished orders with different sets there are solved
// again with their own prices; the other places are one fixed agent x at the end of the small problem
#pragma GCC optimize "O2"
float S_[MX * MX], R_[MX * MX];
double O_[MX], P_[MX];
int lw_[MX], rw_[MX];
vector<int> su_[MX], pr_[MX];
void swapIn() {
  swap(S0, S_);
  swap(R0, R_);
  swap(O0, O_);
  swap(P0, P_);
  swap(lw0, lw_);
  swap(rw0, rw_);
  swap(suc0, su_);
  swap(pre0, pr_);
}
void repair(double tend) {
  static int o[MX + 2], k[MX + 2], u[MX + 2], w[MX + 2], lo[MX], q[MX + 2];
  static u64 hs[2050];
  int hn = 0;
  int L = 120, N_ = N, M = N - L;
  double q_54 = fa7 ? tl : 6, l = L0, Q = Qsum, f = fixedC;
  double g, e, c, q_4 = 0, F;
  vector<pair<double, int>> v;
  _mm_setcsr(_mm_getcsr() | 0x8040);
  auto ev = [&] {
    evalO(o, g, e, c);
    return bval(trueF(g, e, c), c);
  };
  for (int s = 1; s < lCnt; s++) {
    for (int p = 1; p <= N; p++) o[p] = lRt[p][s];
    v.push_back({-ev(), s});
  }
  for (int p = 1; p <= N; p++) o[p] = k[p] = perm_[bestOrd[p]];
  double b = ev();
  v.push_back({-99, -1});
  v.push_back({-98, 0});
  sort(v.begin(), v.end());
  for (auto& z : v) {
    double t = now();
    if (t > 4.4 || t + 1.1 * q_4 > tend) break;
    int s = z.second;
    bool hd = s > 0 ? lRt[0][s] : !s;
    u64 y = hd;
    for (int p = 1; p <= N; p++) o[p] = s > 0 ? lRt[p][s] : k[p];
    for (int i = 1; i <= M; i++) y += 2 * lMix[o[hd ? i + L : i]];
    if (count(hs, hs + hn, y)) continue;
    hs[hn++] = y;
    int x = hd ? L : 0, n = L + 1;
    ev();
    double a = L0;
    for (int i = 0; i < n; i++) su_[i].clear(), pr_[i].clear();
    for (int p = 1; p <= N; p++) {
      int y = o[p], i = lo[y] = hd ? min(p - 1, L) : max(p - M, 0);
      u[i] = w[i] = y;
      if (i != x)
        c -= P0[y] * a, O_[i] = O0[y], P_[i] = P0[y], lw_[i] = hd ? lw0[y] : max(2, lw0[y] - M + 1),
                        rw_[i] = hd ? min(rw0[y], L) : rw0[y] - M + 1;
      else if (!hd)
        L0 += O0[y];
      a += O0[y];
      if (i == x && p != (hd ? N : M)) Qsum += S0[y * MX + o[p + 1]];
    }
    w[x] = o[hd ? n : 1];
    O_[x] = P_[x] = 0;
    lw_[x] = rw_[x] = x + 1;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        int y = u[i] * MX + w[j];
        S_[i * MX + j] = i != j ? S0[y] : 0;
        R_[i * MX + j] = i != j ? R0[y] : 0;
      }
    for (int p = 1; p <= N; p++)
      for (int y : suc0[o[p]]) {
        int i = lo[o[p]], j = lo[y];
        if (i != j && !count(su_[i].begin(), su_[i].end(), j)) su_[i].push_back(j), pr_[j].push_back(i);
      }
    for (int i = 0; i < n; i++)
      for (int j : su_[i]) lw_[j] = max(lw_[j], lw_[i] + 1);
    for (int i = n; i--;)
      for (int j : su_[i]) rw_[i] = min(rw_[i], rw_[j] - 1);
    swapIn();
    fixedC = c;
    N = n;
    for (int p = 1; p <= n; p++) ord_[p] = perm_[p - 1] = p - 1;
    bestF = -1e18;
    fixQ = 0;
    for (int i = 0; i < n + 8; i++)
      for (int j = n; j < n + 8; j++) W[i * MX + j] = W[j * MX + i] = 0;
    reindex();
    setRef(ord_, 6);
    initPL();  // clean the edges that the big problem left behind
    for (int i = 1; i < 8; i++) Lw[N + i] = Rw[N + i] = 0, memset(mc[N + i], 0, sizeof mc[0]);
    bool q_0 = 1;
    for (int i = 0; i < 5 && q_0; i++) q_0 = stage(10 * pow(q_54 / 10, i * .25), i < 4 ? 5 : 40, i == 4, 1e9);
    ESP = 0;
    cps = 0;
    if (q_0 && beam(8000, 1e9, hd, 0, q, F))
      for (int p = 1 + !hd; p <= L + !hd; p++) o[hd ? p : M + p - 1] = u[q[p]];
    swapIn();
    N = N_;
    L0 = l;
    Qsum = Q;
    fixedC = f;
    F = ev();
    if (F > b + 1e-10) b = F, memcpy(k, o, sizeof o);
    q_4 = now() - t;
  }
  for (int p = 1; p <= N; p++) ord_[p] = k[p], perm_[p - 1] = p - 1;
  bestF = -1e18;
  fixQ = 0;
  reindex();
  saveBest();
}
}  // namespace
#pragma GCC optimize "O1"
int main() {
  char* buf = (char*)malloc(1 << 25);
  double tau0 = 24, tau1 = 6, fB = 1, QF = .04;
#ifdef LOCAL
  if (getenv("SEED")) rs ^= (u64)atoll(getenv("SEED")) * 0x9E3779B97F4A7C15ULL;
#endif
  now();
  size_t q_47 = fread(buf, 1, (1 << 25) - 1, stdin);
  buf[q_47] = 0;
  char* p = buf;
  auto rdD = [&] {
    while (*p && (*p < '0' || *p > '9') && *p != '-' && *p != '.') p++;
    bool neg = 0;
    if (*p == '-') neg = 1, p++;
    double v = 0;
    while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
    if (*p == '.') {
      p++;
      double f = .1;
      while (*p >= '0' && *p <= '9') {
        v += f * (*p++ - '0');
        f *= .1;
      }
    }
    if (*p == 'e' || *p == 'E') {
      char* q;
      v *= pow(10, strtol(p + 1, &q, 10));
      p = q;
    }
    return neg ? -v : v;
  };
  N = (int)rdD();
  L0 = rdD();
  B = rdD();
  invB = 1 / B;
  for (int i = 0; i < N; i++) {
    Qsum += rdD();
    O0[i] = rdD();
    P0[i] = rdD();
    double po = rdD();
    fixedC += po * O0[i];
  }
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) S0[i * MX + j] = rdD();
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) R0[i * MX + j] = rdD();
  int M = (int)rdD();
  vector<bitset<MX>> rc(N);
  for (int k = 0; k < M; k++) {
    int u = (int)rdD() - 1, v = (int)rdD() - 1;
    suc0[u].push_back(v);
    pre0[v].push_back(u);
  }
  for (int i = 0; i < N; i++) {
    lw0[i] = (int)rdD();
    rw0[i] = (int)rdD();
  }
  if (abs(M - N) <= 3 && N >= 340 && N <= 490) {
    int w7 = 0;
    for (int i = 0; i < N; i++) w7 += rw0[i] - lw0[i] + 1;
    double a7 = (double)w7 / N / N;
    fa7 = N >= 390 && a7 > .7 ? 2 : N <= 440 && a7 > .45 && a7 < .65 ? 4 : 0;
  }
  free(buf);
  {
    int deg[MX], anc[MX] = {};
    vector<int> q_14;
    for (int i = 0; i < N; i++)
      if (!(deg[i] = pre0[i].size())) q_14.push_back(i);
    for (int k = 0; k < (int)q_14.size(); k++)
      for (int v : suc0[q_14[k]])
        if (--deg[v] == 0) q_14.push_back(v);
    for (int k = N - 1; k >= 0; k--) {
      int u = q_14[k];
      for (int v : suc0[u]) {
        rc[u] |= rc[v];
        rc[u][v] = 1;
      }
    }
    for (int i = 0; i < N; i++) pre0[i].clear();
    for (int u = 0; u < N; u++) {
      vector<int> q_13;
      for (int v : suc0[u]) {
        bool red = 0;
        for (int w : suc0[u])
          if (w != v && rc[w][v]) {
            red = 1;
            break;
          }
        if (!red) q_13.push_back(v), pre0[v].push_back(u);
      }
      suc0[u] = q_13;
    }
    for (int u = 0; u < N; u++)
      for (int v = 0; v < N; v++)
        if (rc[u][v]) anc[v]++;
    for (int u = 0; u < N; u++) {
      lw0[u] = max(lw0[u], anc[u] + 1);
      rw0[u] = min(rw0[u], N - (int)rc[u].count());
    }
    for (int u : q_14)
      for (int v : suc0[u]) lw0[v] = max(lw0[v], lw0[u] + 1);
    for (int k = N - 1; k >= 0; k--)
      for (int v : suc0[q_14[k]]) rw0[q_14[k]] = min(rw0[q_14[k]], rw0[v] - 1);
  }
  static double kk[MX];
  for (int i = 0; i < N; i++) kk[i] = O0[i] / P0[i];
  auto greedy = [&] {
    int np[MX], cnt[MX + 2] = {};
    char pl[MX] = {};
    for (int i = 0; i < N; i++) {
      np[i] = (int)pre0[i].size();
      for (int b = rw0[i]; b <= N; b++) cnt[b]++;
    }
    for (int t = 1; t <= N; t++) {
      int bs = N;
      for (int b = t; b <= N; b++)
        if (cnt[b] >= b - t + 1) {
          bs = b;
          break;
        }
      int q_10 = -1, ed = -1;
      double bk = 1e300;
      for (int i = 0; i < N; i++)
        if (!pl[i] && !np[i] && lw0[i] <= t) {
          if (ed < 0 || rw0[i] < rw0[ed]) ed = i;
          if (rw0[i] <= bs) {
            if (kk[i] < bk) {
              bk = kk[i];
              q_10 = i;
            }
          }
        }
      if (q_10 < 0) q_10 = ed;
      if (q_10 < 0)
        for (int i = 0; i < N; i++)
          if (!pl[i]) {
            q_10 = i;
            break;
          }
      ord_[t] = q_10;
      pl[q_10] = 1;
      for (int b = rw0[q_10]; b <= N; b++) cnt[b]--;
      for (int v : suc0[q_10]) np[v]--;
    }
  };
  greedy();
  static int init0[MX + 2];
  memcpy(init0, ord_, sizeof(int) * (N + 1));
  for (int i = 0; i < N; i++) perm_[i] = i;
  perm_[N] = N;
  for (int i = 0; i < 65536; i++) {
    double u = (rnd32() + .5) / 4294967296.0;
    GB[i] = -log(-log(u));
  }
  for (int i = 0; i < 1024; i++) GB[65536 + i] = GB[i];
  reindex();
  saveBest();
  eqN_ = M == N;
  char grp = detGrp(M);
  if ((N >= 450 && ag_ < 15) || (N > 200 && ag_ > 15 && (ag_ < 42 || eqN_))) {
    memset(imp0, 0, sizeof imp0);
    for (int u = 0; u < N; u++)
      for (int v = 0; v < N; v++)
        if (u != v) {
          bool b_ = rc[v][u] || rw0[u] + 1 < lw0[v] || lw0[u] + 1 > rw0[v];
          if (!b_ && rc[u][v]) {
            for (int w = 0; w < N; w++)
              if (w != u && w != v && rc[u][w] && rc[w][v]) {
                b_ = 1;
                break;
              }
          }
          imp0[u][v] = b_;
        }
  }
#ifdef LOCAL
  if (getenv("CLS")) {
    printf("%c\n", grp);
    return 0;
  }
#endif
  if (N >= 50) lInit();
  int RL[17][4];
  for (int l = 1; l <= 16; l++) {
    double r = l == 1 ? 112 : l == 2 ? 80 : l <= 4 ? 56 : l <= 8 ? 40 : 32;
    RL[l][0] = max(8, (int)(r * .4));
    RL[l][1] = max(8, (int)(r * .75));
    RL[l][2] = max(8, (int)r);
    RL[l][3] = max(8, (int)(r * 1.8));
  }
  for (int i = 0; i < 65536; i++) XP[i] = -(float)log((rnd32() + .5) / 4294967296.0);
  for (int i = 0; i < 64; i++) XP[65536 + i] = XP[i];
  for (int l = 0; l < 16; l++) LP[l] = (float)(l * log(.8));
  // mode by share of (nearly) locked nodes: insertions cannot pass them, equal-length exchanges can
  double dXS;
  {
    int nW = 0;
    for (int i = 0; i < N; i++) nW += rw0[i] - lw0[i] <= 2;
    double d = nW / (double)N;
    dXS = 96;
    if (nW == 0)
      tau0 = 10, tau1 = 5, fB = -1, dXS = 12;
    else if (d < .02)
      tau0 = 14, tau1 = 5.5, fB = 0, dXS = 40;
  }
  bool mA = N >= 50 && grp == 'A';
  if (N >= 2 && !mA && (grp == 'B' || (N >= 160 && M < 1.5 * N && dXS == 12 && sHi_ >= .15 && curC * invB >= .84))) {
    if (sHi_ < .15)
      tau0 = 13.5, tau1 = 5.8;
    else if (N <= 260 || dXS > 12)
      tau0 = 13.5, tau1 = 3.8, QF = .09;
    else
      tau0 = 10.5, tau1 = 4.8, QF = .06;
  }
  tau0 = fa7 ? 8 : tau0;
  tau1 = fa7 ? 3.6 : tau1;
  ibl = invB;
  int XS = (int)genv("XS", fa7 ? 6 : dXS);
  int XT[8] = {16, 16, 24, 32, 48, 64, 96, 160};
  for (int& z : XT) z = min(N, z);
  int LX[16] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 5, 6};
  double tst = now(), T = tau0 / refQG;
  ll it = 0, lastRe = 0;
  float thrBase = 0;
  double sa_TL = max(.05, genv("TL", 4.42) - .065);
  bool plOn = N >= 50;
  one0 = genv("ONE", N >= 450 && ag_ < 42) > 0;
  bool q_3 = plOn && one0;
  double rt = q_3   ? ag_ < 15 ? .3 : 0
              : fa7 ? .4
                    : 0,
         CL = genv("CL", q_3        ? ag_ < 15 ? .2 : .1
                         : fa7 == 2 ? .17
                         : fa7 == 4 ? .14
                                    : .12);
  double segEnd = plOn ? min(sa_TL, tst + genv("SG", q_3 ? .15 : fa7 == 2 ? .18 : fa7 == 4 ? .14 : .4)) : sa_TL;
  if (N >= 2 && tst < sa_TL - .02)
    while (1) {
      {
        double nw = now();
        if (nw >= sa_TL) break;
        double t = (nw - tst) / max(1e-6, segEnd - tst);
        if (t >= 1) {
          if (plOn) {
            plOn = 0;
            if (nw < sa_TL - .5)
              for (int& z = again = 0; z < 3; z++)
                if (rounds(genv("PW", fa7 == 2               ? 3.4
                                      : fa7 == 4             ? 5
                                      : mA                   ? 5
                                      : ag_ > 15 && ag_ < 42 ? 7
                                                             : 6),
                           mA ? .92f : 1.f, sa_TL - CL - rt) ||
                    now() > sa_TL - 1.2)
                  break;
            if (rt + q_3) repair(max(now() + rt, q_3 * (sa_TL - CL)));
            lCnt = 0;
            tau0 = genv("C0", fa7 ? 4 : 7);
            tau1 = genv("C1", fa7 == 2 ? 1.8 : fa7 == 4 ? 2 : 3);
            QF = .1;
            XS = min(XS, 36);
            guard();
            tst = now();
            segEnd = sa_TL;
            lastRe = it;
            continue;
          }
          break;
        }
        if (it - lastRe >= (1 << 17) || (it < (1 << 17) && (it & 16383) == 0 && it)) {
          lastRe = it;
          reindex();
          guard();
        }
        double tq = 1 - QF;
        T = (t < tq ? tau0 * pow(tau1 / tau0, t / tq) : tau1 * pow(.15, (t - tq) / max(1e-9, QF))) / refQG;
        {
          double r = curC * invB, x = max(-.05, min(.05, r - (1 - .0001)));
          double st = .1 * x;
          if (r > 1)
            st = max(st, .01);
          else if (x < 0)
            st = min(st, -.01);
          lnlam = max(0.0, min(9.0, lnlam + st));
          ibl = exp(lnlam) * invB;
        }
        double z = 0;
        for (int p = 2; p <= N; p++) z += ew[p];
        thrBase = (float)(z / max(1, N - 1) + fB * T);
      }
      double oldWeight = ibl;
      if (bestF < -1e5) ibl = 1;
      moves(T, thrBase, XS, XT, LX, RL);
      ibl = oldWeight;
      it += 2048;
    }
  guard();
  static int o[MX + 2], q_15[MX];
  for (int p = 1; p <= N; p++) o[p] = perm_[bestOrd[p]];
#ifdef LOCAL
  double G, E, C;
  evalO(o, G, E, C);
  fprintf(stderr, "it %.1fM G/N %.2f E/N %.3f C/B %.4f pts %.4f\n", it / 1e6, G / N, E / N, C / B,
          C > B ? 0. : 100 * exp(trueF(G, E, C)) / (Qsum + 100. * (N - 1)));
#endif
  bool q_0 = 1;
  for (int i = 0; i < N; i++) q_15[i] = 0;
  for (int p = 1; p <= N && q_0; p++) {
    int x = o[p];
    if (x < 0 || x >= N || q_15[x] || p < lw0[x] || p > rw0[x])
      q_0 = 0;
    else
      q_15[x] = p;
  }
  for (int u = 0; u < N && q_0; u++)
    for (int v : suc0[u])
      if (q_15[u] > q_15[v]) q_0 = 0;
  if (q_0) {
    double g, e, c;
    evalO(o, g, e, c);
    if (c > B) {
      evalO(init0, g, e, c);
      if (c <= B) q_0 = 0;
    }
  }
#ifdef LOCAL
  if (!q_0) fprintf(stderr, "FALLBACK to start order\n");
#endif
  if (!q_0) memcpy(o + 1, init0 + 1, sizeof(int) * N);
  {
    double g, e, c, c2;
    evalO(o, g, e, c);
    if (c > B) {
      int nx[MX];
      for (int t = N; t; t--)
        for (int u = 0; u < N; u++)
          if (lw0[u] == t) {
            int b = -1;
            for (int v : suc0[u])
              if (b < 0 || kk[v] < kk[b]) b = v;
            nx[u] = b;
            double so = 0, sp = 0;
            kk[u] = 1e300;
            for (int x = u; x >= 0; x = nx[x]) so += O0[x], sp += P0[x], kk[u] = min(kk[u], so / sp);
          }
      greedy();
      evalO(ord_, g, e, c2);
      if (c2 < c) memcpy(o + 1, ord_ + 1, sizeof(int) * N);
    }
  }
  for (int i = 1; i <= N; i++) printf("%d ", o[i] + 1);
  puts("");
}