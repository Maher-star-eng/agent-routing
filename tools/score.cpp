// Checks one answer and computes its points. Usage: score INSTANCE OUTPUT
// Prints one line: "<points with 10 decimals> [details]". Invalid output -> "0.0000000000 INVALID: reason".
// Exit code 0 always (so scripts can parse), except 2 on unreadable instance.
#include <bits/stdc++.h>
using namespace std;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: score INSTANCE OUTPUT\n"); return 2; }
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) { fprintf(stderr, "cannot open instance\n"); return 2; }
    int N; long long L0, B;
    if (fscanf(fi, "%d %lld %lld", &N, &L0, &B) != 3) { fprintf(stderr, "bad instance\n"); return 2; }
    vector<double> Q(N);
    vector<long long> O(N), pin(N), pout(N);
    for (int i = 0; i < N; i++) {
        if (fscanf(fi, "%lf %lld %lld %lld", &Q[i], &O[i], &pin[i], &pout[i]) != 4) { fprintf(stderr, "bad agent\n"); return 2; }
    }
    vector<double> S((size_t)N * N), R((size_t)N * N);
    for (auto& x : S) if (fscanf(fi, "%lf", &x) != 1) { fprintf(stderr, "bad S\n"); return 2; }
    for (auto& x : R) if (fscanf(fi, "%lf", &x) != 1) { fprintf(stderr, "bad R\n"); return 2; }
    int M; if (fscanf(fi, "%d", &M) != 1) { fprintf(stderr, "bad M\n"); return 2; }
    vector<pair<int,int>> E(M);
    for (auto& e : E) { if (fscanf(fi, "%d %d", &e.first, &e.second) != 2) { fprintf(stderr, "bad edge\n"); return 2; } e.first--; e.second--; }
    vector<int> l(N), r(N);
    for (int i = 0; i < N; i++) if (fscanf(fi, "%d %d", &l[i], &r[i]) != 2) { fprintf(stderr, "bad window\n"); return 2; }
    fclose(fi);

    auto invalid = [&](const string& why) { printf("0.0000000000 INVALID: %s\n", why.c_str()); exit(0); };

    // Read output tokens: exactly N integer tokens, digits only, <= 10 digits.
    FILE* fo = fopen(argv[2], "rb");
    if (!fo) invalid("cannot open output");
    string all; { char buf[1 << 16]; size_t k; while ((k = fread(buf, 1, sizeof buf, fo)) > 0) all.append(buf, k); }
    fclose(fo);
    vector<int> perm;
    size_t p = 0;
    while (p < all.size()) {
        while (p < all.size() && isspace((unsigned char)all[p])) p++;
        if (p >= all.size()) break;
        size_t s = p;
        while (p < all.size() && !isspace((unsigned char)all[p])) p++;
        string tok = all.substr(s, p - s);
        if (tok.size() > 10) invalid("token too long: " + tok.substr(0, 20));
        for (char c : tok) if (!isdigit((unsigned char)c)) invalid("non-digit token: " + tok.substr(0, 20));
        long long v = stoll(tok);
        if ((long long)perm.size() >= N) invalid("too many tokens");
        if (v < 1 || v > N) invalid("id out of range: " + tok);
        perm.push_back((int)v - 1);
    }
    if ((int)perm.size() != N) invalid("expected " + to_string(N) + " tokens, got " + to_string(perm.size()));
    vector<int> pos(N, -1);
    for (int k = 0; k < N; k++) {
        if (pos[perm[k]] != -1) invalid("duplicate agent " + to_string(perm[k] + 1));
        pos[perm[k]] = k;
    }
    for (int i = 0; i < N; i++) {
        int ps = pos[i] + 1;
        if (ps < l[i] || ps > r[i]) invalid("window violated for agent " + to_string(i + 1));
    }
    for (auto& e : E) if (pos[e.first] >= pos[e.second]) invalid("precedence violated " + to_string(e.first + 1) + "->" + to_string(e.second + 1));

    // Exact integer cost (fits: <= ~1.3e14 per spec; use __int128 for safety).
    __int128 cost = 0, T = L0;
    for (int k = 0; k < N; k++) {
        int a = perm[k];
        cost += (__int128)pin[a] * T + (__int128)pout[a] * O[a];
        T += O[a];
    }
    if (cost > (__int128)B) invalid("budget exceeded: cost=" + to_string((long long)cost) + " B=" + to_string(B));

    long double q = 0, g = 0, er = 0;
    for (int i = 0; i < N; i++) q += Q[i];
    for (int k = 0; k + 1 < N; k++) {
        g += S[(size_t)perm[k] * N + perm[k + 1]];
        er += R[(size_t)perm[k] * N + perm[k + 1]];
    }
    long double U = q + 100.0L * (N - 1);
    long double quality = (U > 0) ? (q + g) / U : 1.0L;
    long double pts = 100.0L * quality * expl(-(long double)(long long)cost / (long double)B) * expl(-0.002L * er);
    printf("%.10Lf cost=%lld B=%lld G=%.3Lf E=%.4Lf Q=%.3Lf\n", pts, (long long)cost, B, g, er, q);
    return 0;
}
