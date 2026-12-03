// Exact native copy of the contest rules (capture.py) on 34x18 symmetric maps.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <array>
#include <deque>
#include <algorithm>
#include <string>
constexpr int W = 34, H = 18, MAXN = 352, WORDS = 6, SCARED = 40, SIGHT = 5, INFD = 999;
enum { NORTH, SOUTH, EAST, WEST, STOP };
static const int DX[5] = {0, 0, 1, -1, 0}, DY[5] = {1, -1, 0, 0, 0};
static const int REV[5] = {SOUTH, NORTH, WEST, EAST, STOP};

struct Rng {  // splitmix64
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed) {}
    uint64_t next() { uint64_t z = (s += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
    int below(int n) { return (int)((next() >> 32) * (uint64_t)n >> 32); }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Bits {
    uint64_t w[WORDS];
    void clear() { memset(w, 0, sizeof w); }
    bool get(int i) const { return w[i >> 6] >> (i & 63) & 1; }
    void set(int i) { w[i >> 6] |= 1ULL << (i & 63); }
    void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    int count() const { int c = 0; for (int k = 0; k < WORDS; k++) c += __builtin_popcountll(w[k]); return c; }
    bool any() const { for (int k = 0; k < WORDS; k++) if (w[k]) return true; return false; }
    bool operator==(const Bits& o) const { return !memcmp(w, o.w, sizeof w); }
    template <class F> void each(F f) const { for (int k = 0; k < WORDS; k++) for (uint64_t b = w[k]; b; b &= b - 1) f(k * 64 + __builtin_ctzll(b)); }
};
inline Bits operator&(const Bits& a, const Bits& b) { Bits r; for (int k = 0; k < WORDS; k++) r.w[k] = a.w[k] & b.w[k]; return r; }
inline Bits minus(const Bits& a, const Bits& b) { Bits r; for (int k = 0; k < WORDS; k++) r.w[k] = a.w[k] & ~b.w[k]; return r; }
inline Bits operator|(const Bits& a, const Bits& b) { Bits r; for (int k = 0; k < WORDS; k++) r.w[k] = a.w[k] | b.w[k]; return r; }

// Cells are numbered by (x, y), so a 180-degree rotation is i -> n-1-i: blue's game
// seen rotated is red's game, and everything below is written for red.
struct Map {
    int n = 0;
    int16_t cell[W][H];
    uint8_t X[MAXN], Y[MAXN];
    int16_t nb[MAXN][5];                       // by action, -1 = wall
    uint8_t deg[MAXN];
    int16_t edge[MAXN][4]; uint8_t eact[MAXN][4];  // the agent's order: E W N S
    uint8_t home[MAXN];
    std::vector<int> doors;
    uint8_t isdoor[MAXN];
    uint8_t (*dist)[MAXN] = nullptr;           // all-pairs walking distance
    int16_t bank[MAXN], mouth[MAXN], homeMouth[MAXN];
    int16_t start[4];
    Bits food0, caps0, homeBits;
    int quotaTotal = 60;
    // solved one-on-one games (contain / escape)
    int nh = 0, na = 0;
    int16_t hix[MAXN], aix[MAXN];
    std::vector<uint8_t> lost;                 // contain: [d*nh+i]
    std::vector<uint8_t> held[2];              // escape: [0] capsules count as goals, [1] they do not; [q*na+g]
    std::vector<uint8_t> safe[2];              // same with us to move
    std::vector<int16_t> ball[MAXN];           // cells within distance 4 (cell, dist pairs)
    int manh(int a, int b) const { return abs(X[a] - X[b]) + abs(Y[a] - Y[b]); }
    int d(int a, int b) const { return dist[a][b]; }
    ~Map() { free(dist); }
    Map() {}
    Map(const Map&) = delete;

    void peel(bool homeSide, int16_t* out) {
        std::vector<int> deg2(n), leaves; std::vector<std::pair<int, int>> parents;
        for (int p = 0; p < n; p++) deg2[p] = deg[p];
        for (int p = 0; p < n; p++) if ((home[p] != 0) == homeSide && deg2[p] == 1) leaves.push_back(p);
        for (size_t k = 0; k < leaves.size(); k++) {
            int p = leaves[k];
            for (int e = 0; e < deg[p]; e++) {
                int q = edge[p][e];
                if (deg2[q] > 0) {
                    parents.push_back({p, q}); deg2[q]--;
                    if (deg2[q] == 1 && (home[q] != 0) == homeSide) leaves.push_back(q);
                    break;
                }
            }
            deg2[p] = 0;
        }
        for (int p = 0; p < n; p++) out[p] = -1;
        for (int k = (int)parents.size() - 1; k >= 0; k--) {
            auto [p, q] = parents[k];
            out[p] = out[q] >= 0 ? out[q] : q;
        }
    }

    void solveContain(const Bits& caps) {
        std::vector<int> h; for (int p = 0; p < n; p++) { hix[p] = -1; if (home[p]) { hix[p] = (int)h.size(); h.push_back(p); } }
        nh = (int)h.size(); int N = nh;
        std::vector<std::vector<int>> nbr(N); std::vector<char> out(N), cap(N);
        for (int k = 0; k < N; k++) {
            int p = h[k];
            for (int e = 0; e < deg[p]; e++) { int q = edge[p][e]; if (home[q]) nbr[k].push_back(hix[q]); else out[k] = 1; if (caps.get(q)) cap[k] = 1; }
            nbr[k].push_back(k);
        }
        lost.assign(N * N, 0); std::vector<uint8_t> beaten(N * N, 0); std::vector<int> left(N * N);
        for (int d = 0; d < N; d++) for (int i = 0; i < N; i++) {
            bool in = std::find(nbr[d].begin(), nbr[d].end(), i) != nbr[d].end();
            left[d * N + i] = in ? N * N : (int)nbr[d].size();
        }
        std::vector<std::array<int, 3>> queue;
        for (int d = 0; d < N; d++) for (int i = 0; i < N; i++) if (i != d) {
            bool go = out[i] || cap[i];
            if (!go) for (int j : nbr[i]) if (manh(h[d], h[j]) > SIGHT) { go = true; break; }
            if (go) queue.push_back({0, d, i});
        }
        for (auto& q : queue) lost[q[1] * N + q[2]] = 1;
        for (size_t k = 0; k < queue.size(); k++) {
            auto [gt, d, i] = queue[k];
            if (!gt) {
                for (int e : nbr[d]) { int key = e * N + i; if (e != i && !beaten[key]) if (--left[key] == 0) { beaten[key] = 1; queue.push_back({1, e, i}); } }
            } else {
                for (int j : nbr[i]) { int key = d * N + j; if (j != d && !lost[key]) { lost[key] = 1; queue.push_back({0, d, j}); } }
            }
        }
    }

    void solveEscape(const Bits& caps, int which) {
        std::vector<int> a; for (int p = 0; p < n; p++) { aix[p] = -1; if (!home[p]) { aix[p] = (int)a.size(); a.push_back(p); } }
        na = (int)a.size(); int N = na;
        std::vector<std::vector<int>> nbr(N); std::vector<char> goal(N);
        for (int k = 0; k < N; k++) {
            int p = a[k];
            for (int e = 0; e < deg[p]; e++) { int q = edge[p][e]; if (!home[q]) nbr[k].push_back(aix[q]); if (home[q] || caps.get(q)) goal[k] = 1; }
            nbr[k].push_back(k);
        }
        auto& S = safe[which]; auto& HH = held[which];
        S.assign(N * N, 0); HH.assign(N * N, 0); std::vector<int> left(N * N);
        std::vector<uint8_t> adj(N * N, 0);
        for (int k = 0; k < N; k++) for (int j : nbr[k]) adj[k * N + j] = 1;
        for (int q = 0; q < N; q++) for (int g = 0; g < N; g++) left[q * N + g] = (int)nbr[g].size();
        std::vector<std::array<int, 3>> queue;
        for (int q = 0; q < N; q++) if (goal[q]) for (int g = 0; g < N; g++) if (g != q) { S[q * N + g] = 1; queue.push_back({0, q, g}); }
        for (size_t k = 0; k < queue.size(); k++) {
            auto [gt, q, g] = queue[k];
            if (!gt) {
                for (int h : nbr[g]) { int key = q * N + h; if (h != q && !adj[h * N + q] && !HH[key]) if (--left[key] == 0) { HH[key] = 1; queue.push_back({1, q, h}); } }
            } else {
                for (int r : nbr[q]) { int key = r * N + g; if (r != g && !S[key]) { S[key] = 1; queue.push_back({0, r, g}); } }
            }
        }
    }

    bool load(const char* rows) {  // H rows of W characters, top row first
        n = 0; food0.clear(); caps0.clear(); homeBits.clear();
        int food = 0; int16_t sx[4] = {-1, -1, -1, -1}, sy[4];
        for (int x = 0; x < W; x++) for (int y = 0; y < H; y++) {
            char c = rows[(H - 1 - y) * W + x];
            if (c == '%') { cell[x][y] = -1; continue; }
            if (n >= MAXN) return false;
            cell[x][y] = n; X[n] = x; Y[n] = y;
            if (c == '.') { food0.set(n); food++; }
            if (c == 'o') caps0.set(n);
            if (c >= '1' && c <= '4') { sx[c - '1'] = x; sy[c - '1'] = y; }
            n++;
        }
        quotaTotal = food;
        for (int k = 0; k < 4; k++) { if (sx[k] < 0) return false; start[k] = cell[sx[k]][sy[k]]; }
        static const int EO[4] = {EAST, WEST, NORTH, SOUTH};
        for (int p = 0; p < n; p++) {
            for (int a = 0; a < 5; a++) { int x = X[p] + DX[a], y = Y[p] + DY[a]; nb[p][a] = (x < 0 || y < 0 || x >= W || y >= H) ? -1 : cell[x][y]; }
            deg[p] = 0;
            for (int a : EO) if (nb[p][a] >= 0) { edge[p][deg[p]] = nb[p][a]; eact[p][deg[p]++] = a; }
            home[p] = X[p] < W / 2; if (home[p]) homeBits.set(p);
        }
        doors.clear();
        for (int p = 0; p < n; p++) { isdoor[p] = 0; if (home[p]) for (int e = 0; e < deg[p]; e++) if (!home[edge[p][e]]) { isdoor[p] = 1; doors.push_back(p); break; } }
        dist = (uint8_t(*)[MAXN])malloc((size_t)MAXN * MAXN); memset(dist, 255, (size_t)MAXN * MAXN);
        std::vector<int> q(n);
        for (int s = 0; s < n; s++) {
            int a = 0, b = 0; q[b++] = s; dist[s][s] = 0;
            while (a < b) { int p = q[a++]; for (int e = 0; e < deg[p]; e++) { int r = edge[p][e]; if (dist[s][r] == 255) { dist[s][r] = dist[s][p] + 1; q[b++] = r; } } }
            if (b != n) return false;  // disconnected
        }
        for (int p = 0; p < n; p++) { int best = 999; for (int b : doors) best = std::min(best, d(p, b)); bank[p] = best; }
        for (int p = 0; p < n; p++) { ball[p].clear(); for (int r = 0; r < n; r++) if (dist[p][r] < 5) { ball[p].push_back(r); ball[p].push_back(dist[p][r]); } }
        peel(false, mouth); peel(true, homeMouth);
        for (int p = 0; p < n; p++) if (homeMouth[p] >= 0 && !home[homeMouth[p]]) homeMouth[p] = -1;
        Bits own = caps0 & homeBits, their = minus(caps0, homeBits), none; none.clear();
        solveContain(own); solveEscape(their, 0); solveEscape(none, 1);
        return true;
    }
};

struct Ag { int16_t pos, start; uint8_t pac, scared; int16_t carry, returned; };
struct State {
    const Map* m; Ag a[4]; Bits food, caps; int score, left, turn, moves; bool over;
    int lastEaten = -1;
    void init(const Map* mm, int starter, int length = 1200) {
        m = mm; food = m->food0; caps = m->caps0; score = 0; left = length; turn = starter; moves = 0; over = false;
        for (int k = 0; k < 4; k++) a[k] = {m->start[k], m->start[k], 0, 0, 0, 0};
    }
    bool redSide(int p) const { return m->home[p]; }
    void dump(int ag) {
        Ag& A = a[ag]; if (!A.carry) return;
        bool side = redSide(A.pos); int num = A.carry;
        static thread_local int16_t seen[64][64]; static thread_local int16_t stamp = 0;
        if (++stamp == 32000) { memset(seen, 0, sizeof seen); stamp = 1; }
        static thread_local std::vector<std::pair<int8_t, int8_t>> q; q.clear();
        q.push_back({(int8_t)m->X[A.pos], (int8_t)m->Y[A.pos]});
        for (size_t k = 0; num > 0 && k < q.size(); k++) {
            int x = q[k].first, y = q[k].second;
            if (x < -10 || y < -10 || x > 50 || y > 50) continue;
            if (seen[x + 12][y + 12] == stamp) continue;
            seen[x + 12][y + 12] = stamp;
            if (x > 0 && y > 0 && x < W && y < H) {
                int c = m->cell[x][y];
                if (c >= 0 && !food.get(c) && redSide(c) == side && !caps.get(c) &&
                    c != a[0].pos && c != a[1].pos && c != a[2].pos && c != a[3].pos) { food.set(c); num--; }
            }
            for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) q.push_back({(int8_t)(x + dx), (int8_t)(y + dy)});
        }
        A.carry = 0;
    }
    void respawn(Ag& A) { A.pac = 0; A.pos = A.start; A.scared = 0; }
    void apply(int ag, int act) {
        Ag& A = a[ag]; int change = 0; bool red = !(ag & 1);
        A.pos = m->nb[A.pos][act]; A.pac = red != redSide(A.pos); lastEaten = -1;
        if (A.carry > 0 && !A.pac) {
            change += red ? A.carry : -A.carry; A.returned += A.carry; A.carry = 0;
            int need = m->quotaTotal / 2 - 2;  // TOTAL_FOOD / 2 - MIN_FOOD (total is even)
            if (a[0].returned + a[2].returned >= need || a[1].returned + a[3].returned >= need) over = true;
        }
        if (A.pac) {
            int p = A.pos;
            if (food.get(p)) {
                int first = ag & 1; Ag& who = a[first].pos == p ? a[first] : a[first + 2];
                who.carry++; food.reset(p); lastEaten = p;
            }
            if (caps.get(p)) { caps.reset(p); int e = red ? 1 : 0; a[e].scared = a[e + 2].scared = SCARED; lastEaten = p; }
        }
        int o = red ? 1 : 0;
        if (A.pac) {
            for (int e = o; e < 4; e += 2) {
                if (a[e].pac || a[e].pos != A.pos) continue;
                if (!a[e].scared) { if (A.pac) dump(ag); respawn(A); } else respawn(a[e]);
            }
        } else {
            for (int e = o; e < 4; e += 2) {
                if (!a[e].pac || a[e].pos != A.pos) continue;
                if (!A.scared) { dump(e); respawn(a[e]); } else respawn(A);
            }
        }
        if (A.scared) A.scared--;
        score += change; left--; moves++; turn = (ag + 1) & 3;
        if (left == 0) over = true;
    }
};
