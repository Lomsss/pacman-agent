#include "net.h"
#include <thread>
#include <atomic>
#include <memory>
static std::vector<std::unique_ptr<Map>> MAPS; static Net NETS[64];
typedef __fp16 f16;
#pragma pack(push, 4)
struct Ctl { int type, net, greedy, record; float temp; float par[24]; };   // type 0 engine, 1 net
struct Spec { int map, starter; uint64_t seed; Ctl c[2]; int traj; };
#pragma pack(pop)
// Settings arrive as float32: round to 4 decimals so 0.36 is the same double as in engine.h and the Python engine.
static double dec(float x) { return std::round((double)x * 1e4) / 1e4; }
static Params fromArr(const float* x) {
    Params p; p.L0 = x[0]; p.L1 = x[1]; p.LB = x[2]; p.K = dec(x[3]); p.TH = dec(x[4]); p.PH = dec(x[5]); p.H = x[6]; p.A = x[7]; p.R = x[8]; p.F = x[9]; p.F2 = x[10]; p.T = x[11]; p.G = x[12]; p.X = x[13]; p.P = x[14]; p.Q = x[15]; p.PW = x[16]; p.E = dec(x[17]); p.V = x[18]; p.roam = x[19]; p.escape = x[20]; p.trips = x[21]; return p;
}
static float Wp(float x, int left) { return tanhf(x / (0.8f + 6.0f * sqrtf(left / 1200.f))); }
static float KAPPA = 0.5f;
static float potential(const State& s, int col) {
    int us = col, th = 1 - col; float sc = col ? -s.score : s.score;
    if (s.over) return sc > 0 ? 1.f : (sc < 0 ? -1.f : -1.f / 3);
    float eff = sc + KAPPA * (s.a[us].carry + s.a[us + 2].carry - s.a[th].carry - s.a[th + 2].carry);
    return Wp(eff, s.left);
}
struct Buf { f16 *g, *a, *c; uint8_t *legal, *act, *eng; float *logp, *rew; int* len; };
extern "C" {
int nparam() { return NPARAM; } int dim(int k) { return k == 0 ? NG : k == 1 ? NA : k == 2 ? NC : k == 3 ? H1 : H2; }
int spec_size() { return sizeof(Spec); }
void set_kappa(float k) { KAPPA = k; }
int load_maps(const char* path, int maxn) {
    FILE* f = fopen(path, "rb"); int hd[7]; MAPS.clear();
    while ((int)MAPS.size() < maxn && fread(hd, 4, 7, f) == 7) {
        std::vector<char> rows(hd[3] * hd[4]); fread(rows.data(), 1, rows.size(), f); fseek(f, hd[5], SEEK_CUR);
        auto m = std::make_unique<Map>(); if (m->load(rows.data())) MAPS.push_back(std::move(m));
    }
    fclose(f); return (int)MAPS.size();
}
void set_net(int k, const float* p) { NETS[k].load(p); }
// steps per trajectory: 300
static void game(const Spec& sp, Buf& B, int* outScore, int* outStat) {
    const Map& m = *MAPS[sp.map]; Rng rng(sp.seed); State s; s.init(&m, sp.starter >= 0 ? sp.starter : rng.below(2));
    std::unique_ptr<Team> team[2]; Hist hist[4]; int tr[4] = {-1, -1, -1, -1}, st[4] = {0, 0, 0, 0}; float lastPot[4]; int t = sp.traj;
    for (int c = 0; c < 2; c++) {
        team[c].reset(new Team); Params p = fromArr(sp.c[c].par); team[c]->init(s, c, p, p); team[c]->ag[0].rng = Rng(sp.seed * 31 + c); team[c]->ag[1].rng = Rng(sp.seed * 37 + c + 5);
        if (sp.c[c].record) { tr[c] = t++; tr[c + 2] = t++; }
    }
    int pick[4][2] = {{0}}; int dead[2] = {0, 0}, caps[2] = {0, 0}, dev[2] = {0, 0}, dec[2] = {0, 0};
    float g[NG], a[5][NA]; bool legal[5];
    while (!s.over) {
        int ag = s.turn, c = ag & 1, eo = 1 - c; int rd[2];
        for (int k = 0; k < 2; k++) { int e = eo + 2 * k; rd[k] = m.manh(s.a[ag].pos, s.a[e].pos) + rng.below(13) - 6; }
        View v; const Ctl& C = sp.c[c]; makeView(s, ag, v, rd, C.par[18] > 0);
        Team& T = *team[c]; int ea = T.act(v); int act = ea;
        if (C.type == 1) {
            hist[ag].mateGoal = T.ag[1 - v.slot].goal;
            features(v, T.ag[v.slot], ea, T.trk, T.est, hist[ag], g, a, legal);
            float lo[5]; NETS[C.net].logits(g, a, legal, lo);
            float mx = -1e9f; for (int k = 0; k < 5; k++) mx = std::max(mx, lo[k]);
            float pr[5], tot = 0; float tmp = C.greedy ? 1.f : C.temp; for (int k = 0; k < 5; k++) { pr[k] = legal[k] ? expf((lo[k] - mx) / tmp) : 0; tot += pr[k]; }
            if (C.greedy) { act = 0; for (int k = 1; k < 5; k++) if (lo[k] > lo[act]) act = k; }
            else { float u = (float)rng.uni() * tot; act = -1; for (int k = 0; k < 5; k++) if (pr[k] > 0) { act = k; u -= pr[k]; if (u < 0) break; } }
            dec[c]++; dev[c] += act != ea;
            if (tr[ag] >= 0) {
                int i = st[ag]; size_t o = (size_t)tr[ag] * 300 + i; float pot = potential(s, c);
                if (i > 0) B.rew[o - 1] = pot - lastPot[ag];
                lastPot[ag] = pot;
                for (int k = 0; k < NG; k++) B.g[o * NG + k] = g[k];
                f16* pa = B.a + o * 5 * NA; const float* sa = &a[0][0]; for (int k = 0; k < 5 * NA; k++) pa[k] = sa[k];
                float cf[NC]; criticFeatures(s, ag, cf); for (int k = 0; k < NC; k++) B.c[o * NC + k] = cf[k];
                for (int k = 0; k < 5; k++) B.legal[o * 5 + k] = legal[k];
                B.act[o] = act; B.eng[o] = ea; B.logp[o] = logf(pr[act] / tot + 1e-12f); st[ag]++;
            }
            hist[ag].prevAct = act;
        }
        static const int RA[5] = {SOUTH, NORTH, WEST, EAST, STOP};
        int before[4]; for (int k = 0; k < 4; k++) before[k] = s.a[k].carry * 2 + s.a[k].pac; int cap0 = s.caps.count();
        s.apply(ag, c ? RA[act] : act);
        if (s.caps.count() < cap0) caps[c]++;
        for (int k = 0; k < 4; k++) if ((before[k] & 1) && !s.a[k].pac && s.a[k].pos == s.a[k].start) dead[k & 1]++;
    }
    for (int ag = 0; ag < 4; ag++) if (tr[ag] >= 0) { B.len[tr[ag]] = st[ag]; if (st[ag]) B.rew[(size_t)tr[ag] * 300 + st[ag] - 1] = potential(s, ag & 1) - lastPot[ag]; }
    *outScore = s.score; int* q = outStat; q[0] = s.moves; q[1] = dead[0]; q[2] = dead[1]; q[3] = caps[0]; q[4] = caps[1]; q[5] = dev[0]; q[6] = dec[0]; q[7] = dev[1]; q[8] = dec[1];
}
// Behaviour-cloning data: replay recorded games (actions ag*8+dir in real directions) and store features + real move of both agents of one side.
void extract(int n, const int* map, const int* side, const int* off, const int* len, const uint8_t* acts, const uint64_t* seeds, f16* g, f16* a, uint8_t* legal, uint8_t* act, uint8_t* eng, int* outLen, int threads) {
    std::atomic<int> next(0); std::vector<std::thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back([&]() { for (int k; (k = next++) < n;) {
        const Map& m = *MAPS[map[k]]; const uint8_t* ac = acts + off[k]; State s; s.init(&m, ac[0] >> 3); Rng rng(seeds[k]);
        auto T = std::make_unique<Team>(); Params p; T->init(s, side[k], p, p); Hist hist[2]; int st[2] = {0, 0};
        float fg[NG], fa[5][NA]; bool lg[5]; static const int RA[5] = {SOUTH, NORTH, WEST, EAST, STOP};
        for (int i = 0; i < len[k]; i++) {
            int ag = ac[i] >> 3, c = ag & 1, eo = 1 - c, real = ac[i] & 7;
            if (c == side[k]) {
                int rd[2]; for (int z = 0; z < 2; z++) rd[z] = m.manh(s.a[ag].pos, s.a[eo + 2 * z].pos) + rng.below(13) - 6;
                View v; makeView(s, ag, v, rd); int ea = T->act(v), sl = v.slot; hist[sl].mateGoal = T->ag[1 - sl].goal;
                features(v, T->ag[sl], ea, T->trk, T->est, hist[sl], fg, fa, lg); int ra = c ? RA[real] : real;
                if (st[sl] < 300) { size_t o = ((size_t)k * 2 + sl) * 300 + st[sl]++;
                    for (int z = 0; z < NG; z++) g[o * NG + z] = fg[z];
                    const float* sa = &fa[0][0]; f16* pa = a + o * 5 * NA; for (int z = 0; z < 5 * NA; z++) pa[z] = sa[z];
                    for (int z = 0; z < 5; z++) legal[o * 5 + z] = lg[z];
                    act[o] = ra; eng[o] = ea; }
                hist[sl].prevAct = ra;
            }
            s.apply(ag, real);
        }
        outLen[2 * k] = st[0]; outLen[2 * k + 1] = st[1]; } });
    for (auto& t : th) t.join();
}
void play(int n, const Spec* specs, f16* g, f16* a, f16* c, uint8_t* legal, uint8_t* act, uint8_t* eng, float* logp, float* rew, int* len, int* score, int* stat, int threads) {
    Buf B{g, a, c, legal, act, eng, logp, rew, len}; std::atomic<int> next(0); std::vector<std::thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back([&]() { for (int k; (k = next++) < n;) game(specs[k], B, score + k, stat + 9 * k); });
    for (auto& t : th) t.join();
}
}
