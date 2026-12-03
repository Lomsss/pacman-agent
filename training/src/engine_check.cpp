#include "engine.h"
#include <chrono>
static Params parse(const char* s) {
    Params p; std::string t = s; size_t i = 0;
    while (i < t.size()) { size_t j = t.find(' ', i); if (j == std::string::npos) j = t.size(); std::string kv = t.substr(i, j - i); i = j + 1; size_t e = kv.find('='); if (e == std::string::npos) continue; std::string k = kv.substr(0, e); double v = atof(kv.c_str() + e + 1);
        if (k == "L") { p.L0 = v; p.L1 = v + 2; } else if (k == "K") p.K = v; else if (k == "H") p.H = v; else if (k == "A") p.A = v; else if (k == "R") { p.R = v; if (v) p.H = 5; } else if (k == "F") p.F = v; else if (k == "F2") p.F2 = v; else if (k == "T") p.T = v; else if (k == "G") p.G = v; else if (k == "X") p.X = v; else if (k == "P") p.P = v; else if (k == "Q") p.Q = v; else if (k == "W") p.PW = v; else if (k == "V") p.V = v; else if (k == "roam") p.roam = v; }
    return p;
}
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb"); int hd[4]; Params pr = parse(argc > 3 ? argv[3] : ""); int which = argc > 2 ? atoi(argv[2]) : 3;  // bit0 red uses engine, bit1 blue
    long n[2] = {0, 0}, ok[2] = {0, 0}; int games = 0, shown = 0; double tm = 0; long calls = 0; double mx = 0;
    while (fread(hd, 4, 4, f) == 4) {
        std::vector<char> rows(W * H); fread(rows.data(), 1, rows.size(), f);
#pragma pack(push, 1)
        struct Rec { uint8_t ag, act; int16_t rd[4]; };
#pragma pack(pop)
        std::vector<Rec> rec(hd[2]); fread(rec.data(), sizeof(Rec), rec.size(), f);
        Map m; if (!m.load(rows.data())) { printf("bad map\n"); continue; }
        State s; s.init(&m, hd[1]); Team* tm2[2] = {new Team, new Team}; for (int c = 0; c < 2; c++) tm2[c]->init(s, c, pr, pr);
        long gn = 0, gok = 0;
        for (int k = 0; k < hd[2]; k++) {
            int ag = rec[k].ag, c = ag & 1; int eo = c ? 0 : 1; int rd[2] = {rec[k].rd[eo], rec[k].rd[eo + 2]};
            if (which >> c & 1) {
                View v; makeView(s, ag, v, rd, pr.V);
                auto t0 = std::chrono::steady_clock::now(); int a = tm2[c]->act(v); double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); tm += dt; calls++; mx = std::max(mx, dt);
                static const int RA[5] = {SOUTH, NORTH, WEST, EAST, STOP}; if (c) a = RA[a];
                n[ag >> 1]++; gn++; if (a == rec[k].act) { ok[ag >> 1]++; gok++; }
                else if (shown < 12) { shown++; printf("game %d move %d agent %d: engine %d real %d mode %d pos (%d,%d) score %d goal %d\n", hd[0], k, ag, a, rec[k].act, tm2[c]->ag[ag >> 1].mode, m.X[s.a[ag].pos], m.Y[s.a[ag].pos], s.score, tm2[c]->ag[ag >> 1].goal); }
            }
            s.apply(ag, rec[k].act);
        }
        games++; if (s.score != hd[3]) printf("game %d score %d real %d\n", hd[0], s.score, hd[3]);
        delete tm2[0]; delete tm2[1];
        if (gn && gok != gn && argc > 4) printf("game %d: %ld/%ld\n", hd[0], gok, gn);
    }
    printf("games %d raider %ld/%ld = %.3f%%  sentinel %ld/%ld = %.3f%%  mean %.1f us max %.0f us\n", games, ok[0], n[0], 100.0 * ok[0] / n[0], ok[1], n[1], 100.0 * ok[1] / n[1], 1e6 * tm / calls, 1e6 * mx);
}
