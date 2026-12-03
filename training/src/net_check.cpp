// net_check rec.bin weights.f32 color(0 red,1 blue): replays a recording and compares the net agent's moves.
#include "net.h"
#include <chrono>
int main(int argc, char** argv) {
    FILE* w = fopen(argv[2], "rb"); std::vector<float> p(NPARAM); if (fread(p.data(), 4, NPARAM, w) != NPARAM) return 1; Net net; net.load(p.data());
    int col = atoi(argv[3]); FILE* f = fopen(argv[1], "rb"); int hd[4]; long n = 0, ok = 0; int shown = 0, games = 0; double sum = 0, wins = 0;
#pragma pack(push, 1)
    struct Rec { uint8_t ag, act; int16_t rd[4]; };
#pragma pack(pop)
    while (fread(hd, 4, 4, f) == 4) {
        std::vector<char> rows(W * H); fread(rows.data(), 1, rows.size(), f); std::vector<Rec> rec(hd[2]); fread(rec.data(), sizeof(Rec), rec.size(), f);
        Map m; m.load(rows.data()); State s; s.init(&m, hd[1]); Team* T = new Team; Params pr; T->init(s, col, pr, pr); Hist hist[2];
        float g[NG], a[5][NA]; bool legal[5];
        for (int k = 0; k < hd[2]; k++) {
            int ag = rec[k].ag, c = ag & 1, eo = 1 - c; int rd[2] = {rec[k].rd[eo], rec[k].rd[eo + 2]};
            if (c == col) {
                View v; makeView(s, ag, v, rd); int ea = T->act(v); hist[v.slot].mateGoal = T->ag[1 - v.slot].goal;
                features(v, T->ag[v.slot], ea, T->trk, T->est, hist[v.slot], g, a, legal);
                float lo[5]; net.logits(g, a, legal, lo); int act = 0; for (int x = 1; x < 5; x++) if (lo[x] > lo[act]) act = x;
                static const int RA[5] = {SOUTH, NORTH, WEST, EAST, STOP}; int real = c ? RA[rec[k].act] : rec[k].act;
                n++; ok += act == real;
                if (act != real && shown++ < 10) { std::vector<float> l(lo, lo + 5); std::sort(l.rbegin(), l.rend()); printf("game %d move %d agent %d net %d real %d eng %d gap %.4f mode %d\n", hd[0], k, ag, act, real, ea, l[0] - l[1], T->ag[v.slot].mode); }
                hist[v.slot].prevAct = real;
            }
            s.apply(ag, rec[k].act);
        }
        games++; int sc = col ? -s.score : s.score; sum += sc; wins += sc > 0; delete T;
    }
    printf("games %d moves %ld agree %.3f%%  wins %.1f%% margin %+.2f\n", games, n, 100.0 * ok / n, 100 * wins / games, sum / games);
}
