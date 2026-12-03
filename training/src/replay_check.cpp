#include "sim.h"
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb"); int hd[7]; int ok = 0, bad = 0, illegal = 0, endbad = 0; long moves = 0;
    while (fread(hd, 4, 7, f) == 7) {
        std::vector<char> rows(hd[3] * hd[4]); fread(rows.data(), 1, rows.size(), f);
        std::vector<uint8_t> acts(hd[5]); fread(acts.data(), 1, acts.size(), f);
        Map m; if (!m.load(rows.data())) { printf("map %d failed\n", hd[0]); bad++; continue; }
        State s; s.init(&m, acts[0] >> 3); bool il = false; int k = 0;
        for (; k < hd[5]; k++) { int ag = acts[k] >> 3, a = acts[k] & 7; if (ag != s.turn || m.nb[s.a[ag].pos][a] < 0 || s.over) { il = true; break; } s.apply(ag, a); }
        moves += k; illegal += il; bool good = !il && s.score == hd[6]; ok += good; bad += !good; endbad += !s.over;
        if (!good && bad < 10) printf("game %d: sim %d real %d at %d/%d illegal %d\n", hd[0], s.score, hd[6], k, hd[5], il);
    }
    printf("ok %d bad %d illegal %d not-over-at-end %d moves %ld\n", ok, bad, illegal, endbad, moves);
}
