// Features for the learned policy: NG global + NA per action (destination square).
#pragma once
#include "engine.h"
constexpr int NG = 71, NA = 111, NC = 66;
inline float clipf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

struct ExpTab { float t3[256], t7[256], t4[256], t10[256]; ExpTab() { for (int d = 0; d < 256; d++) { t3[d] = expf(-d / 2.5f); t7[d] = expf(-d / 7.f); t4[d] = expf(-d / 4.f); t10[d] = expf(-d / 10.f); } } };
static const ExpTab ET;

struct Hist { int prevAct = STOP, mateGoal = -1; int spot[2] = {-1, -1}; int eatN = -1, retU = 0, defN = -1, retT = 0, idleU = 0, idleT = 0; };

// g[NG], a[5][NA]; actions in red's frame. engAct = the engine's move.
inline void features(const View& v, const Agent& eng, int engAct, const Tracker& trk, const std::vector<Src>* est, Hist& h, float* g, float (*a)[NA], bool* legal) {
    const Map& m = *v.m; int sl = v.slot; const auto& me = v.tm[sl]; const auto& mt = v.tm[1 - sl];
    int p = me.pos, mate = mt.pos; auto D = [&](int x, int y) { return (int)m.dist[x][y]; };
    memset(g, 0, NG * sizeof(float)); memset(a, 0, 5 * NA * sizeof(float));
    int gq[2], ok[2]; float gw[2];
    for (int k = 0; k < 2; k++) { if (est[k].empty()) { gq[k] = v.en[k].start; gw[k] = 0; } else { gq[k] = est[k][0].q; gw[k] = est[k][0].w; } }
    ok[0] = D(p, gq[1]) < D(p, gq[0]) ? 1 : 0; ok[1] = 1 - ok[0];
    int goal = eng.goal;
    int nEat = v.eat.count(), nDef = v.def.count(), nCE = v.capEat.count(), nCD = v.capDef.count();
    int i = 0;
    g[i++] = 1; g[i++] = sl; g[i++] = clipf(v.score / 10.f, -2, 2); g[i++] = tanhf(v.score / 2.f); g[i++] = (v.score > 0) - (v.score < 0);
    g[i++] = v.left / 1200.f; g[i++] = expf(-v.left / 100.f); g[i++] = me.pac; g[i++] = me.scared / 40.f; g[i++] = me.scared > 0;
    g[i++] = std::min(me.carry, 20) / 10.f; g[i++] = me.carry > 0; g[i++] = m.bank[p] / 20.f; g[i++] = mt.pac; g[i++] = mt.scared / 40.f;
    g[i++] = std::min(mt.carry, 20) / 10.f; g[i++] = m.bank[mate] / 20.f; g[i++] = D(p, mate) / 30.f; g[i++] = nEat / 30.f; g[i++] = nDef / 30.f;
    g[i++] = nCE / 2.f; g[i++] = nCD / 2.f; g[i++] = (v.tm[0].returned + v.tm[1].returned) / 28.f; g[i++] = (v.en[0].returned + v.en[1].returned) / 28.f;
    g[i++] = std::min(me.carry + mt.carry, 30) / 10.f; g[i++] = std::min(v.en[0].carry + v.en[1].carry, 30) / 10.f;
    g[i++] = std::min(eng.stall, 40) / 40.f; g[i++] = std::min(eng.frozen, 60) / 60.f; g[i++] = eng.sortie > 0; g[i++] = eng.mode; g[i++] = goal >= 0; g[i++] = goal >= 0 ? D(p, goal) / 20.f : 0;
    g[i++] = eng.lock > 0; g[i++] = eng.biteAge < 6; g[i++] = eng.hasPlan;
    float mateNear = 0; v.eat.each([&](int f) { mateNear += ET.t7[D(mate, f)]; }); g[i++] = mateNear / 8.f;
    for (int z = 0; z < 2; z++) {
        int k = ok[z]; const auto& e = v.en[k]; int q = gq[k];
        g[i++] = e.pac; g[i++] = e.scared / 40.f; g[i++] = e.scared > 0; g[i++] = std::min(e.carry, 20) / 10.f; g[i++] = e.pos >= 0; g[i++] = gw[k];
        g[i++] = D(p, q) / 20.f; g[i++] = D(mate, q) / 20.f; g[i++] = m.bank[q] / 20.f; g[i++] = k == v.mover;
        float c2 = 0; for (auto& b : trk.mod[k].belief) c2 += (float)(b.w * b.w); g[i++] = c2;
        int dc = 60; v.capDef.each([&](int c) { dc = std::min(dc, D(q, c)); }); g[i++] = dc / 20.f;
        float nf = 0; v.def.each([&](int f) { nf += ET.t4[D(q, f)]; }); g[i++] = e.pac ? nf / 4.f : 0;
    }
    // idle counters: own turns since our team (theirs) last ate or banked
    { int ru = v.tm[0].returned + v.tm[1].returned, rt = v.en[0].returned + v.en[1].returned;
      h.idleU = (h.eatN >= 0 && nEat >= h.eatN && ru == h.retU) ? h.idleU + 1 : 0; h.idleT = (h.defN >= 0 && nDef >= h.defN && rt == h.retT) ? h.idleT + 1 : 0;
      h.eatN = nEat; h.retU = ru; h.defN = nDef; h.retT = rt;
      g[i++] = ru + me.carry >= eng.quota; g[i++] = ru + me.carry + mt.carry >= eng.quota; g[i++] = rt + std::max(v.en[0].carry, v.en[1].carry) >= eng.quota;
      g[i++] = std::min(h.idleU, 100) / 50.f; g[i++] = std::min(h.idleT, 100) / 50.f;
      for (int z = 0; z < 2; z++) { int k = ok[z], q = gq[k], o = h.spot[k] < 0 ? q : h.spot[k]; g[i++] = clipf(D(p, o) - D(p, q), -3, 3) / 2.f; g[i++] = clipf(m.bank[o] - m.bank[q], -3, 3) / 2.f; }
      h.spot[0] = gq[0]; h.spot[1] = gq[1]; }
    // --- per action ---
    static thread_local int eat[MAXN], def_[MAXN]; int ne = 0, nd = 0; v.eat.each([&](int f) { eat[ne++] = f; }); v.def.each([&](int f) { def_[nd++] = f; });
    int ce[4], cd[4], nce = 0, ncd = 0; v.capEat.each([&](int c) { if (nce < 4) ce[nce++] = c; }); v.capDef.each([&](int c) { if (ncd < 4) cd[ncd++] = c; });
    bool threat[2]; for (int k = 0; k < 2; k++) threat[k] = !v.en[k].pac && v.en[k].scared <= 3;
    static thread_local int fm[MAXN]; // ghosts' distance to each food
    for (int f = 0; f < ne; f++) { int x = 99; for (int k = 0; k < 2; k++) if (threat[k]) x = std::min(x, D(gq[k], eat[f])); fm[f] = x; }
    int nDoors = (int)m.doors.size(); int dm[MAXN / 4]; for (int b = 0; b < nDoors; b++) { int x = 99; for (int k = 0; k < 2; k++) if (threat[k]) x = std::min(x, D(gq[k], m.doors[b])); dm[b] = x; }
    int cm[4]; for (int c = 0; c < nce; c++) { int x = 99; for (int k = 0; k < 2; k++) if (threat[k]) x = std::min(x, D(gq[k], ce[c])); cm[c] = x; }
    int ocm[4]; for (int c = 0; c < ncd; c++) { int x = 99; for (int k = 0; k < 2; k++) x = std::min(x, D(gq[k], cd[c])); ocm[c] = x; }
    int pMin = 99, pSafe = 99; for (int f = 0; f < ne; f++) { int d = D(p, eat[f]); pMin = std::min(pMin, d); if (fm[f] > d) pSafe = std::min(pSafe, d); }
    int pCap = 99; for (int c = 0; c < nce; c++) pCap = std::min(pCap, D(p, ce[c]));
    int which = v.capEat == eng.caps0 ? 0 : 1;
    static thread_local int gmin[MAXN]; for (int r = 0; r < m.n; r++) { int y = 99; for (int k = 0; k < 2; k++) if (threat[k]) y = std::min(y, D(gq[k], r)); gmin[r] = y; }
    for (int act = 0; act < 5; act++) {
        int q = m.nb[p][act]; legal[act] = q >= 0; if (q < 0) continue;
        float* x = a[act]; int j = 0;
        x[j++] = act == STOP; x[j++] = act != STOP && h.prevAct != STOP && act == REV[h.prevAct]; x[j++] = act == engAct; x[j++] = act == h.prevAct;
        x[j++] = m.home[q]; x[j++] = m.home[p] && !m.home[q]; x[j++] = !m.home[p] && m.home[q]; x[j++] = m.isdoor[q]; x[j++] = m.deg[q] / 4.f;
        x[j++] = m.mouth[q] >= 0 ? D(q, m.mouth[q]) / 10.f : 0; x[j++] = m.homeMouth[q] >= 0 ? D(q, m.homeMouth[q]) / 10.f : 0;
        x[j++] = v.eat.get(q); x[j++] = v.capEat.get(q); x[j++] = m.bank[q] / 20.f; x[j++] = m.bank[q] - m.bank[p];
        int c12 = 0, c40 = 0; for (int r : eng.recent) c12 += r == q; for (int r : eng.trail) c40 += r == q; x[j++] = c12 / 4.f; x[j++] = c40 / 8.f;
        x[j++] = D(q, mate) / 30.f; x[j++] = D(q, mate) - D(p, mate); x[j++] = goal >= 0 ? D(q, goal) - D(p, goal) : 0;
        x[j++] = h.mateGoal >= 0 ? D(q, h.mateGoal) / 20.f : 0; x[j++] = h.mateGoal >= 0 ? D(q, h.mateGoal) - D(p, h.mateGoal) : 0;
        int em = -99, op = 0; for (int b = 0; b < nDoors; b++) { int mg = dm[b] - D(q, m.doors[b]); em = std::max(em, mg); op += mg > 0; } x[j++] = clipf(em / 10.f, -1.5f, 1.5f); x[j++] = op / 10.f; x[j++] = em > 0;
        // food
        int mn = 99, mn2 = 99, ms = 99, cs = 0; float s3 = 0, s7 = 0, z3 = 0, z7 = 0; int bestF = -1;
        for (int f = 0; f < ne; f++) { int d = D(q, eat[f]); if (d < mn) { mn2 = mn; mn = d; bestF = f; } else if (d < mn2) mn2 = d; s3 += ET.t3[d]; s7 += ET.t7[d]; if (fm[f] > d) { cs++; z3 += ET.t3[d]; z7 += ET.t7[d]; ms = std::min(ms, d); } }
        x[j++] = std::min(mn, 40) / 20.f; x[j++] = std::min(mn2, 40) / 20.f; x[j++] = s3 / 3.f; x[j++] = s7 / 8.f; x[j++] = std::min(ms, 40) / 20.f; x[j++] = z3 / 3.f; x[j++] = z7 / 8.f; x[j++] = cs / 30.f;
        x[j++] = ne ? mn - pMin : 0; x[j++] = (ms < 99 && pSafe < 99) ? clipf(ms - pSafe, -2, 2) : 0;
        if (bestF >= 0) { int f = eat[bestF]; x[j] = m.mouth[f] >= 0 ? D(f, m.mouth[f]) / 10.f : 0; x[j + 1] = clipf((fm[bestF] - mn) / 10.f, -1, 1); } j += 2;
        // capsules
        int cb = -1; for (int c = 0; c < nce; c++) if (cb < 0 || D(q, ce[c]) < D(q, ce[cb])) cb = c;
        if (cb >= 0) { int d = D(q, ce[cb]); x[j] = 1; x[j + 1] = d / 20.f; x[j + 2] = clipf((cm[cb] - d) / 10.f, -1, 1); x[j + 3] = d - pCap; x[j + 4] = cm[cb] > d; } j += 5;
        int ob = -1; for (int c = 0; c < ncd; c++) if (ob < 0 || D(q, cd[c]) < D(q, cd[ob])) ob = c;
        if (ob >= 0) { int d = D(q, cd[ob]); x[j] = 1; x[j + 1] = d / 20.f; x[j + 2] = clipf((ocm[ob] - d) / 10.f, -1, 1); } j += 3;
        float o4 = 0, o10 = 0; for (int f = 0; f < nd; f++) { int d = D(q, def_[f]); o4 += ET.t4[d]; o10 += ET.t10[d]; } x[j++] = o4 / 4.f; x[j++] = o10 / 10.f;
        // enemies
        for (int z = 0; z < 2; z++) {
            int k = ok[z]; const auto& e = v.en[k]; int eq = gq[k], d = D(q, eq), dl = d - D(p, eq);
            float w1 = 0, w2 = 0, w4 = 0; for (auto& b : trk.mod[k].belief) { int bd = D(q, b.q); if (bd <= 4) { w4 += b.w; if (bd <= 2) { w2 += b.w; if (bd <= 1) w1 += b.w; } } }
            if (threat[k]) {
                x[j] = d == 0; x[j + 1] = d == 1; x[j + 2] = d == 2; x[j + 3] = d == 3; x[j + 4] = d == 4 || d == 5; x[j + 5] = std::min(d, 40) / 20.f; x[j + 6] = dl; x[j + 7] = w1; x[j + 8] = w2; x[j + 9] = w4;
                if (!m.home[q] && !m.home[eq]) { bool s = q != eq && m.held[which][m.aix[q] * m.na + m.aix[eq]]; x[j + 10] = s; x[j + 11] = !s; }
                x[j + 12] = m.home[q] ? 1 : 0;
            }
            j += 13;
            if (!e.pac && e.scared > 3) { x[j] = std::min(d, 40) / 20.f; x[j + 1] = dl; x[j + 2] = e.scared > 2 * d + 1; x[j + 3] = clipf((e.scared - d) / 20.f, -1, 2); }
            j += 4;
            if (e.pac) {
                x[j] = d == 0; x[j + 1] = d == 1; x[j + 2] = d == 2; x[j + 3] = d == 3; x[j + 4] = std::min(d, 40) / 20.f; x[j + 5] = dl; x[j + 6] = w1; x[j + 7] = w4;
                if (m.home[q] && m.home[eq]) { bool hold = q == eq || !m.lost[m.hix[q] * m.nh + m.hix[eq]]; x[j + 8] = hold; x[j + 9] = !hold; }
                int cut = -99; for (int b : m.doors) cut = std::max(cut, D(q, b) - D(eq, b)); x[j + 10] = clipf(cut / 10.f, -1.5f, 1.5f); x[j + 11] = cut <= 0;
            } else {
                int cut = -99; for (int b : m.doors) cut = std::max(cut, D(q, b) - D(eq, b)); x[j + 10] = m.home[q] ? clipf(cut / 10.f, -1.5f, 1.5f) : 0;
            }
            j += 12;
        }
        // exits not next to a ghost, territory, exposed food, race home
        { auto md = [&](int r) { int y = 99; for (int k = 0; k < 2; k++) if (threat[k]) y = std::min(y, D(gq[k], r)); return y; };
          int e1 = 0, e2 = 0; for (int e = 0; e < m.deg[q]; e++) { int r = m.edge[q][e]; bool fr = m.home[r] || v.capEat.get(r); int y = fr ? 99 : md(r); e1 += y > 1; e2 += y > 2; }
          x[j++] = e1 / 4.f; x[j++] = e2 / 4.f;
          int mine = 0; for (int r = 0; r < m.n; r++) if (!m.home[r] && D(q, r) < gmin[r]) mine++; x[j++] = mine / (float)m.na;
          for (int z = 0; z < 2; z++) { int k = ok[z], c = 0; for (int f = 0; f < nd; f++) c += D(gq[k], def_[f]) < std::min(D(q, def_[f]), D(mate, def_[f])); x[j++] = c / 30.f; }
          x[j++] = clipf((md(q) - m.bank[q]) / 10.f, -2, 2); }
        if (j > NA) { fprintf(stderr, "NA %d\n", j); abort(); }
    }
    if (i > NG) { fprintf(stderr, "NG %d\n", i); abort(); }
}

// Full-information critic features for team `color`, at a decision of agent idx (red frame).
inline void criticFeatures(const State& s, int idx, float* c) {
    const Map& m = *s.m; int n = m.n, col = idx & 1; auto R = [&](int p) { return col ? n - 1 - p : p; };
    auto D = [&](int x, int y) { return (int)m.dist[x][y]; }; memset(c, 0, NC * sizeof(float)); int i = 0;
    int score = col ? -s.score : s.score; float t = s.left / 1200.f; int us = col, them = 1 - col;
    int cu = s.a[us].carry + s.a[us + 2].carry, ct = s.a[them].carry + s.a[them + 2].carry;
    c[i++] = score / 10.f; c[i++] = tanhf(score / 2.f); c[i++] = (score > 0) - (score < 0); c[i++] = t; c[i++] = expf(-s.left / 100.f); c[i++] = cu / 10.f; c[i++] = ct / 10.f;
    c[i++] = tanhf((score + 0.5f * (cu - ct)) / (1.f + 6.f * sqrtf(t))); c[i++] = tanhf(score / (0.5f + 3.f * sqrtf(t))); c[i++] = tanhf((score + cu - ct) / (1.f + 6.f * sqrtf(t)));
    Bits own = s.food & m.homeBits, oth = minus(s.food, m.homeBits); int fo = own.count(), ft = oth.count(); if (col) std::swap(fo, ft);
    c[i++] = ft / 30.f; c[i++] = fo / 30.f; Bits oc = s.caps & m.homeBits, tc = minus(s.caps, m.homeBits); int no = oc.count(), nt = tc.count(); if (col) std::swap(no, nt); c[i++] = nt / 2.f; c[i++] = no / 2.f;
    c[i++] = (s.a[us].returned + s.a[us + 2].returned) / 28.f; c[i++] = (s.a[them].returned + s.a[them + 2].returned) / 28.f;
    c[i++] = (idx >> 1);
    int ag[4] = {us, us + 2, them, them + 2};
    Bits fu = col ? rotate(own, n) : oth, fd = col ? rotate(oth, n) : own;  // what we eat / defend, our frame
    for (int k = 0; k < 4; k++) {
        const Ag& A = s.a[ag[k]]; int p = R(A.pos); bool mine = k < 2;
        c[i++] = A.pac; c[i++] = A.scared / 40.f; c[i++] = A.carry / 10.f; c[i++] = m.bank[p] / 20.f; c[i++] = A.pac ? A.carry * m.bank[p] / 100.f : 0;
        int md = 60; (mine ? fu : fd).each([&](int f) { md = std::min(md, D(p, f)); }); c[i++] = md / 20.f;
        int mo = m.mouth[p]; c[i++] = (mine && mo >= 0) ? D(p, mo) / 10.f : 0;
        Bits cp = mine ? (col ? rotate(oc, n) : tc) : (col ? rotate(tc, n) : oc); int dc = 60; cp.each([&](int x) { dc = std::min(dc, D(p, x)); }); c[i++] = dc / 20.f;
        c[i++] = s.turn == ag[k];
    }
    for (int x = 0; x < 2; x++) for (int y = 2; y < 4; y++) { const Ag &A = s.a[ag[x]], &B = s.a[ag[y]]; int d = D(A.pos, B.pos); c[i++] = std::min(d, 30) / 15.f; c[i++] = (A.pac && !B.pac && B.scared <= d) ? expf(-d / 3.f) * (1 + A.carry / 5.f) : 0; c[i++] = (B.pac && !A.pac && A.scared <= d) ? expf(-d / 3.f) * (1 + B.carry / 5.f) : 0; }
    c[i++] = D(s.a[us].pos, s.a[us + 2].pos) / 30.f;
    if (i > NC) { fprintf(stderr, "NC %d\n", i); abort(); }
}
