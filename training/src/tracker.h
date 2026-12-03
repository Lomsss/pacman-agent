// Exact port of OpponentModel + pinpoint (my_team.py): insertion-ordered float arithmetic included.
#pragma once
#include "sim.h"
constexpr double STOP_WEIGHT = 0.02, BACK_WEIGHT = 0.05;

struct Src { int16_t q; double w; };

// What one agent sees, always in red's frame (blue is rotated).
struct View {
    const Map* m;
    int slot;                    // 0 = raider, 1 = sentinel (index in team)
    int index;                   // real agent index 0..3
    int mover;                   // enemy slot that moved just before us
    struct E { int16_t pos, start; bool pac; int scared, carry, returned, reading; int16_t truth; } en[2];
    struct T { int16_t pos; bool pac; int scared, carry, returned; } tm[2];
    Bits eat, def, capEat, capDef;   // their food/capsules we eat, ours we defend
    int score, left;
};

inline Bits rotate(const Bits& b, int n) { Bits r; r.clear(); b.each([&](int i) { r.set(n - 1 - i); }); return r; }

// Builds the observation of agent idx; noise: readings for the two enemies (slot order), already noisy.
inline void makeView(const State& s, int idx, View& v, const int* readings, bool fullVision = false) {
    const Map* m = s.m; int n = m->n; bool blue = idx & 1; v.m = m; v.index = idx; v.slot = idx >> 1;
    auto R = [&](int p) { return blue ? n - 1 - p : p; };
    int off = blue ? 1 : 0, eo = blue ? 0 : 1;
    for (int k = 0; k < 2; k++) {
        const Ag& t = s.a[off + 2 * k]; v.tm[k] = {(int16_t)R(t.pos), t.pac != 0, t.scared, t.carry, t.returned};
        const Ag& e = s.a[eo + 2 * k];
        bool seen = fullVision || m->manh(e.pos, s.a[off].pos) <= SIGHT || m->manh(e.pos, s.a[off + 2].pos) <= SIGHT;
        v.en[k] = {(int16_t)(seen ? R(e.pos) : -1), (int16_t)R(e.start), e.pac != 0, e.scared, e.carry, e.returned, readings[k], (int16_t)R(e.pos)};
    }
    int mv = (idx + 3) & 3; v.mover = mv >> 1;
    Bits own = s.food & m->homeBits, oc = s.caps & m->homeBits;
    Bits oth = minus(s.food, m->homeBits), otc = minus(s.caps, m->homeBits);
    if (!blue) { v.eat = oth; v.def = own; v.capEat = otc; v.capDef = oc; }
    else { v.eat = rotate(own, n); v.def = rotate(oth, n); v.capEat = rotate(oc, n); v.capDef = rotate(otc, n); }
    v.score = blue ? -s.score : s.score; v.left = s.left;
}

struct OppModel {
    const Map* m; int spawn, pin;
    struct P { int16_t here, before; double w; };
    std::vector<Src> belief;     // insertion ordered
    std::vector<P> pairs;        // insertion ordered
    void init(const Map* mm, int sp) { m = mm; spawn = sp; pin = -1; belief.assign(1, {(int16_t)sp, 1.0}); pairs.assign(1, {(int16_t)sp, (int16_t)sp, 1.0}); }
    static int adj(const Map* m, int a, int b) { for (int e = 0; e < m->deg[a]; e++) if (m->edge[a][e] == b) return 1; return 0; }
    void update(const View& v, int k, const Bits& missing, bool moved) {
        const View::E& e = v.en[k]; int me = v.tm[v.slot].pos, mate = v.tm[1 - v.slot].pos;
        if (e.pos >= 0) {
            int16_t q = e.pos; std::vector<P> np;
            bool have = false; for (auto& p : pairs) if (p.here == q) { have = true; break; }
            if (moved || !have) {
                if (moved) for (auto& b : belief) if (adj(m, b.q, q)) np.push_back({q, b.q, b.w});
                if (np.empty()) np.push_back({q, q, 1.0});
            } else for (auto& p : pairs) if (p.here == q) np.push_back(p);
            pairs.swap(np); belief.assign(1, {q, 1.0}); return;
        }
        if (pin >= 0) { int16_t q = pin; pin = -1; belief.assign(1, {q, 1.0}); pairs.assign(1, {q, q, 1.0}); return; }
        auto compatible = [&](int q) {
            if ((m->home[q] != 0) != e.pac) return false;
            int d1 = m->manh(me, q); if (d1 <= SIGHT || m->manh(mate, q) <= SIGHT) return false;
            return abs(e.reading - d1) <= 6;
        };
        // pairs -> spread, keeping first-insertion order; slot 4 = "before == here".
        static thread_local std::vector<int32_t> at; static thread_local std::vector<P> np;
        if (at.size() != (size_t)MAXN * MAXN) at.assign((size_t)MAXN * MAXN, -1);
        np.clear();
        auto add = [&](int16_t h, int16_t b, double w) { int32_t& s = at[h * MAXN + b]; if (s < 0) { s = (int32_t)np.size(); np.push_back({h, b, 0.0 + w}); } else np[s].w += w; };
        if (!moved) for (auto& p : pairs) add(p.here, p.before, p.w);
        else for (auto& p : pairs) {
            double ws[5]; int16_t qs[5]; int c = 0; qs[c] = p.here; ws[c++] = STOP_WEIGHT;
            for (int x = 0; x < m->deg[p.here]; x++) { int16_t q = m->edge[p.here][x]; qs[c] = q; ws[c++] = (q == p.before && p.before != p.here) ? BACK_WEIGHT : 1.0; }
            double total = 0; for (int i = 0; i < c; i++) total += ws[i];
            for (int i = 0; i < c; i++) add(qs[i], qs[i] == p.here ? p.before : p.here, p.w * ws[i] / total);
        }
        for (auto& p : np) at[p.here * MAXN + p.before] = -1;
        double spread[MAXN]; int16_t ord[MAXN]; int no = 0; static thread_local uint8_t has[MAXN];
        memset(has, 0, sizeof has);
        for (auto& p : np) { if (!has[p.here]) { has[p.here] = 1; ord[no++] = p.here; spread[p.here] = 0.0; } spread[p.here] += p.w; }
        static thread_local std::vector<Src> post; post.clear();
        for (int i = 0; i < no; i++) if (compatible(ord[i])) post.push_back({ord[i], spread[ord[i]]});
        if (post.empty()) {
            if (compatible(spawn)) post.push_back({(int16_t)spawn, 1.0});
            else for (int q = 0; q < m->n; q++) if (compatible(q)) post.push_back({(int16_t)q, 1.0});
        }
        if (e.pac) for (auto& p : post) if (missing.get(p.q)) p.w *= 9;
        std::stable_sort(post.begin(), post.end(), [](const Src& a, const Src& b) { return a.w > b.w; });
        double total = 0; for (auto& p : post) total += p.w;
        belief.clear(); static thread_local double bel[MAXN], mass[MAXN]; static thread_local uint8_t inb[MAXN], inm[MAXN];
        memset(inb, 0, sizeof inb); memset(inm, 0, sizeof inm);
        for (auto& p : post) { double w = p.w / total; belief.push_back({p.q, w}); bel[p.q] = w; inb[p.q] = 1; }
        for (auto& p : np) if (inb[p.here]) { if (!inm[p.here]) { inm[p.here] = 1; mass[p.here] = 0; } mass[p.here] += p.w; }
        pairs.clear();
        for (auto& p : np) if (inb[p.here] && mass[p.here] > 0) pairs.push_back({p.here, p.before, p.w / mass[p.here] * bel[p.here]});
        for (auto& b : belief) if (!inm[b.q]) pairs.push_back({b.q, b.q, b.w});
    }
};

// Shared by the two agents of a team.
struct Tracker {
    OppModel mod[2]; bool first = true; Bits def; 
    struct Old { bool set = false, pac = false; int carry = 0, returned = 0, scared = 0; } old[2];
    void init(const Map* m, const View& v) { for (int k = 0; k < 2; k++) { mod[k].init(m, v.en[k].start); old[k] = Old(); } first = true; }
    // missing: resources gone since this agent's own last turn
    void observe(const View& v, const Bits& missing, std::vector<Src>* est) {
        Bits now = v.def | v.capDef; int known[2] = {-1, -1};
        Bits gone = minus(first ? now : def, now);
        if (gone.count() == 1) { int q = -1; gone.each([&](int i) { q = i; }); known[v.mover] = q; }
        def = now; first = false;
        for (int k = 0; k < 2; k++) {
            const View::E& e = v.en[k]; Old& o = old[k];
            if (o.set && o.pac && !e.pac && o.carry && !e.carry && e.returned == o.returned) known[k] = e.start;
            else if (o.set && o.scared > 1 && !e.scared) known[k] = e.start;
            o = {true, e.pac, e.carry, e.returned, e.scared};
        }
        for (int k = 0; k < 2; k++) if (known[k] >= 0 && v.en[k].pos < 0) mod[k].pin = known[k];
        for (int k = 0; k < 2; k++) {
            mod[k].update(v, k, missing, k == v.mover);
            est[k].assign(mod[k].belief.begin(), mod[k].belief.begin() + std::min<size_t>(4, mod[k].belief.size()));
        }
    }
};
