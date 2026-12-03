// Port of my_team.py (Raider / Sentinel) with the style switches of pf/st.py.
#pragma once
#include "tracker.h"
#include <set>
#include <map>
constexpr int TRIP_POOL = 8, TRIP_DEPTH = 3, TRIP_DOORS = 3, TRIP_EVALS = 600, TRIP_STEPS = 60000;
constexpr double TRIP_HOME = 0.36;
constexpr int STALL = 8, ROAM_STALL = 16, ROAM_MIN = 6, ROAM_TRIED = 4, ESC_MIN = 1;

struct Params {
    int L0 = 7, L1 = 9, LB = 16; double K = 1, TH = 0.36, PH = 0.36; int H = 2;
    int A = 0;                                 // sentinel raids: -1 never, 1 when nobody invades, 2 always
    int R = 0, F = 16, F2 = 0;                 // 2Pac capsule recipe
    int T = 0, G = 1;                          // turtle when ahead by >= G
    int X = 0;                                 // no crossing next to an awake guard
    int P = 0, Q = 0, PW = 7;                  // capsule puncher
    double E = 0;                              // random move rate
    int V = 0;                                 // full vision
    int roam = 1, escape = 1, trips = 1;       // switches
};

struct Ghosts { int n = 0; struct G { int cnt; int16_t sq[12]; int scared; } g[4]; };

struct Agent {
    const Map* m; int slot; bool guarding; Params pr; Rng rng{7};
    std::vector<int> recent, trail;            // oldest first, capped 12 / 40
    int goal, lockGoal, lock, roam, bite, biteAge, stall, foodLeft, frozen, sortie;
    std::vector<int> goalHist, tried, plan; bool hasPlan, hasCommit, hasBoard; int commitGoal; double commitCost;
    std::vector<std::pair<int, int>> taboo; int board[3]; Bits defended, caps0;
    struct Prev { bool set = false; int16_t pos[2]; bool pac[2]; } prev;
    double quota;
    int mode;                                  // last decision: 0 raid, 1 defend (for features)

    void init(const Map* mm, int sl, const View& v, const Params& p) {
        m = mm; slot = sl; guarding = sl == 1; pr = p; recent.clear(); trail.clear(); goal = lockGoal = roam = bite = -1; lock = 0; biteAge = 99; stall = foodLeft = frozen = sortie = 0;
        goalHist.clear(); tried.clear(); plan.clear(); hasPlan = hasCommit = hasBoard = false; taboo.clear();
        defended = v.def | v.capDef; caps0 = v.capEat; quota = (v.eat.count() + v.def.count()) / 2.0 - 2; prev.set = false; mode = 0;
    }
    int D(int a, int b) const { return m->dist[a][b]; }
    template <class V> static void push(std::vector<V>& d, V x, size_t cap) { d.push_back(x); if (d.size() > cap) d.erase(d.begin()); }

    // Dijkstra: cost (double), first action, parent, discovery order.
    struct Routes { double cost[MAXN]; int8_t act[MAXN]; int16_t parent[MAXN]; bool has[MAXN]; int16_t order[MAXN]; int no; };
    void routes(int origin, const double* risk, bool homeOnly, Routes& r) const {
        int n = m->n; memset(r.has, 0, n); r.no = 0;
        static thread_local std::vector<std::pair<double, int>> heap; heap.clear();
        auto cmp = [](const std::pair<double, int>& a, const std::pair<double, int>& b) { return a > b; };
        r.cost[origin] = 0; r.act[origin] = STOP; r.has[origin] = true; r.parent[origin] = -1; r.order[r.no++] = origin; heap.push_back({0.0, origin});
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), cmp); auto [g, p] = heap.back(); heap.pop_back();
            if (g != r.cost[p]) continue;
            for (int e = 0; e < m->deg[p]; e++) {
                int q = m->edge[p][e]; if (homeOnly && !m->home[q]) continue;
                double nw = g + 1 + (risk ? risk[q] : 0);
                if (!r.has[q] || nw < r.cost[q]) {
                    if (!r.has[q]) { r.has[q] = true; r.order[r.no++] = q; }
                    r.cost[q] = nw; r.act[q] = p == origin ? m->eact[p][e] : r.act[p]; r.parent[q] = p;
                    heap.push_back({nw, q}); std::push_heap(heap.begin(), heap.end(), cmp);
                }
            }
        }
    }
    static void trace(const Routes& r, int q, std::vector<int>& path) { path.clear(); for (; q >= 0; q = r.parent[q]) path.push_back(q); std::reverse(path.begin(), path.end()); }
    bool descent(int q, int goal_, std::vector<int>& path) const {
        path.assign(1, q);
        while (path.back() != goal_) {
            int c = path.back(), here = D(c, goal_), step = -1;
            for (int e = 0; e < m->deg[c]; e++) if (D(m->edge[c][e], goal_) == here - 1) { step = m->edge[c][e]; break; }
            if (step < 0 || path.size() > 200) return false;
            path.push_back(step);
        }
        return true;
    }
    void chase(Ghosts::G& g, int target) const {
        int16_t out[64]; int c = 0;
        for (int i = 0; i < g.cnt; i++) {
            int s = g.sq[i]; int16_t opt[5]; int no = 0; opt[no++] = s;
            for (int e = 0; e < m->deg[s]; e++) if (!m->home[m->edge[s][e]]) opt[no++] = m->edge[s][e];
            int best = 9999; for (int k = 0; k < no; k++) best = std::min(best, D(opt[k], target));
            for (int k = 0; k < no; k++) if (D(opt[k], target) == best) { bool dup = false; for (int z = 0; z < c; z++) if (out[z] == opt[k]) { dup = true; break; } if (!dup) out[c++] = opt[k]; }
        }
        if (c > 12) { std::sort(out, out + c, [&](int a, int b) { int da = D(a, target), db = D(b, target); return da != db ? da < db : a < b; }); c = 12; }
        g.cnt = c; memcpy(g.sq, out, c * sizeof(int16_t));
    }
    // verdict: 1 safe, 0 caught, -1 open
    int survive(const std::vector<int>& path, Ghosts& gh, int& t, const Bits& caps, bool bank) const {
        auto on = [&](int q) { for (int k = 0; k < gh.n; k++) if (gh.g[k].scared <= t) for (int i = 0; i < gh.g[k].cnt; i++) if (gh.g[k].sq[i] == q) return true; return false; };
        for (size_t k = 1; k < path.size(); k++) {
            int q = path[k]; t++;
            if (caps.get(q) || (bank && m->home[q])) return 1;
            if (on(q)) return 0;
            for (int j = 0; j < gh.n; j++) chase(gh.g[j], q);
            if (on(q)) return 0;
        }
        return -1;
    }
    struct Row { int16_t d[MAXN]; int slack, scared; };
    void flood(int g, int only, int16_t* d) const {  // only: -1 all, 0 away cells, 1 home cells
        for (int i = 0; i < m->n; i++) d[i] = INFD;
        int16_t q[MAXN]; int a = 0, b = 0; q[b++] = g; d[g] = 0;
        while (a < b) { int p = q[a++]; for (int e = 0; e < m->deg[p]; e++) { int r = m->edge[p][e]; if (d[r] == INFD && (only < 0 || m->home[r] == only)) { d[r] = d[p] + 1; q[b++] = r; } } }
    }

    // ---- one decision -------------------------------------------------------
    const View* v; std::vector<Src>* est; int p, mate; bool legal[5];
    int actTo(int from, int to) const { for (int e = 0; e < m->deg[from]; e++) if (m->edge[from][e] == to) return m->eact[from][e]; return STOP; }

    int choose(const View& view, std::vector<Src>* estimates_, Tracker& trk) {
        v = &view; est = estimates_; const auto& me = v->tm[slot]; p = me.pos; mate = v->tm[1 - slot].pos;
        for (int a = 0; a < 5; a++) legal[a] = m->nb[p][a] >= 0;
        push(recent, p, 12); push(trail, p, 40);
        Bits now = v->def | v->capDef, missing = minus(defended, now); defended = now; biteAge++;
        if (missing.any()) { int b = -1; missing.each([&](int q) { if (b < 0 || D(p, q) < D(p, b)) b = q; }); bite = b; biteAge = 0; }
        trk.observe(*v, missing, est);
        return decide();
    }

    int decide() {
        const auto& me = v->tm[slot]; const auto& mt = v->tm[1 - slot];
        int inv[2], ni = 0; for (int k = 0; k < 2; k++) if (v->en[k].pac) inv[ni++] = k;
        int score = v->score, moves = (v->left + 3) / 4;
        bool dc = ni == 2 && me.scared <= 15 && (guarding || (!me.pac && !m->home[mate]));
        bool emergency = dc || (score > 0 && moves < 24);
        bool visNear = false; for (int k = 0; k < ni; k++) if (v->en[inv[k]].pos >= 0 && D(p, v->en[inv[k]].pos) <= 2) visNear = true;
        int wake = 99; for (int k = 0; k < 2; k++) if (!v->en[k].pac) wake = std::min(wake, v->en[k].scared);
        bool assist;
        if (pr.A == 0 && !pr.R) assist = (!ni && (me.scared > 8 || score < 0 || (moves < 150 && score <= 0))) || me.scared > 15;
        else if (pr.A == 0 || (pr.R && pr.A == 1)) assist = !ni || wake > 10 || me.scared > 15;
        else if (pr.A == -1) assist = me.scared > 15;
        else if (pr.A == 1) assist = !ni || me.scared > 15;
        else assist = true;
        int bd[3] = {score, v->def.count() + v->capDef.count(), v->eat.count()};
        bool held = ni || mt.pac;
        frozen = (hasBoard && bd[0] == board[0] && bd[1] == board[1] && bd[2] == board[2] && held) ? frozen + 1 : 0;
        memcpy(board, bd, sizeof bd); hasBoard = true;
        sortie = score <= 0 ? std::max(0, sortie - 1) : 0;
        if (guarding && frozen >= 50 && score <= 0 && moves > 100) sortie = 100;
        int g = -1; for (int k = 0; k < 2; k++) if (v->en[k].pos >= 0 && !v->en[k].pac) if (g < 0 || D(p, v->en[k].pos) < D(p, g)) g = v->en[k].pos;
        int result = -1;
        if (me.pac && score < 0 && g >= 0 && trail.size() == 40) {
            int u[4], nu = 0; for (int q : trail) { bool s = false; for (int i = 0; i < nu; i++) if (u[i] == q) s = true; if (!s) { if (nu == 4) break; u[nu++] = q; } }
            if (nu <= 3) { int best = -1; for (int e = 0; e < m->deg[p]; e++) if (best < 0 || D(m->edge[p][e], g) < D(m->edge[p][best], g)) best = e; result = m->eact[p][best]; }
        }
        bool deterministic = result >= 0;
        bool defend = ((guarding && !assist) || emergency || visNear) && !me.pac;
        if (sortie) defend = emergency && !me.pac;
        if (pr.P) {
            if (!me.pac && wake == 0 && score >= pr.Q && !v->capEat.any()) defend = true;
            if (pr.P >= 2 && !me.pac && wake == 0 && score >= pr.Q) for (int k = 0; k < 2; k++) if (v->en[k].pos >= 0 && !v->en[k].pac && D(p, v->en[k].pos) <= pr.PW) defend = true;
        }
        if (pr.T && score >= std::max(1, pr.G) && !me.pac) defend = true;
        int action = result;
        if (!deterministic) {
            mode = defend;
            if (defend) action = doDefend(inv, ni);
            else { bool recall = guarding && ni && me.scared < 5 && !sortie; action = raid(moves, recall || emergency, wake); }
            if (pr.escape && me.pac && legal[action]) {
                int awake = -1, na = 0; for (int k = 0; k < 2; k++) if (v->en[k].pos >= 0 && !v->en[k].pac && v->en[k].scared <= 2) { awake = v->en[k].pos; na++; }
                if (na == 1 && me.carry >= ESC_MIN) {
                    int which = v->capEat == caps0 ? 0 : 1; const auto& H = m->held[which]; int gi = m->home[awake] ? -1 : m->aix[awake];
                    auto ok = [&](int q) { if (m->home[q] || v->capEat.get(q)) return true; return gi >= 0 && q != awake && H[m->aix[q] * m->na + gi]; };
                    int nx = m->nb[p][action];
                    if (!ok(nx)) {
                        int best = -1, bk[3]; 
                        for (int e = 0; e <= m->deg[p]; e++) {
                            int q = e < m->deg[p] ? m->edge[p][e] : p, a = e < m->deg[p] ? m->eact[p][e] : STOP;
                            if (!ok(q)) continue;
                            int key[3] = {goal >= 0 ? D(q, goal) : 0, m->bank[q], q};
                            if (best < 0 || std::lexicographical_compare(key, key + 3, bk, bk + 3)) { best = a; memcpy(bk, key, sizeof key); }
                        }
                        if (best >= 0) action = best;
                    }
                }
            }
        }
        if (!legal[action]) { for (int a = 0; a < 5; a++) if (legal[a]) { action = a; break; } }
        if (pr.X && !deterministic) {
            int nx = m->nb[p][action];
            if (!me.pac && !m->home[nx]) for (int k = 0; k < 2; k++) if (v->en[k].pos >= 0 && !v->en[k].pac && v->en[k].scared == 0 && D(nx, v->en[k].pos) <= 2) { action = STOP; break; }
        }
        if (pr.E > 0 && !deterministic && rng.uni() < pr.E) { int c = 0, l[5]; for (int a = 0; a < 5; a++) if (legal[a]) l[c++] = a; action = l[rng.below(c)]; }
        prev.set = true; for (int k = 0; k < 2; k++) { prev.pos[k] = v->en[k].pos; prev.pac[k] = v->en[k].pac; }
        return action;
    }

    // ---- raid ---------------------------------------------------------------
    Routes rt; double risk[MAXN], danger[MAXN]; std::vector<int> food, capsL, cand; struct GS { int pos, scared; }; GS ghosts[2]; int ng;

    int safeStep(int planned, const int* active, int na, int) {
        if (!na) return planned;
        auto slack = [&](int q) { if (m->home[q] || v->capEat.get(q)) return 8; int b = 9999; for (int k = 0; k < na; k++) b = std::min(b, D(active[k], q)); return b; };
        if (slack(m->nb[p][planned]) > 1) return planned;
        int best = -1, bc = 0, bs = 0;
        for (int e = 0; e <= m->deg[p]; e++) {
            int q = e < m->deg[p] ? m->edge[p][e] : p, a = e < m->deg[p] ? m->eact[p][e] : STOP; int s = slack(q);
            if (s <= 1) continue;
            int c = 0; for (int r : recent) c += r == q;
            if (best < 0 || c < bc || (c == bc && -s < bs)) { best = a; bc = c; bs = -s; }
        }
        return best < 0 ? planned : best;
    }

    bool unreachable(const std::vector<int>& path, int t0, const std::vector<Row>& rows) const {
        for (size_t k = 1; k < path.size(); k++) {
            int q = path[k], t = t0 + (int)k; if (m->home[q]) continue;
            for (auto& r : rows) if (t > r.scared && r.d[q] <= t + r.slack) return false;
        }
        return true;
    }

    int raid(int moves, bool recall, int wake) {
        const auto& me = v->tm[slot]; int carried = me.carry;
        food.clear(); v->eat.each([&](int q) { food.push_back(q); });
        ng = 0; for (int k = 0; k < 2; k++) if (v->en[k].pos >= 0 && !v->en[k].pac) ghosts[ng++] = {v->en[k].pos, v->en[k].scared};
        bool guard = false; for (int k = 0; k < ng; k++) if (ghosts[k].scared <= 5 && D(p, ghosts[k].pos) <= 6) guard = true;
        stall = (!carried && guard && (int)food.size() == foodLeft) ? stall + 1 : 0; foodLeft = (int)food.size();
        if (hasPlan) { auto it = std::find(plan.begin(), plan.end(), p); if (it != plan.end()) plan.erase(plan.begin(), it); else hasPlan = false; }
        bool start = !hasPlan && stall >= STALL && !recall;
        std::vector<Row> rows; bool haveRows = false;
        if ((hasPlan && !recall) || start) {
            haveRows = true;
            for (int k = 0; k < 2 && haveRows; k++) {
                if (est[k].empty()) { haveRows = false; break; }
                int gq = est[k][0].q; double bw = est[k][0].w; for (auto& s : est[k]) if (s.w > bw) { bw = s.w; gq = s.q; }
                Row r; flood(gq, v->en[k].pac ? -1 : 0, r.d); r.slack = v->en[k].pos >= 0 ? 0 : 2; r.scared = v->en[k].scared; rows.push_back(r);
            }
        }
        auto unr = [&](const std::vector<int>& path, int t0) { return haveRows && unreachable(path, t0, rows); };
        if (start) hasPlan = haveRows && foray(rows);
        if (!recall && hasPlan && plan.size() > 1 && unr(plan, 0)) { int step = actTo(p, plan[1]); stall = 0; return step; }
        hasPlan = false;
        if (pr.roam && !recall && !carried && !me.pac && v->score <= 0) { int s = roaming(); if (s >= 0) return s; } else roam = -1;
        int n = m->n; for (int i = 0; i < n; i++) risk[i] = 0; for (int i = 0; i < n; i++) danger[i] = 0;
        static const double RW[5] = {60, 38, 10, 2.8, 0.8};
        for (int k = 0; k < 2; k++) {
            if (v->en[k].pac || v->en[k].scared > 5) continue;
            for (auto& s : est[k]) {
                const auto& b = m->ball[s.q];
                for (size_t i = 0; i < b.size(); i += 2) { int q = b[i]; if (m->home[q] || v->capEat.get(q)) continue; risk[q] += pr.K == 1 ? s.w * RW[b[i + 1]] : pr.K * s.w * RW[b[i + 1]]; }
                for (int q : food) { int mo = m->mouth[q]; if (mo < 0) continue; int slack = D(s.q, mo) - D(p, q) - D(q, mo); if (slack <= 1) danger[q] += s.w * std::min(16, 3 + D(q, mo) * 2); }
            }
        }
        for (size_t i = 0; i < recent.size(); i++) {
            int q = recent[i]; bool firstSeen = true; for (size_t j = 0; j < i; j++) if (recent[j] == q) firstSeen = false;
            if (!firstSeen) continue; int c = 0; for (int r : recent) c += r == q; risk[q] += 0.65 * std::max(0, c - 1);
        }
        routes(p, risk, false, rt);
        const auto& doors = m->doors;
        int bank = doors[0]; for (int b : doors) if (rt.cost[b] < rt.cost[bank]) bank = b;
        int score = v->score, returned = v->tm[0].returned + v->tm[1].returned;
        int limit = score >= 0 ? pr.L0 : pr.L1;
        if (v->en[0].pac && v->en[1].pac) limit = pr.LB;
        bool chain = false; int capBonus; 
        if (pr.R) { v->capEat.each([&](int q) { if (rt.cost[q] < wake - 1) chain = true; }); if (wake > 0) limit = pr.F; }
        int near = 999; for (int q : food) near = std::min(near, D(p, q));
        bool full = carried >= limit && (near > 1 || carried >= limit + 2);
        bool cash = carried && (returned + carried >= quota || moves <= m->bank[p] + 8 || full || rt.cost[bank] <= 2 || near >= m->bank[p] + 3 ||
                                (pr.R && 0 < wake && wake < 99 && wake <= m->bank[p] + 4 && !chain));
        if (pr.F2 && 0 < wake && wake < 99 && wake > m->bank[p] + 4 && returned + carried < quota && moves > m->bank[p] + 8) cash = false;
        int active[2], na = 0; for (int k = 0; k < 2; k++) if (!v->en[k].pac && v->en[k].scared <= 3 && v->en[k].pos >= 0) active[na++] = v->en[k].pos;
        if (na && me.pac) {
            auto md = [&](int b) { int x = 9999; for (int k = 0; k < na; k++) x = std::min(x, D(active[k], b)); return x; };
            double bp = 0; int bb = -1;
            for (int b : doors) { int lead = md(b) - D(p, b); double pc = rt.cost[b] + 3 * std::max(0, 2 - lead); if (bb < 0 || pc < bp) { bb = b; bp = pc; } }
            bank = bb; int window = md(bank) - D(p, bank); if (carried && 0 <= window && window <= 1) cash = true;
        }
        { int bg = -1; for (int k = 0; k < ng; k++) { int gq = ghosts[k].pos; if (ghosts[k].scared > 2 * D(p, gq) + 1 && !m->home[gq] && D(p, gq) <= pr.H) if (bg < 0 || rt.cost[gq] < rt.cost[bg]) bg = gq; }
          if (bg >= 0 && moves > m->bank[p] + 12) { goal = bg; return rt.act[bg]; } }
        if (me.pac && (cash || recall || food.empty())) { goal = bank; return safeStep(rt.act[bank], active, na, 0); }
        cand = food; v->capEat.each([&](int q) { cand.push_back(q); });
        if (pr.P && wake == 0 && score >= pr.Q && v->capEat.any()) { cand.clear(); v->capEat.each([&](int q) { cand.push_back(q); }); }
        if (cand.empty()) return rt.act[bank];
        bool lowScared = false; for (int k = 0; k < 2; k++) if (!est[k].empty() && v->en[k].scared < 7) lowScared = true;
        capBonus = (food.size() < 5 || lowScared) ? 4 : 1;
        if (pr.R) capBonus = wake == 0 ? 12 : (wake < 12 ? 30 : -20);
        auto isIn = [&](int q) { return std::find(cand.begin(), cand.end(), q) != cand.end(); };
        size_t nr = recent.size();
        bool cycling = nr >= 6 && recent[nr - 1] == recent[nr - 3] && recent[nr - 3] == recent[nr - 5] && recent[nr - 2] == recent[nr - 4] && recent[nr - 1] != recent[nr - 2];
        int loop = 0, tn = (int)trail.size();
        for (int k = 3; k < 21 && !loop; k++) {
            if (tn < 2 * k) break;
            bool eq = true; for (int i = 0; i < k && eq; i++) eq = trail[tn - k + i] == trail[tn - 2 * k + i];
            if (!eq) continue;
            int u[3], nu = 0; for (int i = tn - k; i < tn && nu < 3; i++) { bool s = false; for (int j = 0; j < nu; j++) s |= u[j] == trail[i]; if (!s) u[nu++] = trail[i]; }
            if (nu > 2) loop = k;
        }
        for (size_t i = 0; i < taboo.size();) { if (--taboo[i].second <= 0) taboo.erase(taboo.begin() + i); else i++; }
        auto distinctGoals = [&]() { for (size_t i = 1; i < goalHist.size(); i++) if (goalHist[i] != goalHist[0]) return true; return false; };
        if (cycling && goal >= 0 && score <= 0) {
            if (!distinctGoals()) { bool f = false; for (auto& t : taboo) if (t.first == goal) { t.second = 20; f = true; } if (!f) taboo.push_back({goal, 20}); lock = 0; }
            else { lockGoal = goal; lock = 8; }
        } else if (loop && goal >= 0 && score <= 0 && !carried && distinctGoals()) { lockGoal = goal; lock = D(p, goal) + 2; }
        int minSc = std::min(v->en[0].scared, v->en[1].scared);
        auto extra = [&](int q) {
            double pf = danger[q]; for (auto& t : taboo) if (D(q, t.first) <= 3) { pf += 12; break; }
            if (v->capEat.get(q)) { pf -= capBonus; if (minSc > 10) pf += 20; }
            if (!m->home[mate] && D(mate, q) + 1 < D(p, q)) pf += 4;
            return pf;
        };
        auto price = [&](int q) { return rt.cost[q] + pr.PH * m->bank[q] + extra(q) - 1.5 * (q == goal); };
        if (lock > 0 && isIn(lockGoal)) { lock--; goal = lockGoal; }
        else {
            lock = 0; std::vector<std::pair<double, int>> ranked; for (int q : cand) ranked.push_back({price(q), q});
            std::stable_sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) { return a.first < b.first; });
            int choice = ranked[0].second;
            bool threat = false; for (int k = 0; k < ng; k++) if (ghosts[k].scared <= 5 && D(p, ghosts[k].pos) <= 10) threat = true;
            if (me.pac || m->bank[p] <= 1) {
                int tr = pr.trips ? trips(ranked, extra, carried, limit, threat) : -1;
                if (tr >= 0) choice = tr;
                else { bool near7 = false; for (int k = 0; k < ng; k++) if (ghosts[k].scared == 0 && D(p, ghosts[k].pos) <= 7) near7 = true; if (near7) choice = verified(ranked, carried, choice); }
            }
            bool kept = hasCommit && isIn(commitGoal) && rt.cost[commitGoal] <= commitCost + 2;
            int nb = 0; for (int q : recent) nb += m->bank[q] <= 2;
            bool stalled = recent.size() == 12 && nb >= 10;
            if (me.pac || !(kept || stalled)) hasCommit = false;
            else { if (kept) choice = commitGoal; commitCost = kept ? rt.cost[choice] - 1 : rt.cost[choice]; commitGoal = choice; hasCommit = true; }
            goal = choice;
        }
        push(goalHist, goal, 4);
        if (me.pac) return safeStep(rt.act[goal], active, na, 0);
        return rt.act[goal];
    }

    int roaming() {
        if (roam < 0) {
            bool awake = false; for (int k = 0; k < ng; k++) if (ghosts[k].scared <= 5) awake = true;
            if (stall < ROAM_STALL || !awake || food.empty()) return -1;
            std::vector<int> u; for (size_t i = trail.size() > 16 ? trail.size() - 16 : 0; i < trail.size(); i++) if (std::find(u.begin(), u.end(), trail[i]) == u.end()) u.push_back(trail[i]);
            if (u.size() > 4) return -1;
            int16_t row[MAXN]; flood(p, 1, row);
            std::vector<std::array<int16_t, MAXN>> away; for (int k = 0; k < ng; k++) if (ghosts[k].scared <= 5) { away.emplace_back(); flood(ghosts[k].pos, 0, away.back().data()); }
            int best = -1, bl = 0;
            for (int b : m->doors) {
                int rb = row[b] == INFD ? 0 : row[b]; if (rb < ROAM_MIN) continue;
                bool okk = true; for (int t : tried) if (D(b, t) < 3) okk = false;
                if (!okk) continue;
                int mn = 9999; for (auto& w : away) for (int e = 0; e < m->deg[b]; e++) { int q = m->edge[b][e]; if (!m->home[q]) mn = std::min(mn, w[q] == INFD ? 99 : (int)w[q]); }
                int lead = mn - row[b] - 1;
                if (best < 0 || lead > bl || (lead == bl && b > best)) { best = b; bl = lead; }
            }
            if (best < 0) { tried.clear(); return -1; }
            roam = best; push(tried, best, ROAM_TRIED);
        }
        if (p == roam) {
            int b = roam; roam = -1; stall = 0; hasCommit = false; taboo.clear();
            int f = food[0]; for (int q : food) if (D(b, q) < D(b, f)) f = q;
            lockGoal = f; lock = D(b, f) + 2; return -1;
        }
        int16_t row[MAXN]; flood(roam, 1, row);
        int best = -1, bq = -1; for (int e = 0; e < m->deg[p]; e++) { int q = m->edge[p][e]; if (row[q] == INFD) continue; if (best < 0 || row[q] < row[bq] || (row[q] == row[bq] && q < bq)) { best = m->eact[p][e]; bq = q; } }
        if (best < 0) { roam = -1; return -1; }
        goal = roam; return best;
    }

    bool foray(const std::vector<Row>& rows) {
        std::vector<int> fs = food; std::stable_sort(fs.begin(), fs.end(), [&](int a, int b) { return D(p, a) < D(p, b); });
        if (fs.size() > 20) fs.resize(20);
        std::vector<int> best, out, back; bool have = false;
        for (int f : fs) {
            if (!descent(p, f, out)) continue;
            if ((have && out.size() >= best.size()) || !unreachable(out, 0, rows)) continue;
            std::vector<int> ds = m->doors; std::stable_sort(ds.begin(), ds.end(), [&](int a, int b) { return D(f, a) < D(f, b); });
            for (int k = 0; k < TRIP_DOORS && k < (int)ds.size(); k++) {
                if (descent(f, ds[k], back) && unreachable(back, (int)out.size() - 1, rows)) {
                    if (!have || out.size() + back.size() - 1 < best.size()) { best = out; best.insert(best.end(), back.begin() + 1, back.end()); have = true; }
                    break;
                }
            }
        }
        if (have) plan = best;
        return have;
    }

    // ---- multi-dot trips ------------------------------------------------------
    struct TS { int verdict = 2; Ghosts gh; int t = 0; };  // verdict 2 = None state, -1 open, 0 caught, 1 safe
    int workEvals, workSteps;
    template <class F> int trips(const std::vector<std::pair<double, int>>& ranked, F extra, int carried, int limit, bool threatened) {
        int pool[TRIP_POOL], np = 0; for (auto& r : ranked) { if (np == TRIP_POOL) break; pool[np++] = r.second; }
        double ex[TRIP_POOL]; for (int i = 0; i < np; i++) ex[i] = extra(pool[i]);
        Ghosts seen; for (int k = 0; k < ng; k++) { auto& g = seen.g[seen.n++]; g.cnt = 1; g.sq[0] = ghosts[k].pos; g.scared = ghosts[k].scared; }
        Ghosts every = seen; bool blind = false;
        for (int k = 0; k < 2; k++) if (v->en[k].pos < 0 && !v->en[k].pac) {
            if (est[k].empty()) { blind = true; continue; }
            auto& g = every.g[every.n++]; g.cnt = 0; for (auto& s : est[k]) g.sq[g.cnt++] = s.q; g.scared = v->en[k].scared;
        }
        workEvals = workSteps = 0; double best = 0; int bestQ = -1; bool haveBest = false;
        struct Leg { bool done = false, ok = false; std::vector<int> path; };
        static thread_local std::vector<Leg> legs; int nd = (int)m->doors.size();
        legs.assign(np * (np + nd), Leg());
        auto leg = [&](int a, int bIdx, bool door) -> Leg& { Leg& l = legs[a * (np + nd) + (door ? np + bIdx : bIdx)]; if (!l.done) { l.done = true; l.ok = descent(pool[a], door ? m->doors[bIdx] : pool[bIdx], l.path); } return l; };
        std::vector<std::vector<int>> dord(np);
        auto doorOrder = [&](int a) -> std::vector<int>& { auto& o = dord[a]; if (o.empty()) { for (int i = 0; i < nd; i++) o.push_back(i); int q = pool[a]; std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return D(q, m->doors[x]) < D(q, m->doors[y]); }); } return o; };
        auto replay = [&](const TS& s, const std::vector<int>* path, bool bank, TS& o) {
            o = s; if (s.verdict == 2 || s.verdict != -1) return;
            if (!path) { o.verdict = 0; return; }
            int sq = 0; for (int k = 0; k < s.gh.n; k++) sq += s.gh.g[k].cnt;
            workSteps += ((int)path->size() - 1) * sq;
            o.verdict = survive(*path, o.gh, o.t, v->capEat, bank);
        };
        auto back = [&](int a, const TS* const* states, int ns) -> int {
            if (!ns) return m->bank[pool[a]];
            auto& o = doorOrder(a);
            for (int k = 0; k < TRIP_DOORS && k < nd; k++) {
                Leg& l = leg(a, o[k], true); bool all = true; TS tmp;
                for (int i = 0; i < ns && all; i++) { replay(*states[i], l.ok ? &l.path : nullptr, true, tmp); if (tmp.verdict != 1) all = false; }
                if (all) return D(pool[a], m->doors[o[k]]);
            }
            return -1;
        };
        auto grow = [&](auto&& self, int* trip, int len, double mv, double cost, int value, int dots, const TS& watch, const TS& alarm) -> void {
            if (workEvals >= TRIP_EVALS || workSteps >= TRIP_STEPS) return;
            workEvals++;
            int a = trip[len - 1]; bool over = carried + dots > limit;
            if (over && blind) return;
            const TS* st[2]; int ns = 0; if (watch.verdict != 2) st[ns++] = &watch; if (over && alarm.verdict != 2) st[ns++] = &alarm;
            int home = back(a, st, ns);
            if (home >= 0) { double rate = value / std::max(1.0, mv + pr.TH * home + cost); if (!haveBest || rate > best) { best = rate; bestQ = trip[0]; haveBest = true; } }
            if (len >= TRIP_DEPTH) return;
            for (int b = 0; b < np; b++) {
                bool in = false; for (int i = 0; i < len; i++) in |= trip[i] == b;
                if (in) continue;
                const std::vector<int>* path = nullptr; bool need = watch.verdict != 2 || alarm.verdict != 2;
                if (need) { Leg& l = leg(a, b, false); path = l.ok ? &l.path : nullptr; }
                TS step, al; replay(watch, path, false, step);
                if (step.verdict == 0) continue;
                replay(alarm, path, false, al);
                trip[len] = b; self(self, trip, len + 1, mv + D(pool[a], pool[b]), cost + ex[b], value + 1, dots + !v->capEat.get(pool[b]), step, al);
            }
        };
        TS watch, alarm; if (threatened) { watch.verdict = -1; watch.gh = seen; }
        if (every.n && carried + TRIP_DEPTH > limit) { alarm.verdict = -1; alarm.gh = every; }
        std::vector<int> path;
        for (int a = 0; a < np; a++) {
            bool need = watch.verdict != 2 || alarm.verdict != 2; if (need) trace(rt, pool[a], path);
            TS step, al; replay(watch, need ? &path : nullptr, false, step);
            if (step.verdict == 0) continue;
            replay(alarm, need ? &path : nullptr, false, al);
            int trip[TRIP_DEPTH + 1] = {a};
            grow(grow, trip, 1, rt.cost[pool[a]], ex[a] - 1.5 * (pool[a] == goal), 1, !v->capEat.get(pool[a]), step, al);
        }
        return haveBest ? pool[bestQ] : -1;
    }

    int verified(const std::vector<std::pair<double, int>>& ranked, int carried, int choice) {
        Ghosts g0; for (int k = 0; k < ng; k++) { auto& g = g0.g[g0.n++]; g.cnt = 1; g.sq[0] = ghosts[k].pos; g.scared = ghosts[k].scared; }
        std::vector<int> path;
        for (size_t i = 0; i < ranked.size() && i < 6; i++) {
            int q = ranked[i].second; Ghosts g = g0; int t = 0; trace(rt, q, path); int vd = survive(path, g, t, v->capEat, false);
            if (vd < 0) {
                vd = 0; std::vector<int> ds = m->doors; std::stable_sort(ds.begin(), ds.end(), [&](int a, int b) { return D(q, a) < D(q, b); });
                for (int k = 0; k < 6 && k < (int)ds.size(); k++) { std::vector<int> pp; if (!descent(q, ds[k], pp)) continue; Ghosts gg = g; int tt = t; if (survive(pp, gg, tt, v->capEat, true) == 1) { vd = 1; break; } }
            }
            if (vd) return q;
        }
        if (carried) {
            std::vector<int> ds = m->doors; std::stable_sort(ds.begin(), ds.end(), [&](int a, int b) { return rt.cost[a] < rt.cost[b]; });
            for (int b : ds) { Ghosts g = g0; int t = 0; trace(rt, b, path); if (survive(path, g, t, v->capEat, true) == 1) return b; }
        }
        return choice;
    }

    // ---- defend ---------------------------------------------------------------
    int penCount(int inv, int guard) const {  // -1 = a door is reachable first
        const uint8_t* row = m->dist[guard]; int16_t re[MAXN]; memset(re, -1, sizeof(int16_t) * m->n);
        int16_t q[MAXN]; int a = 0, b = 0; q[b++] = inv; re[inv] = 0;
        while (a < b) { int s = q[a++]; if (m->isdoor[s]) return -1; for (int e = 0; e < m->deg[s]; e++) { int x = m->edge[s][e]; if (m->home[x] && re[x] < 0 && re[s] + 1 < row[x]) { re[x] = re[s] + 1; q[b++] = x; } } }
        return b;
    }
    int doDefend(const int* inv, int ni) {
        routes(p, nullptr, true, rt); std::vector<int> doors; for (int b : m->doors) if (rt.has[b]) doors.push_back(b);
        if (doors.empty()) { for (int a = 0; a < 5; a++) if (legal[a]) return a; }
        const auto& me = v->tm[slot];
        struct Si { int i, q; double w; }; std::vector<Si> si;
        for (int k = 0; k < ni; k++) for (auto& s : est[inv[k]]) if (rt.has[s.q]) si.push_back({inv[k], s.q, s.w});
        if (me.scared && !si.empty()) {
            int seen = si[0].q; for (auto& s : si) if (rt.cost[s.q] < rt.cost[seen]) seen = s.q;
            int ex = m->doors[0]; for (int b : m->doors) if (D(seen, b) < D(seen, ex)) ex = b;
            int best = -1; std::array<int, 3> bk{};
            for (int e = -1; e < m->deg[p]; e++) {
                int q = e < 0 ? p : m->edge[p][e], a = e < 0 ? STOP : m->eact[p][e]; if (!rt.has[q]) continue;
                int near = 9999; for (auto& s : si) near = std::min(near, D(q, s.q));
                std::array<int, 3> key = {std::max(0, 3 - near) * 10 + abs(near - 3), D(q, ex), m->bank[q]};
                if (best < 0 || key < bk) { best = a; bk = key; }
            }
            return best;
        }
        if (!si.empty()) {
            std::vector<int> seen; for (int k = 0; k < ni; k++) if (v->en[inv[k]].pos >= 0) seen.push_back(v->en[inv[k]].pos);
            std::set<int> baited; v->capDef.each([&](int c) { baited.insert(m->homeMouth[c]); });
            std::vector<std::array<int, 3>> traps; std::vector<int> trapM; bool haveTrap = false; std::array<double, 4> bt{};
            for (int q : seen) {
                int mo = m->homeMouth[q]; if (mo < 0 || !rt.has[mo] || baited.count(mo) || rt.cost[mo] > D(q, mo)) continue;
                if (ni > 1 && !guarding && m->home[mate] && !v->tm[1 - slot].scared && D(mate, mo) <= rt.cost[mo]) continue;
                std::array<double, 4> k = {rt.cost[mo], (double)mo, (double)q, (double)mo}; if (!haveTrap || k < bt) { bt = k; haveTrap = true; }
            }
            if (haveTrap) {
                std::sort(seen.begin(), seen.end());
                for (int q : seen) if (rt.has[q] && rt.cost[q] <= 1) return rt.act[q];
                int mo = (int)bt[3]; return p == mo ? STOP : rt.act[mo];
            }
            const Si* bs = nullptr; double bp = 0;
            for (auto& s : si) { bool pc = ni > 1 && D(mate, s.q) < rt.cost[s.q]; double pri = rt.cost[s.q] + 6 * pc - 2 * std::min(4, v->en[s.i].carry) - 3 * s.w; if (!bs || pri < bp) { bs = &s; bp = pri; } }
            int i = bs->i, iq = bs->q; const auto& en = v->en[i];
            if (rt.cost[iq] <= 1 && en.pos >= 0) return rt.act[iq];
            if (en.pos >= 0) {
                int at = en.pos, best = -1;
                if (m->home[p] && m->home[at]) for (int e = 0; e <= m->deg[p]; e++) {
                    int q = e < m->deg[p] ? m->edge[p][e] : p; if (!m->home[q] || !rt.has[q]) continue;
                    if (!(q == at || !m->lost[m->hix[q] * m->nh + m->hix[at]])) continue;
                    if (best < 0 || D(q, at) < D(best, at) || (D(q, at) == D(best, at) && q < best)) best = q;
                }
                if (best >= 0) return rt.act[best];
                if (en.carry >= 2) {
                    auto opts = [&](int q, int* o) { int c = 0; o[c++] = q; for (int e = 0; e < m->deg[q]; e++) if (m->home[m->edge[q][e]]) o[c++] = m->edge[q][e]; return c; };
                    int rs[5], nr = opts(iq, rs); std::array<int, 4> bk{}; int bq = -1;
                    for (int e = -1; e < m->deg[p]; e++) {
                        int q = e < 0 ? p : m->edge[p][e]; if (!rt.has[q]) continue;
                        int pn = penCount(iq, q); if (pn < 0) continue;
                        int ns[5], nn = opts(q, ns); bool all = true;
                        for (int a = 0; a < nr && all; a++) { if (rs[a] == q) continue; bool any = false; for (int b = 0; b < nn && !any; b++) any = penCount(rs[a], ns[b]) >= 0; all = any; }
                        if (!all) continue;
                        std::array<int, 4> key = {m->manh(q, iq) >= SIGHT, pn, D(q, iq), q}; if (bq < 0 || key < bk) { bq = q; bk = key; }
                    }
                    if (bq >= 0) return rt.act[bq];
                }
            }
            std::vector<int> goals; if (en.carry >= 2) goals = doors; else { defended.each([&](int q) { goals.push_back(q); }); if (goals.empty()) goals = doors; }
            int gl = goals[0]; for (int q : goals) if (D(iq, q) < D(iq, gl)) gl = q;
            int length = D(iq, gl), tg = -1;
            for (int k = 0; k < rt.no; k++) { int q = rt.order[k]; if (rt.cost[q] <= D(iq, q) && D(iq, q) + D(q, gl) == length) if (tg < 0 || D(iq, q) < D(iq, tg) || (D(iq, q) == D(iq, tg) && rt.cost[q] < rt.cost[tg])) tg = q; }
            return rt.act[tg >= 0 ? tg : iq];
        }
        if (prev.set && !ni && !me.scared) for (int k = 0; k < 2; k++) {
            int door = prev.pos[k], now = v->en[k].pos;
            if (door >= 0 && m->isdoor[door] && rt.has[door] && prev.pac[k] && now >= 0 && D(door, now) == 1) return rt.act[door];
        }
        if (ni && biteAge <= 6 && bite >= 0 && rt.has[bite]) return rt.act[bite];
        int best = -1; double bc = 0; long gateTotal;
        for (int b : doors) {
            int l[4] = {9999, 9999, 9999, 9999}, c = 0; defended.each([&](int f) { int x = D(b, f); c++; for (int k = 0; k < 4; k++) if (x < l[k]) std::swap(x, l[k]); });
            c = std::min(c, 4); int sum = 0; for (int k = 0; k < c; k++) sum += l[k];
            double entry = 0; bool he = false; for (int k = 0; k < 2; k++) for (auto& s : est[k]) if (!m->home[s.q]) { double x = D(b, s.q) + 4 * (1 - s.w); if (!he || x < entry) { entry = x; he = true; } }
            gateTotal = 0; for (int g : doors) gateTotal += D(b, g);
            double cv = (double)sum / std::max(1, c) + 0.8 * entry + 0.1 * rt.cost[b] + 0.25 * gateTotal / doors.size();
            if (best < 0 || cv < bc) { best = b; bc = cv; }
        }
        return rt.act[best];
    }
};

struct Team {  // two engine agents sharing a tracker
    Agent ag[2]; Tracker trk; std::vector<Src> est[2]; bool ready = false;
    void init(const State& s, int color, const Params& p0, const Params& p1) {
        int rd[2] = {0, 0}; View v; 
        for (int k = 0; k < 2; k++) { makeView(s, color + 2 * k, v, rd); ag[k].init(s.m, k, v, k ? p1 : p0); if (!k) trk.init(s.m, v); }
    }
    int act(const View& v) { return ag[v.slot].choose(v, est, trk); }
};
