"""timing.py agent.py opp.py [n]: per-move wall time of the agent (ms) in real-engine games."""
import sys, os, time, random, io, contextlib
import rec
def run(agent, opp, gid, rows, seed):
    import contest.capture as cap, contest.layout as layout
    random.seed(seed); lay = layout.Layout('x', [rows[k * 34:k * 34 + 34] for k in range(18)])
    t0 = time.perf_counter(); ma = rec.load(agent, 'a_mod'); imp = time.perf_counter() - t0; mb = rec.load(opp, 'b_mod')
    st = cap.GameState(); st.initialize(lay, 4); st.data.timeleft = 1200
    ra, ba = ma.create_team(0, 2, True), mb.create_team(1, 3, False); ags = [ra[0], ba[0], ra[1], ba[1]]; T = []
    reg = []
    with contextlib.redirect_stdout(io.StringIO()):
        for g in ags:
            t0 = time.perf_counter(); g.register_initial_state(st.deep_copy()); reg.append(time.perf_counter() - t0)
        i = 0
        for t in range(1200):
            obs = ags[i].observation_function(st.deep_copy()); t0 = time.perf_counter(); act = ags[i].get_action(obs); dt = time.perf_counter() - t0
            if i % 2 == 0: T.append(dt)
            st = st.generate_successor(i, act); i = (i + 1) % 4
            if st.data._win: break
    T.sort(); print('%s score %d import %.0f ms register %.2f s  move mean %.2f ms p99 %.1f max %.1f ms' % (gid, st.data.score, imp * 1e3, max(reg[0], reg[2]), 1e3 * sum(T) / len(T), 1e3 * T[int(.99 * len(T))], 1e3 * T[-1]), flush=True)
M = rec.maps(); rg = random.Random(5)
for k in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3): run(os.path.join(rec.CWD, sys.argv[1]), os.path.join(rec.CWD, sys.argv[2]), *rg.choice(M), k)
