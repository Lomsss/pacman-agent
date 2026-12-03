"""rec.py red.py blue.py outfile n seed [procs]: play n real-engine games on random contest maps, recording actions and sonar readings.
Record: int32 tag, starter, nmoves, score; rows; per move: uint8 agent, action, int16 readings[4]."""
import sys, os, struct, random, importlib.util, io, contextlib
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; sys.path.insert(0, R + 'pacman-contest/src')
CWD = os.getcwd()  # agent paths on the command line are relative to where we were started
os.chdir(R + 'pacman-contest/src/contest')
S = os.path.dirname(os.path.abspath(__file__)) + '/'
DIR = {'North': 0, 'South': 1, 'East': 2, 'West': 3, 'Stop': 4}
def maps():
    d = open(S + 'games.bin', 'rb').read(); o = 0; out = []
    while o < len(d):
        gid, r, b, W, H, n, sc = struct.unpack_from('<iiiiiii', d, o); o += 28
        out.append((gid, d[o:o + W * H].decode())); o += W * H + n
    return out
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
def play(a):
    red, blue, gid, rows, seed = a
    import contest.capture as cap, contest.layout as layout
    rng = random.Random(seed); random.seed(seed)
    lay = layout.Layout('x', [rows[k * 34:k * 34 + 34] for k in range(18)])
    mr, mb = load(red, 'red_team_mod'), load(blue, 'blue_team_mod')
    st = cap.GameState(); st.initialize(lay, 4); st.data.timeleft = 1200
    starter = rng.randint(0, 1)
    ra, ba = mr.create_team(0, 2, True), mb.create_team(1, 3, False)
    ags = [ra[0], ba[0], ra[1], ba[1]]
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        for g in ags: g.register_initial_state(st.deep_copy())
        i = starter
        for t in range(1200):
            obs = ags[i].observation_function(st.deep_copy())
            rd = list(obs.agent_distances) if obs.agent_distances else [0] * 4
            act = ags[i].get_action(obs)
            out.append((i, DIR[act], rd)); st = st.generate_successor(i, act); i = (i + 1) % 4
            if st.data._win: break
    b = struct.pack('<iiii', gid, starter, len(out), int(st.data.score)) + rows.encode()
    for i, a, rd in out: b += struct.pack('<BBhhhh', i, a, *[int(x) for x in rd])
    return b
if __name__ == '__main__':
    red, blue, outf = (os.path.join(CWD, x) for x in sys.argv[1:4]); n, seed = int(sys.argv[4]), int(sys.argv[5])
    M = maps(); rg = random.Random(seed); jobs = [(red, blue, *rg.choice(M), seed * 1000 + k) for k in range(n)]
    with Pool(int(sys.argv[6]) if len(sys.argv) > 6 else 8) as p:
        with open(outf, 'wb') as f:
            for b in p.imap_unordered(play, jobs): f.write(b)
    print('ok', n)
