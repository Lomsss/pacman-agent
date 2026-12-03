"""export.py: every replay in ../replays (ds "old") and ../replays_new (ds "new") -> games.bin and games.json.

games.bin, per game: int32 id, red team, blue team, W, H, moves, final score; the W*H layout characters; one byte per move
(agent * 8 + direction). games.json: team ids and per-game metadata. Scores come from replaying the moves in the contest engine.
"""
import glob, json, os, pickle, struct, sys
from multiprocessing import Pool
S = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(S)
sys.path.insert(0, os.path.join(R, 'pacman-contest', 'src'))
DIR = {'North': 0, 'South': 1, 'East': 2, 'West': 3, 'Stop': 4}
ALLOW = {('contest.layout', 'Layout'), ('contest.game', 'Grid'), ('contest.game', 'Agent')}


class Safe(pickle.Unpickler):
    """Replays are untrusted pickles: only the contest's data classes may be built."""
    def find_class(self, module, name):
        if (module, name) in ALLOW:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def read(path):
    from contest.capture import GameState
    with open(path, 'rb') as f:
        d = Safe(f, encoding='utf-8').load()
    st = GameState(); st.initialize(d['layout'], 4); st.data.timeleft = 1200
    for i, a in d['actions']:
        st = st.generate_successor(i, a)
    return d['layout'].layout_text, d['red_team_name'].strip(), d['blue_team_name'].strip(), [(i, DIR[a]) for i, a in d['actions']], int(st.data.score)


if __name__ == '__main__':
    files = [(p, 'old') for p in sorted(glob.glob(R + '/replays/*.replay'))] + [(p, 'new') for p in sorted(glob.glob(R + '/replays_new/*.replay'))]
    with Pool() as pool:
        games = pool.map(read, [p for p, _ in files], chunksize=8)
    teams, meta = {}, []
    with open(os.path.join(S, 'games.bin'), 'wb') as out:
        for (p, ds), (rows, red, blue, acts, score) in zip(files, games):
            gid = int(os.path.basename(p)[6:-7])
            for t in (red, blue):
                teams.setdefault(t, len(teams))
            W, H = len(rows[0]), len(rows)
            sym = all(rows[H - 1 - y][W - 1 - x] in {'1': '24', '2': '13', '3': '24', '4': '13'}.get(rows[y][x], rows[y][x]) for y in range(H) for x in range(W))
            out.write(struct.pack('<iiiiiii', gid, teams[red], teams[blue], W, H, len(acts), score))
            out.write(''.join(rows).encode()); out.write(bytes(i * 8 + a for i, a in acts))
            meta.append(dict(id=gid, red=red, blue=blue, ds=ds, sym=sym, n=len(acts), score=score))
    json.dump(dict(teams=teams, games=meta), open(os.path.join(S, 'games.json'), 'w'))
    print(len(meta), 'games', len(teams), 'teams')
