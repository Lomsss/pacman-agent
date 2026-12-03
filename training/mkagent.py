"""mkagent.py engine.py ck.pt out.py : engine + learned policy in one file."""
import os, sys, struct, zlib, base64, numpy as np, torch
S = os.path.dirname(os.path.abspath(__file__))
src = open(sys.argv[1]).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (src.count(old), old); src = src.replace(old, new)
ck = torch.load(sys.argv[2], map_location='cpu'); s = ck['ema'] if 'ema' in ck and os.environ.get('EMA') else ck['pi']
W = [s['g.weight'].numpy(), s['a.weight'].numpy(), s['g.bias'].numpy()[None], s['l2.weight'].numpy(), s['l2.bias'].numpy()[None], s['l3.weight'].numpy()]
sc = [float(np.abs(w).max()) / 32767 for w in W]
raw = struct.pack('<4H', W[0].shape[1], W[1].shape[1], W[0].shape[0], W[3].shape[0]) + struct.pack('<7f', *sc, float(s['beta'])) + b''.join(np.round(w / k).astype('<i2').tobytes() for w, k in zip(W, sc))
text = base64.b85encode(zlib.compress(raw, 9)).decode()
sub('import time\nfrom collections', 'import base64\nimport math\nimport struct\nimport time\nimport zlib\nfrom array import array\nfrom collections')
sub('from heapq import heappop, heappush\n', 'from heapq import heappop, heappush\nfrom operator import mul\n')
sub('HUNT = 2\n', '''HUNT = 2
# Distance fades the policy's inputs use, by walking distance.
FADE3, FADE7, FADE4, FADE10 = ([math.exp(-d / s) for d in range(1000)] for s in (2.5, 7, 4, 10))
REVERSE = {Directions.NORTH: Directions.SOUTH, Directions.SOUTH: Directions.NORTH,
           Directions.EAST: Directions.WEST, Directions.WEST: Directions.EAST}
''')
sub('class OpponentModel:', open(os.path.join(S, 'policy_part.py')).read() + 'class OpponentModel:')
sub('    def choose_action(self, state):\n        self.started', open(os.path.join(S, 'method_part.py')).read() + '    def engine_action(self, state):\n        self.started')
sub('        self.forecast = {}\n\n', """        self.forecast = {}
        self.last, self.mode, self.estimates = Directions.STOP, 0, {}
        self.door_set = set(self.maze.doors)
        # The policy only saw the contest's random 34 x 18 boards, with walking distances between all squares.
        # Every other board (the fixed layouts) plays the engine's move.
        walls, rows = state.get_walls(), self.maze.rows
        self.trained = bool(self.prediction and (walls.width, walls.height) == (34, 18) and len(rows) == len(
            self.maze.edges) and all(len(row) == len(rows) for row in rows.values()))
        self.past, self.idle, self.idle_foe = None, 0, 0
        self.away = [c for c in self.maze.edges if c not in self.maze.home]

""")
sub('        estimates = self.observe(state, p, mate, missing)\n', '        estimates = self.estimates = self.observe(state, p, mate, missing)\n')
sub('            defend = emergency and not me.is_pacman\n        if defend:', '            defend = emergency and not me.is_pacman\n        self.mode = int(defend)\n        if defend:')
src += '\n\nPOLICY = Policy(\n' + '\n'.join('    "%s"' % text[i:i + 110] for i in range(0, len(text), 110)) + ')\n'
open(sys.argv[3], 'w').write(src); print(len(text), 'chars of weights,', len(src), 'total')
