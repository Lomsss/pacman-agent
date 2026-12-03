"""ctypes front end of libpac: engine / net matches and recorded rollouts."""
import ctypes as C, numpy as np, os
S = os.path.dirname(os.path.abspath(__file__)) + '/'
L = C.CDLL(os.environ.get('PACLIB', S + 'libpac.dylib'))
NG, NA, NC, H1, H2 = (L.dim(k) for k in range(5)); NPARAM = L.nparam(); L.set_kappa.argtypes = [C.c_float]
ctl = np.dtype([('type', 'i4'), ('net', 'i4'), ('greedy', 'i4'), ('record', 'i4'), ('temp', 'f4'), ('par', 'f4', 24)])
spec = np.dtype([('map', 'i4'), ('starter', 'i4'), ('seed', 'u8'), ('c', ctl, 2), ('traj', 'i4')])
assert spec.itemsize == L.spec_size(), (spec.itemsize, L.spec_size())
PKEYS = ['L0', 'L1', 'LB', 'K', 'TH', 'PH', 'H', 'A', 'R', 'F', 'F2', 'T', 'G', 'X', 'P', 'Q', 'PW', 'E', 'V', 'roam', 'escape', 'trips']
PDEF = dict(L0=7, L1=9, LB=16, K=1, TH=.36, PH=.36, H=2, A=0, R=0, F=16, F2=0, T=0, G=1, X=0, P=0, Q=0, PW=7, E=0, V=0, roam=1, escape=1, trips=1)
def par(**kw):
    if 'L' in kw: L_ = kw.pop('L'); kw['L0'] = L_; kw['L1'] = L_ + 2
    if kw.get('R') and 'H' not in kw: kw['H'] = 5
    assert all(k in PDEF for k in kw), kw
    d = dict(PDEF, **kw); return np.array([d[k] for k in PKEYS] + [0, 0], 'f4')
NMAPS = 0
def load(n=100000):
    global NMAPS
    NMAPS = L.load_maps((S + 'games.bin').encode(), n); return NMAPS
def ptr(a): return a.ctypes.data_as(C.c_void_p)
def set_net(k, v): v = np.ascontiguousarray(v, 'f4'); assert v.size == NPARAM; L.set_net(k, ptr(v))
def play(sp, buf=None, threads=8):
    n = len(sp); score = np.zeros(n, 'i4'); stat = np.zeros((n, 9), 'i4'); sp = np.ascontiguousarray(sp)
    if buf is None: L.play(n, ptr(sp), *[None] * 9, ptr(score), ptr(stat), threads)
    else: L.play(n, ptr(sp), *[ptr(buf[k]) for k in ('g', 'a', 'c', 'legal', 'act', 'eng', 'logp', 'rew', 'len')], ptr(score), ptr(stat), threads)
    return score, stat
def engine_spec(n, pa, pb, maps, seed, both=True):
    """n games of params pa vs pb; pa is red in even games, blue in odd ones (same map)."""
    sp = np.zeros(n, spec); rng = np.random.default_rng(seed)
    sp['map'] = np.repeat(rng.choice(maps, (n + 1) // 2), 2)[:n]; sp['starter'] = -1; sp['seed'] = rng.integers(1, 2**62, n, dtype='u8'); sp['c']['temp'] = 1
    side = np.arange(n) % 2
    for k in range(n): sp['c'][k, side[k]]['par'] = pa; sp['c'][k, 1 - side[k]]['par'] = pb
    return sp, side
def wld(score, side):
    s = np.where(side == 0, score, -score); w = (s > 0).mean(); t = (s == 0).mean(); return w, t, 1 - w - t, s.mean()
