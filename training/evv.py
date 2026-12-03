"""evv.py ck.pt n opp...: greedy net vs other nets (.npy clones/styles or .pt checkpoints) on the 600 held-out maps."""
import os, sys
import numpy as np, pac, torch
def flat(ck):
    s = torch.load(ck, map_location='cpu')['pi']; p = [s['g.weight'].T, s['a.weight'].T, s['g.bias'], s['l2.weight'].T, s['l2.bias'], s['l3.weight'].flatten(), s['beta'].reshape(1)]
    return np.concatenate([x.numpy().ravel() for x in p]).astype('f4')
def up(v):
    NG, NA, H1, H2 = pac.NG, pac.NA, pac.H1, pac.H2
    if v.size == pac.NPARAM: return v
    G0, A0, U1, U2 = 62, 105, 192, 96; at = 0
    def take(r, c):
        nonlocal at; x = v[at:at + r * c].reshape(r, c); at += r * c; return x
    Wg, Wa, b1, W2, b2, w3 = take(G0, U1), take(A0, U1), take(1, U1), take(U1, U2), take(1, U2), take(1, U2)
    def pad(x, r, c): y = np.zeros((r, c), 'f4'); y[:x.shape[0], :x.shape[1]] = x; return y.ravel()
    return np.concatenate([pad(Wg, NG, H1), pad(Wa, NA, H1), pad(b1, 1, H1), pad(W2, H1, H2), pad(b2, 1, H2), pad(w3, 1, H2), v[-1:]]).astype('f4')
def get(f): return up(flat(f) if f.endswith('.pt') else np.load(f))
if __name__ == '__main__':
    pac.load(); perm = np.random.default_rng(12345).permutation(pac.NMAPS); VAL = perm[:600]
    n = int(sys.argv[2]); pac.set_net(0, get(sys.argv[1]))
    for f in sys.argv[3:]:
        pac.set_net(60, get(f)); out = []
        for greedy, temp in ((1, 1), (0, .5)):
            sp, side = pac.engine_spec(n, pac.par(), pac.par(), VAL, 99)
            for k in range(n):
                c = sp['c'][k, side[k]]; c['type'] = 1; c['net'] = 0; c['greedy'] = 1; c = sp['c'][k, 1 - side[k]]; c['type'] = 1; c['net'] = 60; c['greedy'] = greedy; c['temp'] = temp
            sc, st = pac.play(sp, threads=6); w, t, l, m = pac.wld(sc, side); out.append('%.1f-%.1f-%.1f (%+.1f)' % (100 * w, 100 * t, 100 * l, m))
        print('%-34s greedy %s  temp.5 %s' % (f, *out), flush=True)
