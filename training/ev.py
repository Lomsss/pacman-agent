"""ev.py ck.pt [n]: greedy net vs engine styles on the 600 held-out maps."""
import sys, numpy as np, pac, torch
pac.load(); perm = np.random.default_rng(12345).permutation(pac.NMAPS); VAL = perm[:600]
def flat(ck):
    s = torch.load(ck, map_location='cpu')['pi']; p = [s['g.weight'].T, s['a.weight'].T, s['g.bias'], s['l2.weight'].T, s['l2.bias'], s['l3.weight'].flatten(), s['beta'].reshape(1)]
    return np.concatenate([x.numpy().ravel() for x in p]).astype('f4')
STY = dict(engine={}, L5=dict(L=5), L12=dict(L=12), K15=dict(K=1.5), K6=dict(K=.6), veni_a=dict(A=-1, L=9), A1=dict(A=1), A2=dict(A=2), twopac=dict(R=1, A=1), R_T3=dict(R=1, T=1, G=3), T1=dict(T=1), X=dict(X=1), P2=dict(R=1, A=1, P=2, X=1, F2=1), vision=dict(V=1), visR=dict(V=1, R=1), E05=dict(E=.05), E2=dict(E=.2), greedy=dict(K=0, L=99, trips=0, escape=0), noesc=dict(escape=0, trips=0, roam=0))
if __name__ == '__main__':
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
    pac.set_net(0, flat(sys.argv[1]))
    for name, kw in STY.items():
        sp, side = pac.engine_spec(n, pac.par(), pac.par(**kw), VAL, 4242)
        for k in range(n): sp['c'][k, side[k]]['type'] = 1; sp['c'][k, side[k]]['greedy'] = 1
        sc, st = pac.play(sp); w, t, l, m = pac.wld(sc, side)
        sp2, side2 = pac.engine_spec(n, pac.par(), pac.par(**kw), VAL, 4242); sc2, _ = pac.play(sp2); w2, t2, l2, m2 = pac.wld(sc2, side2)
        print('%-8s net: win %.1f tie %.1f loss %.1f (%+.2f)   engine: win %.1f tie %.1f loss %.1f (%+.2f)' % (name, 100 * w, 100 * t, 100 * l, m, 100 * w2, 100 * t2, 100 * l2, m2), flush=True)
