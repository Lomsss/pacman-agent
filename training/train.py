"""PPO on the native simulator: python train.py name [k=v ...]; writes ck/<name>.pt, ck/<name>_best.pt, ck/<name>.log."""
import sys, os, time, json, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pac
name = sys.argv[1]; kv = dict(a.split('=', 1) for a in sys.argv[2:])
A = lambda k, d: type(d)(kv.get(k, d))
games, iters, lr, ent, gamma, lam, epochs, mb = A('games', 384), A('iters', 100000), A('lr', 5e-4), A('ent', 0.003), A('gamma', 0.998), A('lam', 0.95), A('epochs', 3), A('mb', 16384)
beta0, init, hours, pself, psnap, evalEvery, clip, seed = A('beta', 3.5), kv.get('init', ''), A('hours', 1.0), A('pself', 0.3), A('psnap', 0.2), A('eval', 10), A('clip', 0.2), A('seed', 0)
targetKL = A('tkl', 0.02)
style, klw, target = kv.get('style', ''), A('kl', 0.5), A('target', 0.6)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(seed); rng = np.random.default_rng(seed + 100)
pac.load(); NM = pac.NMAPS
perm = np.random.default_rng(12345).permutation(NM); VAL, TRAIN = perm[:600], perm[600:]
NG, NA, NC, H1, H2 = pac.NG, pac.NA, pac.NC, pac.H1, pac.H2
class Pi(nn.Module):
    def __init__(s):
        super().__init__(); s.g = nn.Linear(NG, H1); s.a = nn.Linear(NA, H1, bias=False); s.l2 = nn.Linear(H1, H2); s.l3 = nn.Linear(H2, 1, bias=False); s.beta = nn.Parameter(torch.tensor(float(beta0)))
        nn.init.orthogonal_(s.g.weight, 1.0); nn.init.orthogonal_(s.a.weight, 1.0); nn.init.orthogonal_(s.l2.weight, 1.4); nn.init.zeros_(s.l3.weight); nn.init.normal_(s.l3.weight, std=0.01)
        for l in (s.g, s.l2): nn.init.zeros_(l.bias)
    def forward(s, g, a, legal):
        h = F.relu(s.g(g).unsqueeze(1) + s.a(a)); h = F.relu(s.l2(h)); lo = s.l3(h).squeeze(-1) + s.beta * a[..., 2]
        return lo.masked_fill(~legal, -1e9)
    def flat(s):
        p = [s.g.weight.T, s.a.weight.T, s.g.bias, s.l2.weight.T, s.l2.bias, s.l3.weight.flatten(), s.beta.reshape(1)]
        return np.concatenate([x.detach().cpu().numpy().ravel() for x in p]).astype('f4')
class Vf(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(NC, 192), nn.ReLU(), nn.Linear(192, 96), nn.ReLU(), nn.Linear(96, 1))
    def forward(s, c): return s.n(c).squeeze(-1)
pi, vf = Pi().to(dev), Vf().to(dev)
def widen(dst, src):
    with torch.no_grad():
        for k, v in src.items():
            t = dst[k]
            if t.shape == v.shape: t.copy_(v); continue
            # new inputs: zero weights for old units; new units: keep random input weights, zero output weights
            if k in ('g.weight', 'a.weight'): t[:v.shape[0], :] = 0; t[:v.shape[0], :v.shape[1]] = v
            elif k == 'l2.weight': t[:v.shape[0], :] = 0; t[:v.shape[0], :v.shape[1]] = v
            elif k == 'l3.weight': t[:] = 0; t[:, :v.shape[1]] = v
            elif k in ('g.bias', 'l2.bias'): t[:v.shape[0]] = v
            else: raise Exception(k)
if init: ck = torch.load(init, map_location=dev); widen(pi.state_dict(), ck['pi']); widen(vf.state_dict(), ck['vf'])
def unflat(net, v):
    at = 0
    with torch.no_grad():
        for p_, tr in ((net.g.weight, 1), (net.a.weight, 1), (net.g.bias, 0), (net.l2.weight, 1), (net.l2.bias, 0), (net.l3.weight, 0), (net.beta, 0)):
            x = torch.from_numpy(v[at:at + p_.numel()].copy()); at += p_.numel(); p_.copy_((x.reshape(p_.shape[1], p_.shape[0]).T if tr else x.reshape(p_.shape)).to(dev))
opt = torch.optim.Adam([{'params': pi.parameters(), 'lr': lr}, {'params': vf.parameters(), 'lr': 1e-3}], eps=1e-5)
if init and 'opt' in ck and A('keepopt', 0): opt.load_state_dict(ck['opt'])
P = pac.par
def rand_engine():
    if style: return P() if rng.random() < .8 else P(L=int(rng.choice([5, 9, 12])), A=int(rng.choice([-1, 0, 1])))
    """A random style of our engine: mostly strong, some odd."""
    u = rng.random()
    if u < 0.35: return P()
    kw = dict(L=int(rng.choice([4, 5, 6, 7, 8, 9, 10, 12, 16])), K=float(rng.choice([.5, .7, 1, 1, 1, 1.3, 1.6])), H=int(rng.choice([0, 1, 2, 2, 3, 5])), A=int(rng.choice([-1, 0, 0, 0, 1, 2])))
    if rng.random() < .3: kw.update(R=1, F=int(rng.choice([10, 16, 24])), F2=int(rng.random() < .5))
    if rng.random() < .15: kw.update(T=1, G=int(rng.choice([1, 3, 5, 8])))
    if rng.random() < .1: kw.update(X=1)
    if rng.random() < .1: kw.update(P=int(rng.choice([1, 2])), Q=int(rng.choice([0, 1, 3])))
    if rng.random() < .25: kw.update(E=float(rng.choice([.01, .03, .06, .12])))
    if rng.random() < .15: kw.update(V=1)
    if rng.random() < .2: kw.update(trips=0)
    if rng.random() < .2: kw.update(roam=0)
    return P(**kw)
snaps = []  # net slots 1..24
CL = sorted(glob.glob('clones/*.npy')) + [f for f in kv.get('styles', '').split(',') if f]; pclone = A('pclone', 0.2)
def up(v):  # a v1 flat net (62/105 inputs, 192/96 units) in the new shape
    G0, A0, U1, U2 = 62, 105, 192, 96; at = 0; out = []
    def take(r, c):
        nonlocal at; x = v[at:at + r * c].reshape(r, c); at += r * c; return x
    Wg, Wa, b1, W2, b2, w3 = take(G0, U1), take(A0, U1), take(1, U1), take(U1, U2), take(1, U2), take(1, U2)
    def pad(x, r, c): y = np.zeros((r, c), 'f4'); y[:x.shape[0], :x.shape[1]] = x; return y.ravel()
    return np.concatenate([pad(Wg, NG, H1), pad(Wa, NA, H1), pad(b1, 1, H1), pad(W2, H1, H2), pad(b2, 1, H2), pad(w3, 1, H2), v[-1:]]).astype('f4')
for k, f in enumerate(CL): v_ = np.load(f); pac.set_net(25 + k, v_ if v_.size == pac.NPARAM else up(v_))
assert 25 + len(CL) < 60
clw = np.array([8.0 if f in kv.get('styles', '').split(',') else 3.0 if any(t in f for t in ('Veni', '2Pac', 'PacityPacPac', 'Caballeros', 'AlexIsaac', 'SoloSquad')) else 1.0 for f in CL]); clw /= clw.sum()
def make_spec(n):
    sp = np.zeros(n, pac.spec); sp['map'] = rng.choice(TRAIN, n); sp['starter'] = -1; sp['seed'] = rng.integers(1, 2**62, n, dtype='u8'); sp['c']['temp'] = 1; t = 0
    d = P(); sp['c']['par'] = d; kind = np.zeros(n, int); side = rng.integers(0, 2, n)
    for k in range(n):
        sp['traj'][k] = t; u = rng.random(); s = side[k]
        sp['c'][k, s]['type'] = 1; sp['c'][k, s]['net'] = 0; sp['c'][k, s]['record'] = 1; t += 2; o = sp['c'][k]
        if u < pself: o[1 - s]['type'] = 1; o[1 - s]['net'] = 0; o[1 - s]['record'] = 1; t += 2; kind[k] = 1
        elif u < pself + psnap and (snaps or style):
            o[1 - s]['type'] = 1; o[1 - s]['net'] = 60 if style else 1 + int(rng.integers(len(snaps))); kind[k] = 2
            if style: o[1 - s]['greedy'] = 1
        elif u < pself + psnap + pclone:
            q = o[1 - s]; q['type'] = 1; q['net'] = 25 + int(rng.choice(len(CL), p=clw)); kind[k] = 3
            if rng.random() < .5: q['greedy'] = 1
            else: q['temp'] = float(rng.choice([.3, .5, .8]))
        else: o[1 - s]['par'] = rand_engine()
    return sp, t, kind, side
def evaluate(n=1200, opp=None, seed=77, maps=VAL, netk=0):
    sp, side = pac.engine_spec(n, P(), P() if opp is None else opp, maps, seed)
    for k in range(n): sp['c'][k, side[k]]['type'] = 1; sp['c'][k, side[k]]['net'] = netk; sp['c'][k, side[k]]['greedy'] = 1
    sc, st = pac.play(sp); return pac.wld(sc, side), st
ref = kv.get('ref', '')
if ref:
    q = torch.load(ref, map_location='cpu')['pi']; v1 = np.concatenate([x.numpy().ravel() for x in (q['g.weight'].T, q['a.weight'].T, q['g.bias'], q['l2.weight'].T, q['l2.bias'], q['l3.weight'].flatten(), q['beta'].reshape(1))]).astype('f4'); pac.set_net(60, up(v1) if v1.size != pac.NPARAM else v1)
def eval_ref(n=1200, seed=78):
    sp, side = pac.engine_spec(n, P(), P(), VAL, seed)
    for k in range(n):
        c = sp['c'][k, side[k]]; c['type'] = 1; c['net'] = 0; c['greedy'] = 1; c = sp['c'][k, 1 - side[k]]; c['type'] = 1; c['net'] = 60; c['greedy'] = 1
    sc, st = pac.play(sp); return pac.wld(sc, side)
def save(path): torch.save(dict(pi=pi.state_dict(), vf=vf.state_dict(), opt=opt.state_dict(), kv=kv, ema=ema), path)
def flat_sd(q): return np.concatenate([x.detach().cpu().numpy().ravel() for x in (q['g.weight'].T, q['a.weight'].T, q['g.bias'], q['l2.weight'].T, q['l2.bias'], q['l3.weight'].flatten(), q['beta'].reshape(1))]).astype('f4')
maxT = games * 4
buf = dict(g=np.zeros((maxT * 300, NG), 'f2'), a=np.zeros((maxT * 300, 5, NA), 'f2'), c=np.zeros((maxT * 300, NC), 'f2'), legal=np.zeros((maxT * 300, 5), 'u1'), act=np.zeros(maxT * 300, 'u1'), eng=np.zeros(maxT * 300, 'u1'), logp=np.zeros(maxT * 300, 'f4'), rew=np.zeros(maxT * 300, 'f4'), len=np.zeros(maxT, 'i4'))
log = open(f'ck/{name}.log', 'a'); t00 = time.time(); tot = 0; best = -1
def say(*x):
    s = ' '.join(str(y) for y in x); print(s, flush=True); log.write(s + '\n'); log.flush()
it = 0; nsnap = 0
ema = {k: v.detach().clone() for k, v in pi.state_dict().items()}; emad = A('ema', 0.98)
if style:
    v0 = up(np.load(style)); unflat(pi, v0); refpi = Pi().to(dev); unflat(refpi, v0); assert np.allclose(pi.flat(), v0, atol=1e-6)
if init: nsnap = 1; pac.set_net(1, pi.flat()); snaps = [1]
while it < iters and time.time() - t00 < hours * 3600:
    it += 1; pac.set_net(0, pi.flat()); t0 = time.time()
    if A('anneal', 0):
        fr = max(0.1, 1 - (t0 - t00) / (hours * 3600))
        opt.param_groups[0]['lr'] = lr * fr; opt.param_groups[1]['lr'] = 1e-3 * fr
    sp, nt, kind, side = make_spec(games); sc, st = pac.play(sp, buf); t1 = time.time()
    lens = buf['len'][:nt]; N = int(lens.sum()); tot += N
    idx = (np.arange(nt)[:, None] * 300 + np.arange(300)[None]); mask = np.arange(300)[None] < lens[:, None]; sel = idx[mask]
    c = torch.from_numpy(buf['c'][sel]).to(dev).float()
    with torch.no_grad(): v = torch.cat([vf(x) for x in c.split(65536)]).cpu().numpy()
    Vv = np.zeros((nt, 301), 'f4'); Vv[:, :300][mask] = v; R = np.where(mask, buf['rew'][:nt * 300].reshape(nt, 300), 0)
    adv = np.zeros((nt, 300), 'f4'); last = np.zeros(nt, 'f4')
    for t in range(299, -1, -1):
        delta = R[:, t] + gamma * Vv[:, t + 1] - Vv[:, t]; last = np.where(mask[:, t], delta + gamma * lam * last, 0); adv[:, t] = last
    ret = (adv + Vv[:, :300])[mask]; ad = adv[mask]; ev = 1 - np.var(ret - v) / np.var(ret)
    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
    g, a = torch.from_numpy(buf['g'][sel]).to(dev), torch.from_numpy(buf['a'][sel]).to(dev)
    legal, act = torch.from_numpy(buf['legal'][sel].astype(bool)).to(dev), torch.from_numpy(buf['act'][sel].astype('i8')).to(dev)
    lp0, ad, ret = torch.from_numpy(buf['logp'][sel]).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(ret).to(dev)
    eng = torch.from_numpy(buf['eng'][sel].astype('i8')).to(dev)
    stats = []; stop = False; ep = 0
    while ep < epochs and not stop:
        ep += 1; pm = torch.randperm(N, device=dev); kls = []
        for b in pm.split(mb):
            if len(b) < mb // 2: continue
            lo = pi(g[b].float(), a[b].float(), legal[b]); lp = F.log_softmax(lo, -1); l = lp.gather(1, act[b, None]).squeeze(1); ratio = (l - lp0[b]).exp(); ab = ad[b]
            pl = -torch.min(ratio * ab, ratio.clamp(1 - clip, 1 + clip) * ab).mean(); p_ = lp.exp(); H = -(p_ * lp.clamp(min=-20)).sum(-1).mean()
            vl = F.mse_loss(vf(c[b]), ret[b]); loss = pl - ent * H + 0.5 * vl
            if style:
                with torch.no_grad(): lq = F.log_softmax(refpi(g[b].float(), a[b].float(), legal[b]), -1).clamp(min=-12)
                loss = loss + klw * (p_ * (lp.clamp(min=-20) - lq)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pi.parameters(), 0.5); nn.utils.clip_grad_norm_(vf.parameters(), 1.0); opt.step()
            stats.append(torch.stack([pl.detach(), H.detach(), vl.detach(), (lp0[b] - l).mean().detach(), p_.gather(1, eng[b, None]).mean().detach()])); kls.append(stats[-1][3])
        if torch.stack(kls).mean().item() > targetKL: stop = True
    s = torch.stack(stats).mean(0).cpu().numpy(); t2 = time.time()
    with torch.no_grad():
        for k, v in pi.state_dict().items(): ema[k].lerp_(v, 1 - emad)
    m = np.where(side == 0, sc, -sc); r_ = lambda k: f'{(m[kind == k] > 0).mean():.2f}' if (kind == k).any() else '-'; msg = f'it {it} n {tot/1e6:.1f}M eng {r_(0)} snap {r_(2)} clone {r_(3)} H {s[1]:.3f} kl {s[3]:.4f} eng {s[4]:.3f} ev {ev:.3f} ep {ep} sim {t1-t0:.1f}s opt {t2-t1:.1f}s beta {pi.beta.item():.2f}'
    if it % evalEvery == 0 or it == 1:
        pac.set_net(0, pi.flat()); (w, t_, l, mg), es = evaluate(); pts = 3 * w + t_
        msg += f' | EVAL vs engine win {100*w:.1f} tie {100*t_:.1f} loss {100*l:.1f} margin {mg:+.2f} pts {pts:.3f} dev {(es[:,5]+es[:,7]).sum()/(es[:,6]+es[:,8]).sum():.3f}'
        if ref: wr, tr, lr_, mr = eval_ref(); msg += f' | REF win {100*wr:.1f} tie {100*tr:.1f} loss {100*lr_:.1f} ({mr:+.2f})'
        pac.set_net(61, flat_sd(ema)); (we, te, le, me_), _ = evaluate(netk=61); msg += f' | EMA eng {100*we:.1f}-{100*te:.1f}-{100*le:.1f}'
        if ref: pac.set_net(0, flat_sd(ema)); wr, tr, lr_, mr = eval_ref(); msg += f' ref {100*wr:.1f}-{100*tr:.1f}-{100*lr_:.1f}'; pac.set_net(0, pi.flat())
        save(f'ck/{name}.pt')
        if pts > best: best = pts; save(f'ck/{name}_best.pt')
        if style:
            with torch.no_grad(): lq = refpi(g[:20000].float(), a[:20000].float(), legal[:20000]); agree = (lq.argmax(-1) == pi(g[:20000].float(), a[:20000].float(), legal[:20000]).argmax(-1)).float().mean().item()
            msg += f' | same move as clone {agree:.3f}'; np.save(f'ck/{name}.npy', pi.flat())
            if w >= target: say(msg); break
    if it % 30 == 0: nsnap += 1; pac.set_net(1 + (nsnap - 1) % 24, pi.flat()); snaps = [1] * min(24, nsnap)
    if it % evalEvery == 0 or it <= 5: say(msg)
save(f'ck/{name}.pt')
