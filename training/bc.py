"""Behaviour clones of the real teams: base net on the top teams, then one fine-tuned net per (team, contest). Output clones/<ds>_<team>.npy (flat weights) + clones/report.json"""
import sys, json, struct, time, re, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pac, ctypes as C
S = pac.S; dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'); pac.load(); NG, NA, H1, H2 = pac.NG, pac.NA, pac.H1, pac.H2
d = open(S + 'games.bin', 'rb').read(); o = 0; acts = []; 
while o < len(d):
    gid, r, b, W, H, n, sc = struct.unpack_from('<iiiiiii', d, o); o += 28 + W * H; acts.append(np.frombuffer(d, 'u1', n, o)); o += n
G = json.load(open(S + 'games.json'))['games']; assert len(G) == len(acts) == pac.NMAPS
def extract(jobs, seed=0, threads=6):
    """jobs: [(game, side)] -> g, a, legal, act, game index per row"""
    n = len(jobs); mp = np.array([j[0] for j in jobs], 'i4'); side = np.array([j[1] for j in jobs], 'i4'); ln = np.array([len(acts[j[0]]) for j in jobs], 'i4'); off = np.concatenate([[0], np.cumsum(ln)[:-1]]).astype('i4')
    blob = np.concatenate([acts[j[0]] for j in jobs]); seeds = np.random.default_rng(seed).integers(1, 2**62, n, dtype='u8')
    buf = dict(g=np.zeros((n * 600, NG), 'f2'), a=np.zeros((n * 600, 5, NA), 'f2'), legal=np.zeros((n * 600, 5), 'u1'), act=np.zeros(n * 600, 'u1'), eng=np.zeros(n * 600, 'u1')); ol = np.zeros(2 * n, 'i4')
    pac.L.extract(n, *[pac.ptr(x) for x in (mp, side, off, ln, blob, seeds, buf['g'], buf['a'], buf['legal'], buf['act'], buf['eng'], ol)], threads)
    idx = (np.arange(2 * n)[:, None] * 300 + np.arange(300)[None]); sel = idx[np.arange(300)[None] < ol[:, None]]
    return {k: v[sel] for k, v in buf.items()}
class Pi(nn.Module):
    def __init__(s):
        super().__init__(); s.g = nn.Linear(NG, H1); s.a = nn.Linear(NA, H1, bias=False); s.l2 = nn.Linear(H1, H2); s.l3 = nn.Linear(H2, 1, bias=False); s.beta = nn.Parameter(torch.tensor(1.0))
    def forward(s, g, a, legal):
        h = F.relu(s.g(g).unsqueeze(1) + s.a(a)); h = F.relu(s.l2(h)); return (s.l3(h).squeeze(-1) + s.beta * a[..., 2]).masked_fill(~legal, -1e9)
    def flat(s):
        p = [s.g.weight.T, s.a.weight.T, s.g.bias, s.l2.weight.T, s.l2.bias, s.l3.weight.flatten(), s.beta.reshape(1)]; return np.concatenate([x.detach().cpu().numpy().ravel() for x in p]).astype('f4')
def tens(D): return torch.from_numpy(D['g']).to(dev), torch.from_numpy(D['a']).to(dev), torch.from_numpy(D['legal'].astype(bool)).to(dev), torch.from_numpy(D['act'].astype('i8')).to(dev), torch.from_numpy(D['eng'].astype('i8')).to(dev)
def acc(net, T):
    g, a, l, y, e = T
    with torch.no_grad(): lo = torch.cat([net(g[i:i + 32768].float(), a[i:i + 32768].float(), l[i:i + 32768]) for i in range(0, len(y), 32768)])
    return (lo.argmax(-1) == y).float().mean().item(), F.cross_entropy(lo, y).item(), (e == y).float().mean().item()
def fit(net, T, epochs, lr, mb=4096, V=None, wd=1e-5, patience=3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); g, a, l, y, e = T; best = (9, None); bad = 0
    for ep in range(epochs):
        pm = torch.randperm(len(y), device=dev)
        for b in pm.split(mb):
            loss = F.cross_entropy(net(g[b].float(), a[b].float(), l[b]), y[b]); opt.zero_grad(); loss.backward(); opt.step()
        if V is not None:
            r = acc(net, V)
            if r[1] < best[0]: best = (r[1], {k: v.clone() for k, v in net.state_dict().items()}); bad = 0
            else:
                bad += 1
                if bad >= patience: break
    if best[1] is not None: net.load_state_dict(best[1])
TOP = {'old': ['2Pac', 'PacityPacPac', 'DIVAS', 'Yamo', 'Caballeros Slowalemans', 'Veni Vidi Edi', 'PACster', 'Pac it up', 'SoloSquad', 'Patillas', 'Banda El Recodo', 'M&M17', 'GhostBusters', 'Catarraso Team', 'MoNiCa'],
       'new': ['Veni Vidi Edi', 'Caballeros Slowalemans', 'SoloSquad', 'AlexIsaac', 'PACster', 'GhostBusters', 'Patillas', 'THE WINNERS', 'M&M17', 'Fiesta Hector', 'GhostClaniol', 'HomeAlone', 'PacmanRT', 'pacman girls']}
sides = {}
for k, g in enumerate(G):
    for s, t in ((0, g['red']), (1, g['blue'])):
        if len(acts[k]) > 200: sides.setdefault((g['ds'], t), []).append((k, s))
rng = np.random.default_rng(1)
t0 = time.time(); jobs = []
for ds in TOP:
    for t in TOP[ds]: v = sides[ds, t]; jobs += [v[i] for i in rng.permutation(len(v))[:24]]
D = extract(jobs); print('base data', len(D['act']), 'decisions', round(time.time() - t0), 's', flush=True)
T = tens(D); base = Pi().to(dev); base.beta.data.fill_(1.0); fit(base, T, 6, 1e-3, 8192); print('base train acc', acc(base, T), round(time.time() - t0), 's', flush=True); torch.save(base.state_dict(), 'clones/base.pt')
rep = {}; del T, D
for ds in TOP:
    for t in TOP[ds]:
        v = sides[ds, t]; p = rng.permutation(len(v)); te = [v[i] for i in p[:len(v) // 8]]; tr = [v[i] for i in p[len(v) // 8:]]
        Dt, Dv = extract(tr, 2), extract(te, 3); Tt, Tv = tens(Dt), tens(Dv); net = Pi().to(dev); net.load_state_dict(base.state_dict()); b0 = acc(net, Tv); fit(net, Tt, 14, 5e-4, 4096, Tv); r = acc(net, Tv)
        nm = ds + '_' + re.sub(r'\W+', '_', t); np.save(f'clones/{nm}.npy', net.flat()); rep[nm] = dict(acc=r[0], ce=r[1], engine=r[2], base=b0[0], games=len(v)); print('%-28s held-out acc %.3f ce %.3f (base %.3f, engine %.3f) games %d' % (nm, r[0], r[1], b0[0], r[2], len(v)), flush=True)
json.dump(rep, open('clones/report.json', 'w'), indent=1); print('done', round(time.time() - t0))
