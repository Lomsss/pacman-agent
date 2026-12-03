# Training the learned policy

`my_team.py` is the hand-written engine (`engine_base.py` here) plus a small
network that picks every step. The engine's own move is one of the network's
inputs, so it starts out playing the engine and learns where to deviate. This
folder rebuilds that network: a C++ copy of the contest rules and of our
engine plays millions of games, and PPO trains the network on them.
`docs/AGENT.md` section 2.9 describes the policy and its results.

| File | What it is |
|---|---|
| `src/sim.h` | The contest rules. `src/replay_check games.bin` replays all 3,611 recorded contest games and must report `bad 0`. |
| `src/tracker.h`, `src/engine.h` | Port of `engine_base.py` (tracker, raid, trips, defend). `src/engine_check` replays a recording from `rec.py` and must match the Python agent's moves (99.97% when built; the rest are ties). |
| `src/feat.h`, `src/net.h` | The policy's inputs and network. `src/net_check rec.bin weights.f32 colour` checks the Python agent built by `mkagent.py` against them (99.9% when built; `python -c "import evv; evv.flat('ck/x.pt').tofile('x.f32')"` writes the weights). |
| `src/lib.cpp` | C API used by `pac.py`: load maps, set networks (64 slots), play batches of games on threads, extract features from recorded games. |
| `games.bin`, `games.json` | Maps, moves and scores of every recorded contest game, from `export.py`. Not in git: rebuild from the replays. |
| `export.py` | Rebuilds both from `../replays` (ds `old`) and `../replays_new` (ds `new`). Replays are loaded with a restricted unpickler. |
| `bc.py` | Behaviour clones of the real teams from those games, into `clones/` (`report.json` holds their held-out move accuracy). Not in git: they imitate other teams. |
| `styles/veni.npy`, `styles/2pac.npy` (not in git) | Clones of Veni Vidi Edi and 2Pac trained further until they beat our engine 64% and 71% of the time, while still playing the clone's move 97% and 96% of the time: `python train.py s_veni style=clones/new_Veni_Vidi_Edi.npy ref=policy.pt pself=0 psnap=.3 pclone=0 kl=0.3 target=0.6 ent=0 games=256 lr=3e-4` (PPO with a KL penalty to the clone; writes `ck/s_veni.npy`). |
| `train.py` | PPO. Opponents per game: the learner itself, past snapshots, clones and style nets, and random settings of our engine. |
| `ev.py`, `evv.py` | Greedy policy vs 19 engine styles; vs other networks (clones, style nets, checkpoints). All on the 600 held-out maps. |
| `mkagent.py` | `engine_base.py` + checkpoint -> one-file agent (`policy_part.py` and `method_part.py` are pasted in; `EMA=1` uses the averaged weights). |
| `policy.pt` | The weights in `my_team.py` (the weight average of the last run), with its value network, optimizer state and settings (`kv`). `python mkagent.py engine_base.py policy.pt x.py` rebuilds `my_team.py` byte for byte. |
| `rec.py`, `timing.py` | Real-engine games: recordings for the checks above; time per move. |

Held-out maps: `np.random.default_rng(12345).permutation(3611)[:600]` (index
order of `games.json`). Training never plays them.

## Use

Needs Python 3 with `numpy`, `torch` and `frozendict`, and a C++17 compiler.
On Linux build `libpac.so` and set `PACLIB` to it.

```bash
cd training
clang++ -O3 -march=native -std=c++17 -shared -fPIC src/lib.cpp -o libpac.dylib
for c in replay_check engine_check net_check; do clang++ -O3 -march=native -std=c++17 src/$c.cpp -o src/$c; done
./src/replay_check games.bin                      # ok 3611 bad 0

python export.py                                  # replays/ and replays_new/ from the contest site -> games.bin
python bc.py                                      # clones/ (about 15 minutes)
python train.py c1 init=policy.pt keepopt=1 ref=policy.pt styles=styles/veni.npy,styles/2pac.npy \
    anneal=1 hours=.75 pself=.25 psnap=.2 pclone=.3 games=512 mb=8192 lr=1.8e-4 ent=.002
python ev.py ck/c1.pt                             # vs engine styles
python evv.py ck/c1.pt 1200 clones/*.npy styles/*.npy   # vs clones and style nets
python mkagent.py engine_base.py ck/c1.pt ../my_team.py
python ../testing/check_policy.py
```

`train.py` prints, every `eval` iterations, the win rate against our engine
(1,200 games on held-out maps), against `ref` and for the weight average
(EMA). It keeps `ck/<name>.pt` (latest) and `ck/<name>_best.pt` (best against
the engine). `init` may be a smaller network: new inputs and units start at
zero, so training resumes from the same play.

How `policy.pt` was made (about 3.4 hours on an M1 Pro, 300 to 450 games a
second): 12 minutes from scratch, then 1 hour of self-play (both with an
earlier, narrower version of the inputs), then the wider network for 1 hour
against everything above, then 25 minutes with the two style nets and a
decaying learning rate, and a last 45 minutes the same way after the
simulator fix below.

**Settings cross the C boundary as float32.** `lib.cpp` rounds them back to
4 decimals (`dec`); without that, 0.36 became 0.36000001 and changed the
engine's tie-breaks on some maps, so the simulator and the real game
disagreed there. After touching `lib.cpp` or `pac.py`, replay a real-engine
game with `rec.py` and check `src/engine_check` and `src/net_check`.

**Keep the port in step.** The network is trained against `src/engine.h`
and plays on top of `engine_base.py`. After changing the engine in
`my_team.py`, copy it to `engine_base.py` (without the policy), make the same
change in `src/engine.h`, check with `rec.py` + `src/engine_check`, and
retrain before shipping. Otherwise the network learns on a different engine
from the one it runs with.
