# CyberPakmen

CyberPakmen is a two-agent Python team for the inter-university Pacman Capture-the-Flag competition. One agent starts as a Raider and the other as a Sentinel. Both can switch between collecting food, bringing it home and defending against an invader as the game changes.

**Tournament champions, 4 December 2026.** CyberPakmen won the UPF–University of Ljubljana Pacman Capture-the-Flag tournament. The competition involved 49 teams overall, with 33 teams participating in the final run. The field included bachelor’s and master’s students from both universities. [Competition announcement](https://beta1920.fri.uni-lj.si/sl/novice/novica/pacman-capture-flag-202627)

## Decisions on the board

- **Raiding.** The agent prices routes using travel distance and estimated danger. It weighs opportunities to collect food against escape routes, capsules and the need to return with what it carries.
- **Interception.** The defender uses observations and tracked opponent positions to cover exits and intercept intruders. A teammate can change roles when the position calls for it.
- **Shared opponent tracking.** Both agents update a common estimate of each hidden opponent’s location using sightings, noisy distances and changes in defended food. A paired experiment supported tracking by default and keeping the separate one-turn forecast optional (`lookahead=1`). [Forecasting decision](https://github.com/Lomsss/pacman-agent/commit/db2c5fdd39e823346bcfb4ea8f9df0ab177cb1ff)
- **Roaming.** When a guard holds the raider at one crossing, the raider can break the stand-off by moving along its own side toward another entrance.
- **Learned step choice.** The heuristic planner proposes a move. On eligible 34 × 18 boards, a feed-forward neural network scores the legal steps using the planner’s choice, the shared opponent estimates and features of each step. It plays the highest-scoring step. The policy was trained offline with Proximal Policy Optimization (PPO) in a C++ simulator. The agent uses fixed weights during play and takes the planner’s move on unsupported boards, when only one step is legal or if policy evaluation fails. [Agent guide, section 2.9](docs/AGENT.md#29-policy-the-trained-step-choice) · [Training](training/README.md)

In a separate 320-game benchmark against 16 stand-in opponents, the policy PR reported 69.4% wins for the planner alone and 98.1% with the learned policy. These games were played in the contest engine for evaluation. [Benchmark and opponent sets](https://github.com/Lomsss/pacman-agent/pull/19)

The contest entry lives in [my_team.py](my_team.py). The [agent guide](docs/AGENT.md) explains the search costs, partial observations, role assignment and later refinements. Earlier agents, sparring opponents and contest-team proxies live on separate branches.

## Reproduce the environment

Use Python 3.8 and Git. These commands check out the engine revision recorded by the selected team commit. For this version the expected engine SHA is `54cd83cb1f1119630bb675d4b5008b3ce6405951`. To reproduce an older entry, select its team commit before initializing the submodule.

```bash
git clone https://github.com/Lomsss/pacman-agent.git
cd pacman-agent
git submodule update --init --recursive
git submodule status pacman-contest
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r pacman-contest/requirements.txt
python -m pip install -e ./pacman-contest
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. From the repository root, play a game against the staff baseline:

```bash
cd pacman-contest/src/contest
python capture.py -r ../../../my_team.py -b baseline_team
```

## Evaluate a change

From the repository root, this smoke check plays both colours on one fixed map and records the games:

```bash
python testing/bench.py -a my_team.py -o baseline -f defaultCapture -r 0 -j 1 --game-seed readme --json reference.json
```

For a paired comparison, supply a candidate agent file and repeat the same conditions:

```bash
python testing/bench.py -a candidate.py -o baseline -f defaultCapture -r 0 -j 1 --game-seed readme --json candidate.json
python testing/paired.py reference.json candidate.json
```

The one-map check verifies wiring. For a strategy decision, compare against several opponent styles, swap colours, hold map and game seeds constant across variants, and reserve layouts for confirmation. The paired report joins games by seed and weights layouts equally. Run `git fetch origin` before testing against an opponent from an `agent/<name>` branch. The [benchmark guide](testing/README.md) covers additional maps, opponent branches, replay diagnostics and scoring.

## Team and course credits

Mauro Bruera Méndez directed Codex-assisted routing and defensive interception improvements and used paired, seeded, colour-swapped experiments to evaluate opponent forecasting. Danylo Kalinskyi (Lomsss) led the neural policy and offline PPO training work, including the C++ simulator, and contributed the shared tracker and roaming behaviour. The team developed these components before the final on 4 December. The implementation commit credits Claude as a co-author. [Forecasting decision](https://github.com/Lomsss/pacman-agent/commit/db2c5fd) · [Policy implementation and credits](https://github.com/Lomsss/pacman-agent/commit/935cb99) · [Agent history](https://github.com/Lomsss/pacman-agent/commits/main/my_team.py)

The team runs on the [UPF contest engine](https://github.com/aig-upf/pacman-contest), derived from the [UC Berkeley Pacman AI projects](https://ai.berkeley.edu/) developed primarily by John DeNero and Dan Klein. Retain the upstream attribution and educational-use notices when working with the course materials.
