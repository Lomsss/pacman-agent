# CyberPakmen

CyberPakmen is a two-agent Python team for the inter-university Pacman Capture-the-Flag competition. One agent starts as a Raider and the other as a Sentinel. Both can switch between collecting food, bringing it home and defending against an invader as the game changes.

**Third tournament run — 1st of 49 teams.** The field included bachelor’s and master’s students from Universitat Pompeu Fabra and the University of Ljubljana. This is the team’s third-run placement. The organizer scheduled the final for **4 December 2026**. [Competition announcement](https://beta1920.fri.uni-lj.si/sl/novice/novica/pacman-capture-flag-202627)

## Decisions on the board

- **Raiding.** The agent prices routes using travel distance and estimated danger. It weighs opportunities to collect food against escape routes, capsules and the need to return with what it carries.
- **Interception.** The defender uses observations and tracked opponent positions to cover exits and intercept intruders. A teammate can change roles when the position calls for it.
- **Opponent tracking.** A paired comparison led the team to keep position tracking enabled and make one-turn opponent forecasting optional. Set `lookahead=1` in the team options to evaluate that alternative. [Decision commit](https://github.com/Lomsss/pacman-agent/commit/db2c5fdd39e823346bcfb4ea8f9df0ab177cb1ff)
- **Learned step choice.** On the contest's random boards, a small network trained by self-play in a C++ copy of the game picks each step, with the engine's planned move as one of its inputs. In 320 real-engine games against stand-ins for the strongest contest teams it raised the win rate from 69% to 98%. [Agent guide, section 2.9](docs/AGENT.md) · [Training](training/README.md)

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

CyberPakmen is a team entry. Mauro Bruera Méndez contributed Codex-assisted raiding and interception alternatives and evaluated the forecasting choice. Danylo Kalinskyi (Lomsss) contributed agent revisions, evaluation and integration. The repository history also records AI-assisted contributions, including Claude co-authorship. [Contributors](https://github.com/Lomsss/pacman-agent/graphs/contributors) · [Agent history](https://github.com/Lomsss/pacman-agent/commits/main/my_team.py)

The team runs on the [UPF contest engine](https://github.com/aig-upf/pacman-contest), derived from the [UC Berkeley Pacman AI projects](https://ai.berkeley.edu/) developed primarily by John DeNero and Dan Klein. Retain the upstream attribution and educational-use notices when working with the course materials.
