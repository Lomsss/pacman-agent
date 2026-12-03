    def choose_action(self, state):
        """The trained policy's move; the engine's own move is one of its inputs."""
        planned = self.engine_action(state)
        legal = state.get_legal_actions(self.index)
        if not self.trained or len(legal) == 1:
            return planned
        try:
            scores = POLICY.scores(*self.features(state, planned, legal))
        except Exception:  # a crash here would forfeit the match
            return planned
        self.last = legal[scores.index(max(scores))]
        return self.last

    def features(self, state, planned, legal):
        """Inputs of the policy: one list shared by all steps and one list per legal step."""
        maze, rows = self.maze, self.maze.rows
        home, doors, bank = maze.home, maze.doors, maze.bank
        me, mt = state.get_agent_state(self.index), state.get_agent_state(self.mate)
        p, mate = nearest_point(me.get_position()), nearest_point(mt.get_position())
        here, there = rows[p], rows[mate]
        foes = [state.get_agent_state(i) for i in self.enemies]
        seen = [state.get_agent_position(i) is not None for i in self.enemies]
        spots = [self.estimates[i][0] if self.estimates[i] else (state.get_initial_agent_position(i), 0.0)
                 for i in self.enemies]
        at = [q for q, _ in spots]
        beliefs = [list(self.models[i].belief.items()) for i in self.enemies]
        order = (1, 0) if here[at[1]] < here[at[0]] else (0, 1)
        eat, own = maze.order(self.get_food(state).as_list()), self.get_food_you_are_defending(state).as_list()
        caps = maze.order(self.get_capsules(state))
        own_caps = maze.order(self.get_capsules_you_are_defending(state))
        score, left, goal = self.get_score(state), state.data.timeleft, self.goal
        team = [state.get_agent_state(i) for i in self.agentsOnTeam]
        g = [1.0, self.guarding, max(-2, min(2, score / 10)), math.tanh(score / 2), (score > 0) - (score < 0),
             left / 1200, math.exp(-left / 100), me.is_pacman, me.scared_timer / 40, me.scared_timer > 0,
             min(me.num_carrying, 20) / 10, me.num_carrying > 0, bank[p] / 20, mt.is_pacman, mt.scared_timer / 40,
             min(mt.num_carrying, 20) / 10, bank[mate] / 20, here[mate] / 30, len(eat) / 30, len(own) / 30,
             len(caps) / 2, len(own_caps) / 2, sum(a.num_returned for a in team) / 28,
             sum(a.num_returned for a in foes) / 28, min(me.num_carrying + mt.num_carrying, 30) / 10,
             min(sum(a.num_carrying for a in foes), 30) / 10, min(self.stall, 40) / 40, min(self.frozen, 60) / 60,
             self.sortie > 0, self.mode, goal is not None, here[goal] / 20 if goal else 0, self.lock > 0,
             self.bite_age < 6, self.plan is not None, sum(FADE7[there[f]] for f in eat) / 8]
        for k in order:
            e, q = foes[k], at[k]
            g += [e.is_pacman, e.scared_timer / 40, e.scared_timer > 0, min(e.num_carrying, 20) / 10, seen[k],
                  spots[k][1], here[q] / 20, there[q] / 20, bank[q] / 20, k == (self.index - 1) % 4 // 2,
                  sum(w * w for _, w in beliefs[k]), min([60] + [rows[q][c] for c in own_caps]) / 20,
                  sum(FADE4[rows[q][f]] for f in own) / 4 if e.is_pacman else 0]
        banked, lost = sum(a.num_returned for a in team), sum(a.num_returned for a in foes)
        # Own turns since our team (theirs) last ate or banked, and where the enemies were last turn.
        was = self.past or (0, None, 0, None, at)
        self.idle = self.idle + 1 if len(eat) >= was[0] and banked == was[1] else 0
        self.idle_foe = self.idle_foe + 1 if len(own) >= was[2] and lost == was[3] else 0
        self.past = len(eat), banked, len(own), lost, at
        g += [banked + me.num_carrying >= self.quota, banked + me.num_carrying + mt.num_carrying >= self.quota,
              lost + max(a.num_carrying for a in foes) >= self.quota,
              min(self.idle, 100) / 50, min(self.idle_foe, 100) / 50]
        for k in order:
            g += [max(-3, min(3, here[was[4][k]] - here[at[k]])) / 2,
                  max(-3, min(3, bank[was[4][k]] - bank[at[k]])) / 2]
        threat = [k for k in (0, 1) if not foes[k].is_pacman and foes[k].scared_timer <= 3]

        def lead(square, who=threat):
            return min([99] + [rows[at[k]][square] for k in who])
        food_lead, door_lead = [lead(f) for f in eat], [lead(b) for b in doors]
        caps_lead, own_lead = [lead(c) for c in caps], [lead(c, (0, 1)) for c in own_caps]
        away_lead = [(c, lead(c)) for c in self.away]
        near = min([99] + [here[f] for f in eat])
        safe = min([99] + [here[f] for f, d in zip(eat, food_lead) if d > here[f]])
        near_cap = min([99] + [here[c] for c in caps])
        ix, held = self.escapes[set(caps) == self.capsules0]
        pal = self.partner.goal if self.partner else None
        eaten, capset = set(eat), set(caps)
        out = []
        for a in legal:
            q = next((n for n, step in maze.edges[p] if step == a), p)
            row = rows[q]
            x = [a == Directions.STOP, a != Directions.STOP and a == REVERSE.get(self.last), a == planned,
                 a == self.last,
                 q in home, p in home and q not in home, p not in home and q in home, q in self.door_set,
                 len(maze.edges[q]) / 4, row[maze.mouth[q]] / 10 if q in maze.mouth else 0,
                 row[maze.home_mouth[q]] / 10 if q in maze.home_mouth else 0, q in eaten, q in capset,
                 bank[q] / 20, bank[q] - bank[p], self.recent.count(q) / 4, self.trail.count(q) / 8,
                 row[mate] / 30, row[mate] - here[mate], row[goal] - here[goal] if goal else 0,
                 row[pal] / 20 if pal else 0, row[pal] - here[pal] if pal else 0]
            margins = [d - row[b] for b, d in zip(doors, door_lead)]
            best = max(margins)
            x += [max(-1.5, min(1.5, best / 10)), sum(v > 0 for v in margins) / 10, best > 0]
            ds = [row[f] for f in eat]
            two = sorted(ds)[:2] + [99, 99]
            ok = [d for d, v in zip(ds, food_lead) if v > d]
            close = min(ok) if ok else 99
            x += [min(two[0], 40) / 20, min(two[1], 40) / 20, sum(FADE3[d] for d in ds) / 3,
                  sum(FADE7[d] for d in ds) / 8, min(close, 40) / 20, sum(FADE3[d] for d in ok) / 3,
                  sum(FADE7[d] for d in ok) / 8, len(ok) / 30, two[0] - near if ds else 0,
                  max(-2, min(2, close - safe)) if close < 99 and safe < 99 else 0]
            if ds:
                k = ds.index(two[0])
                f = eat[k]
                x += [rows[f][maze.mouth[f]] / 10 if f in maze.mouth else 0,
                      max(-1, min(1, (food_lead[k] - two[0]) / 10))]
            else:
                x += [0, 0]
            if caps:
                d, k = min((row[c], k) for k, c in enumerate(caps))
                x += [1, d / 20, max(-1, min(1, (caps_lead[k] - d) / 10)), d - near_cap, caps_lead[k] > d]
            else:
                x += [0] * 5
            if own_caps:
                d, k = min((row[c], k) for k, c in enumerate(own_caps))
                x += [1, d / 20, max(-1, min(1, (own_lead[k] - d) / 10))]
            else:
                x += [0] * 3
            x += [sum(FADE4[row[f]] for f in own) / 4, sum(FADE10[row[f]] for f in own) / 10]
            for k in order:
                e, s = foes[k], at[k]
                d, turn = row[s], row[s] - here[s]
                w1 = w2 = w4 = 0.0
                for b, w in beliefs[k]:
                    r = row[b]
                    if r <= 4:
                        w4 += w
                        if r <= 2:
                            w2 += w
                            if r <= 1:
                                w1 += w
                if k in threat:
                    x += [d == 0, d == 1, d == 2, d == 3, d in (4, 5), min(d, 40) / 20, turn, w1, w2, w4]
                    if q not in home and s not in home:
                        out_safe = q != s and held[ix[q] * len(ix) + ix[s]] > 0
                        x += [out_safe, not out_safe, 0]
                    else:
                        x += [0, 0, q in home]
                else:
                    x += [0] * 13
                if not e.is_pacman and e.scared_timer > 3:
                    x += [min(d, 40) / 20, turn, e.scared_timer > 2 * d + 1, max(-1, min(2, (e.scared_timer - d) / 20))]
                else:
                    x += [0] * 4
                cut = max(row[b] - rows[s][b] for b in doors)
                if e.is_pacman:
                    x += [d == 0, d == 1, d == 2, d == 3, min(d, 40) / 20, turn, w1, w4]
                    if q in home and s in home:
                        kept = q == s or not maze.lost[maze.cix[q] * len(maze.cix) + maze.cix[s]]
                        x += [kept, not kept]
                    else:
                        x += [0, 0]
                    x += [max(-1.5, min(1.5, cut / 10)), cut <= 0]
                else:
                    x += [0] * 10 + [max(-1.5, min(1.5, cut / 10)) if q in home else 0, 0]
            free = [99 if n in home or n in capset else lead(n) for n, _ in maze.edges[q]]
            x += [sum(v > 1 for v in free) / 4, sum(v > 2 for v in free) / 4,
                  sum(row[c] < d for c, d in away_lead) / len(away_lead)]
            x += [sum(rows[at[k]][f] < min(row[f], there[f]) for f in own) / 30 for k in order]
            x.append(max(-2, min(2, (lead(q) - bank[q]) / 10)))
            out.append(x)
        return g, out

