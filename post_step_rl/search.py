"""Budgeted depth-first interaction with explicit behavior-policy versions."""
import time
from dataclasses import dataclass, field

from .core import restore
from .evaluate import parse, prompt


class TaskTable:
    """Namespace statistics alone. Prompts and simulator observations stay unchanged."""
    def __init__(self, table, key):
        if not isinstance(key, str) or not key:
            raise ValueError("missing stable task identifier")
        self.table, self.key, self.g = table, key, table.g

    def path(self, states):
        return tuple((self.key, s) for s in states)

    def record(self, states, won):
        self.table.record(self.path(states), won)

    def rewards(self, states, children):
        return self.table.rewards(self.path(states), [((self.key, s), won) for s, won in children])

    def size(self, states):
        return self.table.size(self.path(states))


@dataclass(frozen=True)
class Branch:
    states: tuple
    actions: tuple = ()
    won: int = 0
    done: bool = False
    ancestors: tuple = field(default=(), compare=False)


def search(game, task, table, policy, log, *, max_groups, mode="immediate",
           backtrack=True, adaptive=True, max_outcomes=None, react=False, task_key=None, unique_branches=False,
           floor_invalid=False, cap_repeat=False, replay_probe=None, require_win=False, winning_path=False,
           protect_winners=False, menu_floor=False):
    """Run a search up to a hard resource cutoff, counting only completed leaves.

    policy.sample returns an immutable group with texts and a version.
    policy.learn consumes stored samples and frozen rewards. An interrupted
    frontier is returned to the caller and never described as exhausted.
    A separately requested leaf cap ends a bounded search, records discarded
    branches, and flushes delayed updates. Use None for full DFS exhaustion.
    """
    if mode not in ("immediate", "delayed", "batch") or max_groups < 1:
        raise ValueError("Invalid schedule")
    if max_outcomes is not None and max_outcomes <= 0:
        raise ValueError("Nonpositive outcome budget")
    if menu_floor:
        if not floor_invalid or not hasattr(game, "question"):
            raise ValueError("menu_floor requires WebShop and floor_invalid")
        from .grpo import offered
    if protect_winners and not winning_path:
        raise ValueError("protect_winners needs winning_path")
    if winning_path and not require_win:
        raise ValueError("winning_path needs require_win")
    if require_win and mode != "batch":
        raise ValueError("require_win needs batch mode")
    if task_key is not None:
        table = TaskTable(table, task_key)
    stack = [Branch((game.reset(task),))]
    pending = []
    candidates, successful = [], {}
    stats = dict(groups=0, interactions=0, replays=0, outcomes=0, wins=0,
                 updates=0, skipped=0, pruned=0)

    def learn(samples, rewards):
        before = policy.version
        policy.learn(samples, rewards)
        if policy.version != before + 1:
            raise RuntimeError("Missing policy update")
        stats["updates"] += 1

    stats["discarded"] = 0
    while stack:
        if max_outcomes is not None and stats["outcomes"] >= max_outcomes:
            stats["discarded"] = len(stack)
            stack.clear()
            break
        node = stack.pop()
        if node.done:
            table.record(node.states, node.won)
            stats["outcomes"] += 1
            stats["wins"] += node.won
            if winning_path and node.won:
                for g, draw in node.ancestors:
                    successful.setdefault(g, set()).add(draw)
            event = dict(event="outcome", actions=node.actions, won=node.won)
            if protect_winners:
                event["draws"] = [i for _, i in node.ancestors]
            log(event)
            continue
        started = time.perf_counter()
        n = table.size(node.states)
        if n == 0:
            stats["pruned"] += 1
            continue
        if stats["groups"] == max_groups:
            stack.append(node)
            break
        if not adaptive:
            n = table.g
        restore(game, task, node.actions, node.states)
        stats["replays"] += len(node.actions)
        choices = sorted(game.state.admissible_commands)
        history = list(zip(node.states[:-1], node.actions))
        shopping = hasattr(game, "question")
        question = (game.question(history, node.states[-1]) if shopping else
                    prompt(node.states[0], history, node.states[-1], choices, react=react))
        details = dict(valid=[], scores=[], ended=[]) if shopping else {}
        if menu_floor:
            # All siblings share the parent menu, including cached replay hits.
            menu = dict(has_search_bar=game.available["has_search_bar"],
                        clickables=tuple(game.available["clickables"]))
            details["menu_valid"] = []
        samples = policy.sample(question, n)
        if samples.version != policy.version or len(samples.texts) != n:
            raise RuntimeError("Stale or incomplete group")
        children = []
        futures = None
        if not shopping and hasattr(game, "siblings"):
            actions = [parse(text, choices) or "invalid action" for text in samples.texts]
            futures = game.siblings(task, node, choices, actions[1:])
            if len(futures) != n - 1:
                raise RuntimeError("missing sibling")
            stats["replays"] += (n - 1) * len(node.actions)
        # Offline probe only. Preserve logical counts for exact comparison with source logs.
        cache = {}
        if replay_probe is not None and not shopping:
            raise ValueError("replay probe requires WebShop")
        for i, text in enumerate(samples.texts):
            if shopping:
                action, valid = game.parse(text)
                details["valid"].append(valid)
                if menu_floor:
                    details["menu_valid"].append(offered(action, menu))
            else:
                action = parse(text, choices) or "invalid action"
            hit = replay_probe is not None and action in cache
            if i and futures is None:
                if not hit:
                    restore(game, task, node.actions, node.states)
                stats["replays"] += len(node.actions)
                if not hit and choices != sorted(game.state.admissible_commands):
                    raise RuntimeError("Restored action set differs")
            if hit:
                obs, won, done, info = cache[action]
                replay_probe["saved_steps"] += len(node.actions)
                replay_probe["saved_actions"] += 1
            else:
                obs, won, done, info = (futures[i-1].result() if i and futures is not None
                                        else game.step(action))
                if replay_probe is not None:
                    cache[action] = (obs, won, done, dict(info))
                    replay_probe["executed_steps"] += len(node.actions)
                    replay_probe["executed_actions"] += 1
            if shopping:
                details["scores"].append(info["task_score"])
                details["ended"].append(info["terminal"])
            children.append(Branch(node.states + (obs,), node.actions + (action,), won, done,
                                   node.ancestors + ((stats["groups"], i),) if winning_path else ()))
            stats["interactions"] += 1
        rewards = tuple(table.rewards(node.states, [(b.states[-1], b.won) for b in children]))
        # Keep the original DFS scores. Only change the learning signal.
        targets = rewards
        if floor_invalid:
            valid = details["menu_valid" if menu_floor else "valid"] if shopping else [b.actions[-1] != "invalid action" for b in children]
            floor = min(rewards)
            targets = tuple(r if ok else floor for r, ok in zip(rewards, valid))
            details["learning_rewards"] = targets
        if cap_repeat:
            # Cap a repeated nonterminal action at the mean of alternative draws.
            # No cap for a terminal purchase or a group without alternatives.
            if node.actions:
                repeated = [b.actions[-1] == node.actions[-1] and not b.done for b in children]
                others = [v for v, same in zip(targets, repeated) if not same]
                if others and any(repeated):
                    cap = sum(others) / len(others) if min(others) != max(others) else others[0]
                    targets = tuple(min(v, cap) if same else v for v, same in zip(targets, repeated))
            details["learning_rewards"] = targets
        if len(set(targets)) < 2:
            stats["skipped"] += 1
        elif mode == "immediate":
            try:
                learn(samples, targets)
            except Exception as exc:
                log(dict(event="failed_update", error=type(exc).__name__,
                         behavior=samples.version, prompt=question, prefix=node.actions,
                         rewards=rewards, actions=[c.actions[-1] for c in children],
                         observations=[c.states[-1] for c in children],
                         terminal=[c.done for c in children], won=[c.won for c in children], **details))
                raise
        else:
            pending.append((samples, targets))
            if winning_path:
                candidates.append(stats["groups"])
        order = sorted(range(n), key=rewards.__getitem__, reverse=True)
        chosen = order if backtrack else order[:1]
        if unique_branches:
            # All draws still enter the policy loss. Only DFS expansion changes.
            visited = set()
            unique = []
            for i in chosen:
                if children[i] not in visited:
                    visited.add(children[i])
                    unique.append(i)
            chosen = unique
            details["expanded"] = chosen
        stack.extend(children[i] for i in reversed(chosen))
        if hasattr(policy, "synchronize"):
            policy.synchronize()
        log(dict(cardinality=len(choices), decision_seconds=time.perf_counter()-started,
                 event="group", behavior=samples.version, after=policy.version,
                 prompt=question, prefix=node.actions, rewards=rewards, order=order,
                 actions=[c.actions[-1] for c in children],
                 observations=[c.states[-1] for c in children],
                 terminal=[c.done for c in children], won=[c.won for c in children], **details))
        stats["groups"] += 1
    if not stack:
        if winning_path:
            # Use actual visited leaves, never unvisited siblings or matching text prefixes.
            retained = []
            for g, item in zip(candidates, pending):
                if g not in successful:
                    continue
                if protect_winners:
                    mask = tuple(i in successful[g] for i in range(len(item[1])))
                    item = (*item, mask)
                retained.append(item)
            pending = retained
            stats["skipped"] += len(candidates) - len(pending)
        elif require_win and not stats["wins"]:
            # Withhold the whole update, preserving visits, search scores and the rollout.
            stats["skipped"] += len(pending)
            pending.clear()
        if mode == "batch" and pending:
            before = policy.version
            policy.learn_batch(pending)
            if policy.version != before + 1:
                raise RuntimeError("expected a single episode update")
            stats["updates"] += 1
        else:
            for samples, rewards in pending:
                learn(samples, rewards)
        pending.clear()
    stats["complete"] = not stack and not stats["discarded"]
    stats["budget_end"] = bool(stats["discarded"])
    return stats, stack, pending
