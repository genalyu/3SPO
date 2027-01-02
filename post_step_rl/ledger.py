"""Reconcile online event streams against the final checkpoint manifest."""
import argparse
import json
import math
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(label)


def canonical_protocol(protocol):
    """Only migrate missing legacy search defaults and CPU scheduling metadata."""
    p = dict(protocol)
    if p.get("mode") in ("immediate", "delayed", "batch") and not p.get("webshop"):
        p.setdefault("parallel_trajectories", False)
        p.setdefault("reference_device", 0)
        workers = p.pop("branch_workers", 0)
        require(type(workers) is int and 0 <= workers <= 7, "invalid branch workers")
    return p


def check_gates(gates, stats):
    """Compare the actual gate to a shadow table reset for this episode only."""
    require(all(type(v) is int and v >= 0 for v in gates.values()), "gate count")
    require(gates["decisions"] == stats["groups"] + stats["pruned"], "gate visits")
    require(gates["observed_closed"] == stats["pruned"], "closed gates")
    require(gates["only_other_history"] <= gates["would_open_local"] <= stats["pruned"],
            "prior history")
    require(gates["would_close_local"] <= stats["groups"], "local closure")


def audit(rows, final, previous=None):
    protocol = final["protocol"]
    if previous is not None:
        require(canonical_protocol(previous["protocol"]) == canonical_protocol(protocol), "protocol changed")
    initial = previous or dict(index=0, tokens=0, version=0)
    episode, tokens, version = (initial[k] for k in ("index", "tokens", "version"))
    menu_floor = protocol.get("menu_floor", False)
    require(not menu_floor or (protocol.get("webshop") and protocol.get("floor_invalid")),
            "menu floor protocol")
    gated = protocol.get("winning_path", False)
    protected = protocol.get("protect_winners", False)
    require(not protected or gated, "winner protection protocol")
    require(not gated or (protocol.get("require_win") and protocol["mode"] == "batch"
                          and not protocol.get("webshop")), "path protocol")
    immediate = protocol["mode"] == "immediate"
    require(immediate or protocol["mode"] in ("delayed", "batch"), "schedule")
    totals = dict(prompt=0, generation=0, groups=0, interactions=0, replays=0,
                  outcomes=0, wins=0, skipped=0, updates=0, discarded=0, pruned=0)
    task = None
    for row in rows:
        if task is None:
            task = row["task"]
            counts = {k: 0 for k in totals}
            path, selected = [], set()
        require(row["task"] == task and row["episode"] == episode, "episode order")
        kind = row["event"]
        if gated and kind in ("group", "outcome"):
            history = row["prefix" if kind == "group" else "actions"]
            path = path[:len(history)]
            require(len(path) == len(history) and all(a in node[1] for a, node in zip(history, path)),
                    "DFS ancestry")
        if kind == "group":
            lengths = row["lengths"]
            if protocol.get("webshop"):
                require(all(len(row[k]) == len(lengths) for k in
                            ("valid", "scores", "ended", "won", "terminal")), "shop group")
                for score, won, ended, done, valid in zip(row["scores"], row["won"],
                        row["ended"], row["terminal"], row["valid"]):
                    require(type(valid) is bool and type(ended) is bool and
                            0 <= score <= 1 and (not score or ended) and won == int(score == 1)
                            and done == (ended or len(row["prefix"]) == 29), "shop outcome")
            n, m = len(lengths), sum(lengths)
            require(n and all(1 <= x <= 512 for x in lengths) and
                    1 <= row["prompt_length"] <= (4096 if protocol.get("webshop") else 2048), "lengths")
            require(all(len(row[k]) == n for k in
                        ("rewards", "actions", "observations", "terminal", "won")), "group size")
            require(all(len(row[k]) == m for k in
                        ("behavior_lp", "reference_lp", "response_ids")), "token records")
            require(all(math.isfinite(x) for k in ("behavior_lp", "reference_lp", "rewards")
                        for x in row[k]), "nonfinite")
            require(row["group"] == counts["groups"] and row["behavior"] == version, "version")
            if protocol.get("unique_branches"):
                order = sorted(range(n), key=row["rewards"].__getitem__, reverse=True)
                require(row["order"] == order, "branch order")
                if protocol.get("no_backtrack"):
                    order = order[:1]
                first = {}
                for i in order:
                    key = tuple(row[k][i] for k in ("actions", "observations", "won", "terminal"))
                    first.setdefault(key, i)
                require(row["expanded"] == list(first.values()), "expanded branches")
            else:
                require("expanded" not in row, "unexpected branch filter")
            targets = row["rewards"]
            if protocol.get("floor_invalid"):
                flags = (row["menu_valid" if menu_floor else "valid"] if protocol.get("webshop") else
                         [a != "invalid action" for a in row["actions"]])
                require(len(flags) == n and all(type(x) is bool for x in flags), "action validity")
                floor = min(targets)
                targets = [v if ok else floor for v, ok in zip(targets, flags)]
            if protocol.get("cap_repeat") and row["prefix"]:
                repeated = {i for i in range(n) if row["actions"][i] == row["prefix"][-1]
                            and not row["terminal"][i]}
                other = [v for i, v in enumerate(targets) if i not in repeated]
                if other:
                    cap = other[0] if len(set(other)) == 1 else sum(other) / len(other)
                    targets = [min(v, cap) if i in repeated else v for i, v in enumerate(targets)]
            if protocol.get("floor_invalid") or protocol.get("cap_repeat"):
                require(row.get("learning_rewards") == targets, "learning rewards")
            else:
                require("learning_rewards" not in row, "unexpected learning rewards")
            changed = len(set(targets)) > 1
            if gated:
                path.append((row["group"], row["actions"], changed))
            counts["updates" if changed else "skipped"] += 1
            version += int(immediate and changed)
            require(row["after"] == version, "update timing")
            counts["groups"] += 1
            counts["interactions"] += n
            counts["replays"] += n * len(row["prefix"])
            prompt = n * row["prompt_length"]
            counts["prompt"] += prompt
            counts["generation"] += m
            tokens += prompt + m
        elif kind == "outcome":
            if protected:
                indices = row["draws"]
                require(len(indices) == len(path) and all(
                    type(i) is int and 0 <= i < len(node[1]) and node[1][i] == a
                    for i, node, a in zip(indices, path, row["actions"])), "winning draw")
            counts["outcomes"] += 1
            counts["wins"] += row["won"]
            if gated and row["won"]:
                selected.update(g for g, _, changed in path if changed)
        elif kind == "boundary":
            stats = row["stats"]
            if "episode_gates" in row:
                check_gates(row["episode_gates"], stats)
            if protocol["mode"] == "batch":
                if gated:
                    counts["skipped"] += counts["updates"] - len(selected)
                    counts["updates"] = len(selected)
                elif protocol.get("require_win") and not counts["wins"]:
                    counts["skipped"] += counts["updates"]
                    counts["updates"] = 0
                counts["updates"] = int(counts["updates"] > 0)
            require(not row["pending"] and not row["frontier"], "interrupted")
            for k in ("pruned", "discarded"):
                counts[k] = stats[k]
                require(counts[k] >= 0, k)
            require(stats["complete"] == (counts["discarded"] == 0) and
                    stats["budget_end"] == bool(counts["discarded"]), "boundary type")
            if counts["discarded"]:
                require(counts["outcomes"] == protocol["leaf_cap"], "leaf budget")
            for k, v in counts.items():
                if k not in ("prompt", "generation"):
                    require(stats[k] == v, k)
                totals[k] += v
            if not immediate:
                version += counts["updates"]
            require(row["version"] == version, "boundary version")
            episode += 1
            task = None
        else:
            raise ValueError("unknown event")
        require(tokens == row["tokens"], "token counter")
    require(task is None and episode > initial["index"], "unfinished stream")
    require((episode, tokens, version) == tuple(final[k] for k in
            ("index", "tokens", "version")), "checkpoint mismatch")
    return totals


def repeat_credit(rows, final, previous=None):
    """Audit sampled ALFWorld actions, not trajectory wins or gradient signs."""
    require(not final["protocol"].get("webshop"), "ALFWorld only")
    by_kind = {kind: dict(samples=0, positive=0, negative=0, tied=0, advantage=0.)
               for kind in ("initial", "repeated", "different", "invalid")}

    def observe():
        for row in rows:
            yield row
            if row["event"] != "group":
                continue
            prefix, rewards = row["prefix"], row.get("learning_rewards", row["rewards"])
            offsets = [x - rewards[0] for x in rewards]
            avg = math.fsum(offsets) / len(offsets)
            std = math.sqrt(math.fsum((x-avg)**2 for x in offsets) / len(offsets))
            for action, value in zip(row["actions"], offsets):
                kind = ("invalid" if action == "invalid action" else
                        "initial" if not prefix else
                        "repeated" if action == prefix[-1] else "different")
                stats = by_kind[kind]
                stats["samples"] += 1
                stats["positive" if value > avg else "negative" if value < avg else "tied"] += 1
                stats["advantage"] += (value-avg) / (std+1e-8)

    totals = audit(observe(), final, previous)
    require(sum(r["samples"] for r in by_kind.values()) == totals["interactions"], "samples")
    return dict(totals=totals, by_kind=by_kind)


def _protected_counts(rows, counts):
    """Reconstruct affected draws from visited leaves, counting shared ancestors once."""
    import torch
    path, visited = [], set()
    for row in rows:
        yield row
        kind = row["event"]
        if kind == "group":
            del path[len(row["prefix"]):]
            path.append((row["group"], row.get("learning_rewards", row["rewards"])))
        elif kind == "outcome" and row["won"]:
            for (group, rewards), draw in zip(path, row["draws"]):
                if len(set(rewards)) > 1:
                    visited.add((group, draw, tuple(rewards)))
        elif kind == "boundary":
            changed, groups = 0, set()
            for group, draw, rewards in visited:
                r = torch.tensor(rewards, dtype=torch.float64, device="cpu")
                centered = r - r[0]
                adv = ((centered - centered.mean()) / (centered.std(unbiased=False) + 1e-8)).float()
                if adv[draw] < 0:
                    changed += 1
                    groups.add(group)
            stats = row["stats"]
            require(len({g for g, _, _ in visited}) == stats["groups"] - stats["skipped"],
                    "protected group coverage")
            counts["winning_draws"] += len(visited)
            counts["affected_draws"] += changed
            counts["affected_groups"] += len(groups)
            counts["affected_updates"] += int(changed > 0)
            visited.clear()
            path.clear()


def coverage(rows, final, previous=None):
    """Audit a checkpoint prefix, counting episodes separately from DFS leaves."""
    report = dict(episodes=0, updated=0, sampled=0, with_outcomes=0, solved=0,
                  tracked=0, prior_only=0, local_open=0, root_closed=0,
                  all_children_closed_by_prior=0, longest_without_update=0)

    def observe():
        streak = 0
        for row in rows:
            yield row
            if row["event"] != "boundary":
                continue
            s = row["stats"]
            report["episodes"] += 1
            report["updated"] += s["updates"] > 0
            report["sampled"] += s["groups"] > 0
            report["with_outcomes"] += s["outcomes"] > 0
            report["solved"] += s["wins"] > 0
            streak = 0 if s["updates"] else streak + 1
            report["longest_without_update"] = max(report["longest_without_update"], streak)
            if "episode_gates" in row:
                g = row["episode_gates"]
                report["tracked"] += 1
                report["prior_only"] += g["only_other_history"]
                report["local_open"] += g["would_open_local"]
                report["root_closed"] += s["groups"] == 0 and s["pruned"] == 1
                report["all_children_closed_by_prior"] += (
                    s["groups"] == 1 and s["outcomes"] == 0 and
                    g["only_other_history"] == s["interactions"] > 0 and
                    s["discarded"] == 0)
            if row["episode"] + 1 == final["index"]:
                break

    stream = observe()
    if final["protocol"].get("protect_winners"):
        report["protection"] = dict(winning_draws=0, affected_draws=0, affected_groups=0,
                                    affected_updates=0)
        stream = _protected_counts(stream, report["protection"])
    totals = audit(stream, final, previous)
    return dict(report, totals=totals)


def chain(runs, final):
    """Stream full search history and verify each resume boundary, oldest first."""
    if not runs:
        raise ValueError("empty run list")
    episode = version = tokens = 0
    protocol = canonical_protocol(final["protocol"])
    for i, run in enumerate(runs):
        previous = run / "previous.json"
        require(previous.exists() == bool(i), "missing or unexpected parent")
        require(canonical_protocol(json.loads((run / "protocol.json").read_text())) == protocol,
                "run protocol")
        if i:
            manifest = json.loads(previous.read_text())
            require(canonical_protocol(manifest["protocol"]) == protocol, "parent protocol")
            require((episode, version, tokens) == tuple(manifest[k] for k in
                    ("index", "version", "tokens")), "parent counters")
            saved = runs[i-1] / f"step-{episode}" / "complete.json"
            require(json.loads(saved.read_text()) == manifest, "parent manifest")
        start = episode
        stop = (json.loads((runs[i+1] / "previous.json").read_text())["index"]
                if i+1 < len(runs) else final["index"])
        require(start < stop <= final["index"], "segment bounds")
        with (run / "events.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                require(row["episode"] == episode, "history gap")
                yield row
                if row["event"] == "boundary":
                    episode += 1
                    version, tokens = row["version"], row["tokens"]
                    if episode == stop:
                        break
        require(episode == stop, "short history")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--previous", type=Path)
    args = p.parse_args()
    with args.events.open() as stream:
        print(json.dumps(audit(map(json.loads, stream), json.loads(args.manifest.read_text()),
                               json.loads(args.previous.read_text()) if args.previous else None)))


def closed_credit(rows, final):
    """Rebuild ALFWorld scores in event order, without loading model weights."""
    from .variants import from_args
    from types import SimpleNamespace
    p = final["protocol"]
    require(not p.get("webshop") and not p.get("uniform"), "adaptive ALFWorld only")
    table = from_args(SimpleNamespace(**p))
    states = {}
    result = dict(groups=0, closed=0, closed_positive=0, mixed=0,
                  preferred=0, preferred_without_shape=0, repeated_closed_positive=0, preferred_guarded=0)

    def path(actions):
        return tuple(states[actions[:i]] for i in range(len(actions)+1))

    def observe():
        for row in rows:
            yield row
            if row["event"] == "boundary":
                states.clear()
            elif row["event"] == "outcome":
                table.record(path(tuple(row["actions"])), row["won"])
            elif row["event"] == "group":
                prefix = tuple(row["prefix"])
                def key(obs):
                    return (row["task"], obs) if p.get("task_statistics") else obs
                if not prefix:
                    _, sep, tail = row["prompt"].partition("your current observation is:\n")
                    root, end, _ = tail.partition("\nYour admissible actions of the current")
                    require(sep and end and root, "root observation")
                    states[()] = key(root)
                history = path(prefix)
                children = [(key(q), ok) for q, ok in zip(row["observations"], row["won"])]
                scores = table.rewards(history, children)
                require(scores == row["rewards"], "reward reconstruction")
                require(table.size(history) == len(scores), "group reconstruction")
                result["groups"] += 1
                closed, opened = [], []
                for i, ((q, ok), action) in enumerate(zip(children, row["actions"])):
                    require(states.setdefault(prefix+(action,), q) == q, "transition mismatch")
                    if row["terminal"][i] or ok:
                        continue
                    if table.score(q, len(history)+1) == 0:
                        closed.append(i)
                        result["closed"] += 1
                        if math.fsum(scores[i] - v for v in scores) > 0:
                            result["closed_positive"] += 1
                            if prefix and prefix[-1] == action and action != "invalid action":
                                result["repeated_closed_positive"] += 1
                    else:
                        opened.append(i)
                if closed and opened:
                    result["mixed"] += 1
                    def prefers(values):
                        return max(values[i] for i in closed) > max(values[i] for i in opened)
                    result["preferred"] += int(prefers(scores))
                    original_guard = table.guard_closed
                    table.guard_closed = True
                    result["preferred_guarded"] += int(prefers(table.rewards(history, children)))
                    table.guard_closed = original_guard
                    omit = table.omit
                    table.omit = "shape"
                    alt = table.rewards(history, children)
                    table.omit = omit
                    if omit == "novelty":
                        alt = [0.] * len(scores)
                    result["preferred_without_shape"] += int(prefers(alt))
    totals = audit(observe(), final)
    require(result["groups"] == totals["groups"], "group count")
    return result


def branch_counts(rows):
    """Describe observed search prefixes, including unfinished episodes.

    Repeated prefixes need not give identical draws. These counts are not a
    counterfactual estimate of the cost or return of a different search policy.
    """
    reports = []
    prefixes = set()
    for row in rows:
        if row["event"] not in ("group", "boundary"):
            continue
        index = row["episode"]
        if not reports or reports[-1]["episode"] != index:
            if reports:
                require(reports[-1]["finished"] and index == reports[-1]["episode"]+1,
                        "episode transition")
            prefixes.clear()
            reports.append(dict(episode=index, finished=False, groups=0, draws=0,
                                identical_siblings=0, repeated_prefixes=0,
                                tied_groups=0, all_identical=0))
        report = reports[-1]
        require(not report["finished"], "event after boundary")
        if row["event"] == "boundary":
            require(report["groups"] == row["stats"]["groups"], "group total")
            report["finished"] = True
            continue
        require(row["group"] == report["groups"], "group order")
        keys = ("actions", "observations", "won", "terminal")
        n = len(row["rewards"])
        require(n > 0 and all(len(row[k]) == n for k in keys), "candidate count")
        distinct = len(set(zip(*(row[k] for k in keys))))
        prefix = tuple(row["prefix"])
        report["repeated_prefixes"] += int(prefix in prefixes)
        prefixes.add(prefix)
        report["groups"] += 1
        report["draws"] += n
        report["identical_siblings"] += n-distinct
        report["all_identical"] += int(n > 1 and distinct == 1)
        report["tied_groups"] += int(len(set(row.get("learning_rewards", row["rewards"]))) == 1)
    return reports


def first_difference(left, right):
    """Locate the first recorded divergence; do not infer its cause from a seed."""
    from itertools import zip_longest
    common = ("event", "episode", "task")
    fields = {
        "group": ("group", "behavior", "prefix", "prompt", "prompt_length", "cardinality",
                  "response_ids", "lengths", "actions", "observations", "terminal", "won",
                  "rewards", "order", "after"),
        "outcome": ("actions", "won"),
        "boundary": ("stats", "version", "pending", "frontier"),
    }
    result = dict(groups=0, outcomes=0, failures=0, first_numeric=None, difference=None)
    for index, (a,b) in enumerate(zip_longest(left,right)):
        if a is None or b is None:
            result["difference"] = "left_ended" if a is None else "right_ended"
            return result
        require(a["event"] in fields and b["event"] in fields, "unsupported event")
        for k in common + fields[a["event"]]:
            if a[k] != b[k]:
                result["difference"] = k
                result["event_index"] = index
                return result
        if a["event"] == "group":
            if a.get("learning_rewards", a["rewards"]) != b.get("learning_rewards", b["rewards"]):
                result.update(difference="learning_rewards", event_index=index)
                return result
            for k in ("behavior_lp", "reference_lp"):
                if result["first_numeric"] is None and a[k] != b[k]:
                    require(len(a[k]) == len(b[k]), "token score shape")
                    result["first_numeric"] = dict(group=result["groups"], field=k,
                        max_abs=max(abs(x-y) for x,y in zip(a[k],b[k])))
            result["groups"] += 1
        elif a["event"] == "outcome":
            result["outcomes"] += 1
            result["failures"] += int(not a["won"])
    return result


def duplicate_replay_budget(rows):
    """Hypothetical savings for deterministic siblings, never recorded as real savings."""
    counts = dict(draws=0, replay_steps=0, duplicate_draws=0, duplicate_replays=0, conflicts=0)
    for row in rows:
        if row["event"] != "group":
            continue
        depth = len(row["prefix"])
        seen = {}
        for i, action in enumerate(row["actions"]):
            result = (row["observations"][i], row["terminal"][i], row["won"][i],
                      row["scores"][i] if "scores" in row else None)
            counts["draws"] += 1
            counts["replay_steps"] += depth
            if action in seen:
                if seen[action] != result:
                    counts["conflicts"] += 1
                else:
                    counts["duplicate_draws"] += 1
                    counts["duplicate_replays"] += depth
            seen[action] = result
    return counts


def protection_prefix(control, variant):
    """Compare audited runs through the batch that first clips a winning draw.

    Inputs must have passed coverage and the winning_path vs protect_winners
    protocol check. Later differences are not evidence of pre-update drift.
    """
    counts = dict(winning_draws=0, affected_draws=0, affected_groups=0, affected_updates=0)
    state = dict(first_affected_episode=None, first_affected_version=None)

    def through_effect():
        # _protected_counts consumes a boundary when resumed after its yield.
        last = None
        for row in _protected_counts(variant, counts):
            if counts["affected_updates"]:
                break
            if row["event"] == "boundary":
                last = row
            yield row
        if counts["affected_updates"]:
            state.update(first_affected_episode=last["episode"], first_affected_version=last["version"])

    def bounded_control():
        for row in control:
            if state["first_affected_episode"] is not None:
                break
            yield row

    # zip_longest advances the variant first, including on final exhaustion.
    match = first_difference(through_effect(), bounded_control())
    state.update(comparison=match, matched=match["difference"] is None and match["first_numeric"] is None)
    return state
