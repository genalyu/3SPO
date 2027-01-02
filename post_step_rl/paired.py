"""Compare two sets of replay-audited evaluation reports in percentage points."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev


def summarize(values):
    n = len(values)
    if n not in (3, 5) or not all(map(math.isfinite, values)):
        raise ValueError("expected three or five finite seed scores")
    avg, sd = mean(values), stdev(values)
    half = {3: 4.3026527297, 5: 2.7764451052}[n] * sd / math.sqrt(n)
    return dict(mean=avg, sd=sd, ci95=[avg-half, avg+half])


def task_pairs(pairs):
    """Descriptive paired counts for a single fixed seed, with no seed CI."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("empty task set")
    return dict(n=len(pairs), left_only=sum(x == 1 and y != 1 for x, y in pairs),
                right_only=sum(x != 1 and y == 1 for x, y in pairs),
                both=sum(x == y == 1 for x, y in pairs),
                neither=sum(x != 1 and y != 1 for x, y in pairs),
                higher=sum(x > y for x, y in pairs), lower=sum(x < y for x, y in pairs),
                tied=sum(x == y for x, y in pairs))


def compare(left, right, seeds):
    expected = set(seeds)
    if len(expected) != len(seeds) or len(expected) not in (1, 3, 5):
        raise ValueError("invalid seed plan")
    protocol = None
    arms = []
    for reports in (left, right):
        scores = {}
        for r in reports:
            seed, outcomes = r["seed"], r["outcomes"]
            if type(seed) is not int or seed in scores or seed not in expected:
                raise ValueError("duplicate or unexpected seed")
            key = (r["split"], r["react"], frozenset(outcomes), r.get("native_thinking", r["react"]))
            shards = r.get("shards", [])
            if shards:
                world = len(shards)
                for rank, shard in enumerate(shards):
                    if (shard["rank"], shard["world"], shard["sampling_seed"], shard["n"]) != (
                            rank, world, seed+rank, len(range(rank, r["n"], world))):
                        raise ValueError("invalid sampling assignment")
            key += (len(shards),)
            if protocol is None:
                protocol = key
            if key != protocol:
                raise ValueError("incompatible split, prompt or task inventory")
            n = {"valid_seen": 140, "valid_unseen": 134}[r["split"]]
            if len(outcomes) != n or r["n"] != n or any(
                    type(v) not in (bool, int) or v not in (0, 1) for v in outcomes.values()) or sum(outcomes.values()) != r["wins"]:
                raise ValueError("inconsistent audited counts")
            scores[seed] = 100 * r["wins"] / n
        if scores.keys() != expected:
            raise ValueError("missing seeds")
        arms.append([scores[s] for s in seeds])
    a, b = arms
    if len(seeds) == 1:
        x, y = left[0]["outcomes"], right[0]["outcomes"]
        return dict(split=protocol[0], react=protocol[1], native_thinking=protocol[3],
                    seeds=seeds, scope="single_seed", world=protocol[4],
                    tasks=task_pairs((x[k], y[k]) for k in x), **contrast(a, b))
    diff = [x-y for x, y in zip(a, b)]
    return dict(split=protocol[0], react=protocol[1], native_thinking=protocol[3], seeds=seeds,
                left=a, right=b, differences=diff, left_summary=summarize(a),
                right_summary=summarize(b), paired=summarize(diff))


def contrast(a, b):
    differences = [x-y for x, y in zip(a, b)]
    if len(a) == len(b) == 1:
        return dict(left=a, right=b, differences=differences)
    return dict(left=a, right=b, differences=differences, left_summary=summarize(a),
                right_summary=summarize(b), paired=summarize(differences))


def outcome_alignment(rows):
    """Compare distinct actions at fixed prefixes with observed later completions.

    Only batch rollouts have a fixed policy throughout the episode. Actions with
    both successful and unsuccessful suffixes are counted separately. Paths may
    be revisited, so the unit is a prefix/action, not a particular sampled edge.
    """
    from collections import Counter
    counts = Counter()
    episode = []
    for row in rows:
        kind = row["event"]
        if kind == "group":
            values = row.get("learning_rewards", row["rewards"])
            if not values or len(row["actions"]) != len(values):
                raise ValueError("bad group")
            episode.append((tuple(row["prefix"]), list(zip(row["actions"], values))))
        elif kind == "outcome":
            if row["won"] not in (0, 1):
                raise ValueError("bad outcome")
            episode.append((tuple(row["actions"]), int(row["won"])))
        elif kind == "boundary":
            evidence = {}
            for prefix, data in reversed(episode):
                if isinstance(data, int):
                    for i in range(1, len(prefix)+1):
                        path = prefix[:i]
                        evidence[path] = evidence.get(path, 0) | (1 << data)
                    continue
                actions = {}
                for action, value in data:
                    if actions.setdefault(action, value) != value or not math.isfinite(value):
                        raise ValueError("inconsistent reward for repeated action")
                buckets = [[], [], [], []]
                for action, value in actions.items():
                    buckets[evidence.get(prefix+(action,), 0)].append(value)
                unknown, lost, won, mixed = buckets
                counts.update(groups=1, unknown=len(unknown), failed_only=len(lost),
                              won_only=len(won), mixed=len(mixed))
                if won and lost:
                    diff = max(won) - max(lost)
                    counts["aligned" if diff > 0 else "reversed" if diff < 0 else "tied"] += 1
                if won:
                    counts["success_groups"] += 1
                    counts["success_below_max"] += max(won) < max(actions.values())
            episode.clear()
            counts["episodes"] += 1
        else:
            raise ValueError("unexpected event")
    if episode or not counts["episodes"]:
        raise ValueError("missing episode boundary")
    return dict(counts)


def trace_report(marker, label):
    with (marker.parent.parent / "events.jsonl").open() as f:
        counts = outcome_alignment(map(json.loads, f))
    if counts["episodes"] != json.loads(marker.read_text())["index"]:
        raise ValueError("incomplete trace")
    Path(f"alignment{label}.json").write_text(json.dumps(counts))
    print("alignment", label, counts, flush=True)


def score_transitions(pairs):
    """Rows are control scores, columns are treatment scores. Keep partial credit separate."""
    def bucket(x):
        return "zero" if x == 0 else "full" if x == 1 else "partial"

    cells = {}
    for treatment, control in pairs:
        key = bucket(control) + "_to_" + bucket(treatment)
        cell = cells.setdefault(key, dict(n=0, delta=0.))
        cell["n"] += 1
        cell["delta"] += treatment - control
    return cells


def shopping(left, right, seeds):
    """Compute differences across paired seeds, never treating tasks as seeds."""
    if len(set(seeds)) != len(seeds) or len(seeds) not in (1, 3, 5):
        raise ValueError("seed plan")
    protocol = None
    arms = []
    for reports in (left, right):
        records = {}
        for r in reports:
            seed = r["seed"]
            if type(seed) is not int or seed not in seeds or seed in records:
                raise ValueError("unexpected seed")
            shared = tuple(r["shared"]["tasks"])
            other = tuple(r["unshared"]["tasks"])
            if sorted(shared+other) != list(range(500)) or not 1 <= r["world"] <= 500:
                raise ValueError("invalid partition")
            identity = (r["inventory"], r["world"], shared, other)
            if protocol is None:
                protocol = identity
            if protocol != identity:
                raise ValueError("mismatched shopping protocol")
            scores = r["task_scores"]
            if len(scores) != 500 or not all(type(v) in (int, float) and 0 <= v <= 1 for v in scores):
                raise ValueError("bad task score")
            values = {}
            for name, ids in (("full", range(500)), ("shared", shared), ("unshared", other)):
                if not ids:
                    continue
                metrics = r if name == "full" else r[name]["metrics"]
                wins = sum(scores[i] == 1 for i in ids)
                score = sum(scores[i] for i in ids) / len(ids)
                if (metrics["wins"] != wins or metrics["n"] != len(ids) or
                        metrics["success"] != wins/len(ids) or
                        not math.isclose(metrics["score"], score, rel_tol=0, abs_tol=1e-12)):
                    raise ValueError("inconsistent shopping metrics")
                values[name+"_score"] = 100*score
                values[name+"_success"] = 100*wins/len(ids)
            records[seed] = values
        if set(records) != set(seeds):
            raise ValueError("missing seeds")
        arms.append(records)
    extra = {}
    if len(seeds) == 1:
        a, b = left[0]["task_scores"], right[0]["task_scores"]
        extra = dict(scope="single_seed", tasks={
            name: dict(task_pairs((a[i], b[i]) for i in ids),
                       transitions=score_transitions((a[i], b[i]) for i in ids))
            for name, ids in (("full", range(500)), ("shared", shared), ("unshared", other))
            if ids})
    return dict(seeds=seeds, inventory=protocol[0], world=protocol[1], **extra,
                metrics={k: contrast(*[[arm[s][k] for s in seeds] for arm in arms])
                         for k in arms[0][seeds[0]]})


def shop_checkpoints(baseline_dir, trained_dir):
    """Replay the two original sharded policies, then compare audited score vectors."""
    import subprocess
    import sys

    for size, start, source, steps in ((9, 2, trained_dir, (2, 16)), (4, 0, Path("."), (2,))):
        shards = []
        for rank in (start, start + 1):
            path, = baseline_dir.rglob(f"run{rank}/episodes.jsonl")
            shards.append(path.parent)
        out = Path(f"base{size}.json")
        subprocess.run([sys.executable, "-m", "post_step_rl.shop_replay", *shards,
                        "--seed", "42", "--output", out], check=True)
        base = json.loads(out.read_text())
        for step in steps:
            paths = list(source.rglob(f"checked{step}.json")) if size == 9 else [Path("checked.json")]
            if not paths:
                print("missing", size, step, flush=True)
                continue
            path, = paths
            report = shopping([json.loads(path.read_text())], [base], [42])
            Path(f"pair{size}-{step}.json").write_text(json.dumps(report, allow_nan=False))
            full = report["tasks"]["full"]
            print("scores", size, step, base["wins"], base["score"],
                  full["left_only"], full["right_only"], full["both"], flush=True)
            for k, cell in full["transitions"].items():
                print("cell", size, step, k, cell["n"], round(cell["delta"], 5), flush=True)


def exact_mcnemar(left_only, right_only):
    """Two-sided unadjusted exact test of paired binary outcomes at a fixed seed."""
    if any(type(x) is not int or x < 0 for x in (left_only, right_only)):
        raise ValueError("invalid discordant counts")
    n = left_only + right_only
    tail = sum(math.comb(n, i) for i in range(min(left_only, right_only) + 1))
    return min(1., 2 * tail / (1 << n))


def search_pair(control, variant, change):
    """Report actual costs for one intervention on identical ordered training tasks."""
    allowed = {"learning_rate", "floor_invalid", "guard_closed", "task_statistics"}
    gates = ("require_win", "winning_path", "protect_winners")
    allowed.update(gates)
    if change not in allowed:
        raise ValueError("unrecognized intervention")
    base = control[0]["protocol"]
    modified = variant[0]["protocol"]
    if change in gates:
        index = gates.index(change)
        if (base.get("mode") != "batch" or modified.get(change) is not True or
                any(base.get(k) is not True for k in gates[:index]) or
                any(base.get(k) for k in gates[index:])):
            raise ValueError("invalid gate sequence")
    if (change not in modified or modified[change] == base.get(change, False)
            or modified != dict(base, **{change: modified[change]})):
        raise ValueError("expected one intervention")
    seed = base["seed"]
    tasks = list(control[2])
    if (not tasks or len(set(tasks)) != len(tasks) or list(variant[2]) != tasks
            or base["mode"] not in ("batch", "immediate") or base.get("webshop")):
        raise ValueError("incompatible search tasks")
    result = dict(seed=seed, change=change, training={}, pairs={})
    for label, (meta, report, _, evaluations) in zip(("control", "variant"), (control, variant)):
        b = report["totals"]
        if (report["episodes"] != len(tasks) or meta["index"] != len(tasks)
                or b["prompt"] + b["generation"] != meta["tokens"]
                or b["updates"] != meta["version"] or b["groups"] < 1
                or b["interactions"] < b["groups"] or b["replays"] < 0
                or not 0 <= report["solved"] <= len(tasks)):
            raise ValueError("inconsistent training costs")
        result["training"][label] = dict(episodes=len(tasks), solved=report["solved"],
            groups=b["groups"], updates=b["updates"], interactions=b["interactions"],
            replay_steps=b["replays"], simulator_steps=b["interactions"] + b["replays"],
            prompt_tokens=b["prompt"], generated_tokens=b["generation"])
        for split in ("valid_seen", "valid_unseen"):
            r = evaluations[split]
            if (r["split"] != split or r["react"] != base["react"] or
                    r["native_thinking"] != (base["react"] and not base["no_native_thinking"])
                    or not r["shards"] or r["answers_checked"] != r["steps"]):
                raise ValueError("incompatible evaluation")
    for split in ("valid_seen", "valid_unseen"):
        result["pairs"][split] = compare([variant[3][split]], [control[3][split]], [seed])
        counts = result["pairs"][split]["tasks"]
        result["pairs"][split]["mcnemar_p_unadjusted"] = exact_mcnemar(
            counts["left_only"], counts["right_only"])
    return result


def fixed_seed_table(arms, seed=42):
    """Summarize already reconciled training histories and replayed ALFWorld reports."""
    names = ("search", "grpo", "hgpo")
    splits = ("valid_seen", "valid_unseen")
    if set(arms) != set(names):
        raise ValueError("missing comparison arm")
    out = dict(seed=seed, scope="single_seed", training={}, evaluation={}, pairs={})
    protocol = None
    for name in names:
        meta, budget, reports = arms[name]
        p = meta["protocol"]
        key = tuple(p[k] for k in ("seed","model_config","react","no_native_thinking",
                                    "learning_rate","fp32_master")) + (meta["index"],)
        if protocol is None:
            protocol = key
        if key != protocol or p["seed"] != seed or p["mode"] != ("batch" if name=="search" else name):
            raise ValueError("training protocol mismatch")
        b = budget["totals"] if name == "search" else budget
        replay = b["replays"] if name == "search" else 0
        if (budget["episodes"] != meta["index"] or meta["version"] != b["updates"]
                or b["prompt"] + b["generation"] != meta["tokens"] or
                not 0 <= budget["solved"] <= budget["episodes"] or
                min(b["prompt"], b["generation"], b["interactions"]) <= 0 or replay < 0):
            raise ValueError("training accounting mismatch")
        out["training"][name] = dict(episodes=budget["episodes"], solved=budget["solved"],
            updates=b["updates"], interactions=b["interactions"], replay_steps=replay,
            simulator_steps=b["interactions"]+replay, prompt_tokens=b["prompt"],
            generated_tokens=b["generation"])
        out["evaluation"][name] = {}
        for split in splits:
            r = reports[split]
            if (r["split"] != split or r["react"] != p["react"] or
                    r["native_thinking"] != (p["react"] and not p["no_native_thinking"]) or
                    not r["shards"] or r["answers_checked"] != r["steps"] or
                    not 0 <= r["invalid"] <= r["steps"] or not r["n"] <= r["steps"] <= 50*r["n"]):
                raise ValueError("evaluation protocol mismatch")
            out["evaluation"][name][split] = dict(n=r["n"], wins=r["wins"],
                success_pct=100*r["wins"]/r["n"], steps=r["steps"], invalid=r["invalid"],
                invalid_pct=100*r["invalid"]/r["steps"], shards=r["shards"])
    for split in splits:
        out["pairs"][split] = {name:compare([arms["search"][2][split]],
            [arms[name][2][split]], [seed]) for name in names[1:]}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    for arm in ("left", "right"):
        parser.add_argument("--"+arm, nargs="+", type=Path, required=True)
    parser.add_argument("--webshop", action="store_true")
    args = parser.parse_args()
    inputs = [[json.loads(p.read_text()) for p in paths] for paths in (args.left, args.right)]
    print(json.dumps((shopping if args.webshop else compare)(*inputs, args.seeds), allow_nan=False))
