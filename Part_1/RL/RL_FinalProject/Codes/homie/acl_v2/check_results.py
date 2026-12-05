"""Validate the completed run files before printing ACL_SUITE_PASS."""
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from curriculum import CELLS, LEVELS, feedback, motion_rounds

METRICS = {"linear_velocity_error": "m/s", "yaw_rate_error": "rad/s", "height_error": "m",
           "actor_symmetry_loss": "1", "living_time": "s"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(root, methods, total, interval):
    rounds = sorted(set(range(0, total + 1, interval)) | {total})
    reference = None
    reference_probe = None
    motion_reference = None
    summary = []
    for method in methods:
        results = root / method
        curve = read(results / "target_curve.csv")
        history = read(results / "curriculum.csv")
        if [int(r["iteration"]) for r in curve] != rounds or len(history) != len(rounds) * len(CELLS):
            raise ValueError("Missing assessment rows for " + method)
        protocol = [(r["train_interactions"], r["command_sha256"], r["probe_interactions"],
                     r["target_interactions"]) for r in curve]
        if len({r["command_sha256"] for r in curve}) != 1:
            raise ValueError("Target command bank changed between rounds")
        if reference is not None and reference != protocol:
            raise ValueError("Command bank or interaction budget differs across methods")
        reference = protocol
        motion = read(results / "motion_budget.csv")
        expected = sorted(motion_rounds(total, interval))
        if [int(r["iteration"]) for r in motion] != expected:
            raise ValueError("Missing motion diagnostics")
        banks = {(r["command_sha256"], r["upper_noise_sha256"], r["interactions"]) for r in motion}
        if len(banks) != 1 or (motion_reference is not None and banks != motion_reference):
            raise ValueError("Motion diagnostics used different inputs or budgets")
        motion_reference = banks
        for it in expected:
            verify_motion(results / ("motion_%05d" % it))
        previous = None
        previous_steps = 0
        for it, point in zip(rounds, curve):
            rows = [r for r in history if int(r["iteration"]) == it]
            if tuple((r["lower"], float(r["rho"])) for r in rows) != CELLS:
                raise ValueError("Missing or duplicate condition")
            probe = json.loads((results / ("probe_%05d.json" % it)).read_text())
            if (len(probe["rows"]) != len(CELLS) or probe["interactions"] != int(point["probe_interactions"])
                    or int(point["probe_interactions"]) != len(CELLS)*int(point["target_interactions"])):
                raise ValueError("Inconsistent joint probe budget")
            if reference_probe is not None and reference_probe != probe["command_sha256"]:
                raise ValueError("Joint probe command banks differ")
            reference_probe = probe["command_sha256"]
            for source, row in zip(probe["rows"], rows):
                if (source["lower"] != row["lower"] or any(not math.isclose(float(row[k]), v)
                        for k, v in source.items() if k != "lower")):
                    raise ValueError("Joint observations differ from the probe")
            previous, _, expected_p = feedback(method, [float(r["score"]) for r in rows],
                                               [float(r["failure_rate"]) for r in rows], previous)
            steps = int(point["train_interactions"])
            wait_steps = sum(int(r["lower_reset_wait_steps"]) for r in rows[::len(LEVELS)])
            if sum(int(r["env_steps_since_probe"]) for r in rows) + wait_steps != steps - previous_steps:
                raise ValueError("Actual joint-cell occupancy does not cover the PPO interaction budget")
            previous_steps = steps
            if it and sum(int(r["draws_since_probe"]) for r in rows) <= 0:
                raise ValueError("Missing upper-target draws")
            for i, (r, p) in enumerate(zip(rows, expected_p)):
                start = i//len(LEVELS)*len(LEVELS)
                marg = sum(expected_p[start:start+len(LEVELS)])
                if not (math.isclose(float(r["next_probability"]), p)
                        and math.isclose(float(r["next_lower_probability"]), marg)
                        and math.isclose(float(r["next_rho_given_lower"]), p/marg)):
                    raise ValueError("Wrong joint, marginal or conditional probability")
        if not list((results / "training").glob("*/model_%d.pt" % (total - 1))):
            raise FileNotFoundError("Missing final training checkpoint")
        if total == 2000:
            if int(curve[-1]["train_interactions"]) != 409600000:
                raise ValueError("Final G1 training budget differs from archived run")
            summary.append(verify_reference(results, method))
    if summary:
        with (root / "final_comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)


def verify_reference(results, method):
    alignment = json.loads((results / "baseline_alignment.json").read_text())
    path = results / "old_protocol"
    meta = json.loads((path / "protocol.json").read_text())
    checkpoint, = (results / "training").glob("*/model_1999.pt")
    if not (alignment["passed"] and alignment["method"] == method and meta["evaluation_seed"] == 42
            and meta["num_envs"] == 1000 and meta["horizon_s"] == 20 and meta["upper_body_ratio"] == 1
            and meta["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
        raise ValueError("Invalid G1 final evaluation: " + method)
    metrics = read(path / "metrics.csv")
    samples = read(path / "per_environment.csv")
    if (len(metrics) != len(METRICS) or {r["metric"]: r["unit"] for r in metrics} != METRICS
            or [int(r["env_id"]) for r in samples] != list(range(1000))):
        raise ValueError("Missing final metrics or environments")
    row = dict(method=method, training_seed=alignment["train_seed"], evaluation_seed=42,
               updates=2000, training_interactions=409600000)
    for r in metrics:
        key = r["metric"]
        value = float(r["single_checkpoint_mean"])
        mean = math.fsum(float(s[key]) for s in samples) / len(samples)
        if not math.isfinite(value) or not math.isclose(value, mean, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("Per-environment mean mismatch: " + key)
        row[key] = value
    return row


def verify_motion(path):
    meta = json.loads((path / "protocol.json").read_text())
    n = meta["events"]
    if n != meta["envs"] * meta["segments"] or n < 1:
        raise ValueError("Wrong number of motion events")
    for name, expected_rows in (("events", n), ("upper_joints", n*15), ("lower_torques", n*12)):
        with gzip.open(path / (name + ".csv.gz"), "rt") as f:
            if sum(1 for _ in f) != expected_rows + 1:
                raise ValueError("Incomplete motion table: " + name)
    if len(read(path / "reversals.csv")) != 5*15:
        raise ValueError("Missing reversal counts")
    eligible = sum(int(r["n"]) for r in read(path / "difficulty_bins.csv"))
    if not 0 <= eligible <= n or eligible != meta["eligible_binned_events"]:
        raise ValueError("Inconsistent difficulty-bin sample counts")
    bins = read(path / "difficulty_bins_1s.csv")
    eligible_1s = sum(int(r["n"]) for r in bins)
    if (not 0 <= eligible_1s <= n or eligible_1s != meta["eligible_binned_events_1s"]
            or not math.isclose(meta["response_steps"] * meta["control_dt"], 1, abs_tol=1e-6)
            or any(not 0 < float(r["mean_observed_s"]) <= 1.000001 or
                   not 0 <= float(r["failure_rate"]) <= 1 for r in bins)):
        raise ValueError("Invalid one-second response statistics")
    for name in ("tracking_error_1s.png", "failure_rate_1s.png"):
        with (path / name).open("rb") as plot:
            if plot.read(8) != bytes.fromhex("89504e470d0a1a0a"):
                raise ValueError("Missing or corrupt heatmap: " + name)
    if len(list(path.glob("trace_*.npz"))) != meta["segments"]:
        raise ValueError("Missing physics trace")


if __name__ == "__main__":
    if sys.argv[1] == "motion":
        verify_motion(Path(sys.argv[2]))
    else:
        verify(Path(sys.argv[1]), sys.argv[4:], int(sys.argv[2]), int(sys.argv[3]))
