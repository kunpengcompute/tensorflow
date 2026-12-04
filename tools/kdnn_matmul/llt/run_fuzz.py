#!/usr/bin/env python3
"""Run FP32 MatMul fuzz tests — randomized shape/dtype/transpose combinations."""
import argparse
import json
import os
import random
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
PROFILES = {
    "off_t1": (0, 1, False, None),
    "on_t1": (1, 1, False, None),
    "on_t4": (1, 4, False, None),
    "neon_off_t4": (0, 4, True, None),
    "neon_on_t4": (1, 4, True, None),
    "quota_t4": (1, 4, False, "1"),
}

# Adapter log markers asserted per profile; keep in sync with
# third_party/KDNN/kdnn_weights_cache.h (all VLOG(1)) and llt/README.md.
PACK_LOG = "KDNN prepacked weights for op"
REUSE_LOG = "KDNN reused prepacked weights for op"
QUOTA_LOG = "KDNN prepack skipped"

DATA_PATTERNS = ["random", "zeros", "ones", "scaled", "alternating", "identity"]
DATA_WEIGHTS = [60, 10, 10, 8, 6, 6]

ERROR_BOUND_MAP = {
    "zeros": "absrel",
    "ones": "absrel",
    "identity": "absrel",
    "alternating": "absrel",
    "random": "gemm-roundoff",
    "scaled": "gemm-roundoff",
}

FIXED_SHAPES_2D = [
    (1, 1, 1),
    (1, 33, 35),
    (17, 33, 1),
    (17, 1, 35),
    (17, 33, 35),
    (16, 32, 64),
    (31, 257, 65),
    (129, 7, 5),
    (256, 256, 256),
    (512, 3, 512),
    (2, 4096, 3),
    (2, 17, 257),
]

FIXED_SHAPES_BATCH = [
    ([2], [], 17, 33, 35),
    ([2, 1], [1, 3], 17, 33, 35),
    ([2, 2, 2], [2, 2, 2], 17, 33, 35),
    ([3], [3], 17, 33, 35),
    ([4, 1], [1, 1], 17, 33, 35),
]

POST_OPS_CHOICES = ["", "", "", "", "bias", "bias_relu"]

BOOL_FLAGS = [
    (False, False), (False, True), (True, False), (True, True),
]


def random_2d(max_dim=512, rng=None):
    rng = rng or random
    m = rng.randint(1, max_dim)
    k = rng.randint(1, max_dim)
    n = rng.randint(1, max_dim)
    return m, k, n


def random_batch(max_dim=512, rng=None):
    rng = rng or random
    rank = rng.choices([3, 4, 5], weights=[15, 4, 1], k=1)[0]
    batch_a = [rng.randint(1, 4) for _ in range(rank - 2)]
    batch_b = []
    for d in batch_a:
        batch_b.append(rng.choice([1, d]))
    m = rng.randint(1, max_dim)
    k = rng.randint(1, max_dim)
    n = rng.randint(1, max_dim)
    return batch_a, batch_b, m, k, n


def build_cli(m, k, n, trans_a, trans_b, data, post_ops=None,
              batch_a=None, batch_b=None, seed=None):
    if batch_a is not None and batch_b is not None:
        a_dims = batch_a + [m, k]
        if batch_b:
            b_dims = batch_b + [k, n]
        else:
            b_dims = [k, n]
        a_shape = "x".join(str(d) for d in a_dims)
        b_shape = "x".join(str(d) for d in b_dims)
    else:
        a_shape = f"{m}x{k}"
        b_shape = f"{k}x{n}"

    args = ["--a_shape=" + a_shape, "--b_shape=" + b_shape,
            "--mode=check"]
    if trans_a:
        args.append("--trans_a=1")
    if trans_b:
        args.append("--trans_b=1")

    error_bound = ERROR_BOUND_MAP.get(data, "gemm-roundoff")
    args.append("--error_bound=" + error_bound)

    if data != "random":
        args.append("--data=" + data)

    if error_bound == "absrel":
        args.append("--atol=0")
        args.append("--rtol=0")

    if post_ops:
        args.append("--post_ops=" + post_ops)
    if seed is not None:
        args.append("--seed=" + str(seed))
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path,
                        default=ROOT.parents[2] / "bazel-bin/tools/kdnn_matmul/kdnn_matmul_bench")
    parser.add_argument("--output", type=Path,
                        help="New directory; existing directories are never overwritten")
    parser.add_argument("--num_cases", type=int, default=20,
                        help="Random cases per profile")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--profiles", default=",".join(PROFILES),
                        help="Comma-separated profile names")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--ignore-exit-code", action="store_true",
                        help="Ignore non-zero exit code; pass if contains markers present (for ASan false positives)")
    args = parser.parse_args()

    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"Build the binary first: {binary}")

    profiles = args.profiles.split(",")
    if any(p not in PROFILES for p in profiles) or len(set(profiles)) != len(profiles):
        parser.error("Unknown or repeated profile")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.num_cases < 1:
        parser.error("num_cases must be positive")

    output = args.output.resolve() if args.output else Path(
        tempfile.mkdtemp(prefix="kdnn_matmul_fuzz_"))
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
    print(f"logs={output}", flush=True)

    base_seed = args.seed if args.seed is not None else random.randint(0, 2 ** 31 - 1)
    print(f"seed={base_seed}", flush=True)

    results = []
    base_env = os.environ.copy()
    for key in ("KDNN_FORCE_NEON", "TF_KDNN_BLOCKING_LAYOUT",
                "TF_KDNN_MAX_PREPACK_BYTES", "TF_KDNN_FORCE_SVE"):
        base_env.pop(key, None)
    base_env["TF_ENABLE_ONEDNN_OPTS"] = "0"
    base_env["TF_CPP_MIN_LOG_LEVEL"] = "0"
    # See run_llt.py: VLOG needs TF_CPP_VMODULE, not TF_CPP_MIN_LOG_LEVEL.
    base_env["TF_CPP_VMODULE"] = "kdnn_weights_cache=1"

    def invoke(name, options, env, expected=0, contains=(), forbid=()):
        command = [str(binary), *options]
        log = output / f"{name}.log"
        try:
            result = subprocess.run(command, env=env,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT,
                                    text=True, timeout=args.timeout)
            text, code = result.stdout, result.returncode
        except subprocess.TimeoutExpired as exc:
            text = str(exc)
            code = "timeout"
        log.write_text(text)
        matched = not any(marker in text for marker in forbid)
        if args.ignore_exit_code:
            ok = matched and all(marker in text for marker in contains)
        else:
            ok = (code == expected and matched
                  and all(marker in text for marker in contains))
        results.append({"name": name, "passed": ok, "returncode": code,
                        "command": command, "log": str(log)})
        print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)
        return text

    for pi, profile in enumerate(profiles):
        prepack, threads, neon, quota = PROFILES[profile]
        env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT=str(prepack))
        if neon:
            env["KDNN_FORCE_NEON"] = "1"
        if quota is not None:
            env["TF_KDNN_MAX_PREPACK_BYTES"] = quota

        rng = random.Random(base_seed + pi * 100000)

        for ci in range(args.num_cases):
            rank_type = rng.choices(["2d", "batch"], weights=[80, 20], k=1)[0]
            trans_a, trans_b = rng.choice(BOOL_FLAGS)
            post_ops = rng.choice(POST_OPS_CHOICES)
            if post_ops:
                data = "random"
            else:
                data = rng.choices(DATA_PATTERNS, weights=DATA_WEIGHTS, k=1)[0]
            seed_val = rng.randint(0, 1000000)

            if rank_type == "2d":
                m_val, k_val, n_val = random_2d(512, rng)
                cli = build_cli(m_val, k_val, n_val, trans_a, trans_b, data,
                                post_ops=post_ops, seed=seed_val)
            else:
                batch_a, batch_b, m_val, k_val, n_val = random_batch(512, rng)
                cli = build_cli(m_val, k_val, n_val, trans_a, trans_b, data,
                                batch_a=batch_a,
                                batch_b=batch_b, seed=seed_val)

            invoke(f"{profile}_rand_{ci:04d}", cli, env,
                   contains=("check=PASS",))

        # A packed RHS is a const in the graph, so the lifecycle cases (which
        # swap B for a fresh placeholder) cannot run: the suite skips them and
        # reports 26 instead of 28.
        if prepack:
            invoke(f"{profile}_entry_lifecycle",
                   ["--suite=regression", f"--threads={threads}"], env,
                   contains=("suite=PASS cases=26",))
        else:
            invoke(f"{profile}_entry_lifecycle",
                   ["--suite=regression", f"--threads={threads}"], env,
                   contains=("suite=PASS cases=28", "lifecycle=PASS"))

        for cases in sorted(ROOT.glob("*.cases")):
            count = sum(bool(line.split("#", 1)[0].strip()) for line in cases.read_text().splitlines())
            invoke(f"{profile}_{cases.stem}", [f"--cases={cases}", "--mode=check", f"--threads={threads}"], env,
                   contains=(f"cases_summary total={count} passed={count} failed=0",))

        for (m_val, k_val, n_val) in FIXED_SHAPES_2D:
            trans_a, trans_b = rng.choice(BOOL_FLAGS)
            post_ops = rng.choice(POST_OPS_CHOICES)
            if post_ops:
                data = "random"
            else:
                data = rng.choices(DATA_PATTERNS, weights=DATA_WEIGHTS, k=1)[0]
            seed_val = rng.randint(0, 1000000)
            cli = build_cli(m_val, k_val, n_val, trans_a, trans_b, data,
                            post_ops=post_ops, seed=seed_val)
            name = f"{profile}_fixed_2d_{m_val}x{k_val}x{n_val}"
            invoke(name, cli, env, contains=("check=PASS",))

        if neon:
            continue

        for (b_a, b_b, m_val, k_val, n_val) in FIXED_SHAPES_BATCH:
            trans_a, trans_b = rng.choice(BOOL_FLAGS)
            data = rng.choices(DATA_PATTERNS, weights=DATA_WEIGHTS, k=1)[0]
            seed_val = rng.randint(0, 1000000)
            cli = build_cli(m_val, k_val, n_val, trans_a, trans_b, data,
                            batch_a=b_a,
                            batch_b=b_b, seed=seed_val)
            a_dims_str = "x".join(str(d) for d in b_a + [m_val, k_val])
            name = f"{profile}_fixed_batch_{a_dims_str}"
            invoke(name, cli, env, contains=("check=PASS",))

    # Verify KDNN_NUM_THREADS env var override path.
    env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT="1", KDNN_NUM_THREADS="1")
    invoke("num_threads_override",
           ["--a_shape=16x33", "--b_shape=33x35", "--mode=check"],
           env, contains=("check=PASS", PACK_LOG, REUSE_LOG))

    env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT="1", KDNN_FORCE_NEON="1",
               TF_KDNN_MAX_PREPACK_BYTES="1")
    invoke("max_prepack_bytes_quota_fallback",
           ["--a_shape=16x33", "--b_shape=33x33", "--mode=check"],
           env, contains=("check=PASS", QUOTA_LOG), forbid=(PACK_LOG,))

    failed = sum(not r["passed"] for r in results)
    report = {"binary": str(binary), "seed": base_seed,
              "num_cases_per_profile": args.num_cases,
              "profiles": profiles, "total": len(results),
              "failed": failed, "results": results}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"LLT fuzz total={len(results)} passed={len(results)-failed} failed={failed} logs={output}")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
