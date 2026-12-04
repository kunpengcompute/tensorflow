#!/usr/bin/env python3
"""Run FP32 MatMul LLT cases, negative checks, and prepack profiles."""
import argparse
import json
import os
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

# An expected failure must have BOTH exit=1 and the intended diagnostic.
# Signals, exceptions in TF, unrelated parser failures, and timeout do not pass.
NEGATIVE = [
    (["--a_shape=17x33", "--b_shape=32x35"], "Contracting dimensions differ"),
    (["--a_shape=2x17x33", "--b_shape=3x33x35"], "Incompatible batch broadcasting"),
    (["--a_shape=0x17x33", "--b_shape=2x33x35"], "Incompatible batch broadcasting"),
    (["--a_shape=1x1x1x1x17x33"], "Both input ranks must be 2..5"),
    (["--b_shape=1x1x1x1x33x35"], "Both input ranks must be 2..5"),
    (["--a_shape=33"], "Both input ranks must be 2..5"),
    (["--a_shape=-1x33"], "Negative dimension"),
    (["--a_shape=17,33"], "Invalid integer"),
    (["--a_shape=17x33x"], "ERROR:"),
    (["--a_shape=2x9223372036854775807", "--b_shape=9223372036854775807x2"], "Shape overflow"),
    (["--a_shape=268435457x1", "--b_shape=1x1"], "Output exceeds 1 GiB"),
    (["--threads=0"], "threads and iters must be positive"),
    (["--iters=0"], "threads and iters must be positive"),
    (["--warmup=-1"], "Integer option outside"),
    (["--trans_b=yes"], "Invalid boolean"),
    (["--rtol=nan"], "Invalid tolerance"),
    (["--atol=inf"], "Invalid tolerance"),
    (["--atol=-1"], "Invalid tolerance"),
    (["--error_bound=unknown"], "Invalid error_bound"),
    (["--data=unknown"], "Invalid data pattern"),
    (["--mode=unknown"], "Invalid mode"),
    (["--post_ops=relu"], "Invalid post_ops"),
    (["--a_shape=2x17x33", "--b_shape=33x35", "--post_ops=bias"], "Fused MatMul only supports rank 2"),
    (["--unknown=1"], "Unknown option"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT.parents[2] / "bazel-bin/tools/kdnn_matmul/kdnn_matmul_bench")
    parser.add_argument("--output", type=Path, help="New directory; existing directories are never overwritten")
    parser.add_argument("--profiles", default=",".join(PROFILES), help="Comma-separated profile names")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"Build the binary first: {binary}")
    profiles = args.profiles.split(",")
    if any(p not in PROFILES for p in profiles) or len(set(profiles)) != len(profiles):
        parser.error("Unknown or repeated profile")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="kdnn_matmul_llt_"))
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
    print(f"logs={output}", flush=True)
    results = []
    base_env = os.environ.copy()
    for key in ("KDNN_FORCE_NEON", "TF_KDNN_BLOCKING_LAYOUT", "TF_KDNN_MAX_PREPACK_BYTES", "TF_KDNN_FORCE_SVE"):
        base_env.pop(key, None)
    base_env["TF_ENABLE_ONEDNN_OPTS"] = "0"
    base_env["TF_CPP_MIN_LOG_LEVEL"] = "0"
    # VLOG is not governed by TF_CPP_MIN_LOG_LEVEL; enable exactly the adapter
    # cache module so the pack/reuse/quota assertions below have output to match
    # (tensorflow/core/platform/default/logging.cc).
    base_env["TF_CPP_VMODULE"] = "kdnn_weights_cache=1"

    def invoke(name, options, env, expected=0, contains=(), forbid=()):
        command = [str(binary), *options]
        log = output / f"{name}.log"
        try:
            result = subprocess.run(command, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=args.timeout)
            text, code = result.stdout, result.returncode
        except subprocess.TimeoutExpired as exc:
            text = str(exc)
            code = "timeout"
        log.write_text(text)
        ok = (code == expected and all(marker in text for marker in contains)
              and not any(marker in text for marker in forbid))
        results.append({"name": name, "passed": ok, "returncode": code,
                        "command": command, "log": str(log)})
        print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)
        return text

    for profile in profiles:
        prepack, threads, neon, quota = PROFILES[profile]
        env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT=str(prepack))
        if neon:
            env["KDNN_FORCE_NEON"] = "1"
        if quota is not None:
            env["TF_KDNN_MAX_PREPACK_BYTES"] = quota
        for cases in sorted(ROOT.glob("*.cases")):
            count = sum(bool(line.split("#", 1)[0].strip()) for line in cases.read_text().splitlines())
            invoke(f"{profile}_{cases.stem}", [f"--cases={cases}", "--mode=check", f"--threads={threads}"], env,
                   contains=(f"cases_summary total={count} passed={count} failed=0",))
        required = (["suite=PASS cases=26"] if prepack
                    else ["suite=PASS cases=28", "lifecycle=PASS"])
        # Profile-level hit evidence: every suite case runs in check mode, which
        # issues the op twice, so a prepack profile must show one pack and one
        # reuse; a switched-off profile must show neither; the quota profile must
        # show the rejection and no pack at all.
        if quota is not None:
            required += [QUOTA_LOG]
            forbidden = [PACK_LOG, REUSE_LOG]
        elif prepack:
            required += [PACK_LOG, REUSE_LOG]
            forbidden = []
        else:
            forbidden = [PACK_LOG, REUSE_LOG]
        invoke(f"{profile}_entry_lifecycle", ["--suite=regression", f"--threads={threads}"],
               env, contains=required, forbid=forbidden)

    # Verify KDNN_NUM_THREADS env var override path.
    env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT="1", KDNN_NUM_THREADS="1")
    invoke("num_threads_override",
           ["--a_shape=16x33", "--b_shape=33x35", "--mode=check"],
           env, contains=("check=PASS",))

    env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT="0")
    for i, (options, diagnostic) in enumerate(NEGATIVE, 1):
        invoke(f"negative_{i:02d}", [*options, "--mode=check"] if not any(x.startswith("--mode=") for x in options) else options,
               env, expected=1, contains=(diagnostic,))

    empty = output / "empty.txt"
    empty.write_text("# comments only\n\n")
    invoke("empty_cases", [f"--cases={empty}"], env, 1, ("contains no cases",))
    invoke("missing_cases", [f"--cases={output / 'missing.txt'}"], env, 1, ("Cannot open cases file",))
    invoke("conflicting_modes", [f"--cases={empty}", "--suite=regression"], env, 1, ("mutually exclusive",))
    mixed = output / "mixed.txt"
    mixed.write_text("# CRLF, failures and option isolation\r\n"
                     "--a_shape=2x3 --b_shape=4x2\r\n"
                     "--a_shape=2x3 --b_shape=3x2 --trans_b=1 --threads=2 # override\r\n"
                     "--a_shape=2x3 --b_shape=3x2\r\n"
                     "--cases=nested.txt\r\n"
                     "--a_shape=2x3 --b_shape=3x2\r\n")
    invoke("batch_continue_isolation", [f"--cases={mixed}", "--mode=check"], env, 1,
           ("cases_summary total=5 passed=3 failed=2", "trans_b=0 threads=1", "line=6 status=PASS"))
    strict = ["--a_shape=17x33", "--b_shape=33x35", "--atol=0", "--rtol=0", "--mode=check"]
    invoke("strict_absrel_detects_rounding", [*strict, "--error_bound=absrel"], env, 1, ("check=FAIL", "mismatch",))
    invoke("roundoff_accepts_rounding", strict, env, contains=("check=PASS", "roundoff_accepted batch=",))
    invoke("perf_smoke", ["--a_shape=2x17x33", "--b_shape=33x35", "--mode=all", "--warmup=1", "--iters=3"],
           env, contains=("check=PASS", "mean_us=", "p99_us="))
    env = dict(base_env, TF_KDNN_BLOCKING_LAYOUT="1", KDNN_FORCE_NEON="1",
               TF_KDNN_MAX_PREPACK_BYTES="1")
    invoke("max_prepack_bytes_quota_fallback",
           ["--a_shape=16x33", "--b_shape=33x33", "--mode=check"],
           env, contains=("check=PASS", QUOTA_LOG), forbid=(PACK_LOG,))
    failed = sum(not r["passed"] for r in results)
    report = {"binary": str(binary), "profiles": profiles, "total": len(results), "failed": failed, "results": results}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"LLT total={len(results)} passed={len(results)-failed} failed={failed} logs={output}")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
