#!/usr/bin/env python3
"""generate_dense_hybrid_config.py — dense/hybrid quant config, unsloth-style
role skeleton + per-layer imatrix modulation.

The successor of scripts/generate_dense_config.py for dense/hybrid models.
generate_dense_config.py rides a single quality continuum over an ordinal
importance rank — equal rank steps are NOT equal KL steps (measured spread
15.3x, benchmark_results/qwen38_27b/SENSITIVITY.md) — and its role×zone
zoning averages away the imatrix peaks inside "mid". This generator replaces
both with the construction agreed for v1 (steps 0, 1, 2, 4, 5; step 3 —
sensitivity-sweep exchange rates — is explicitly out of scope, so skeleton /
modulation conflicts resolve IN FAVOR OF THE SKELETON):

  Step 0  Crossover gate. The flat per-role skeleton recipe for the tier is
          size-estimated first (total_bits()); if it lands above
          --crossover-gb (default 15.2 — the measured qwen38_27b crossover),
          per-layer modulation is SKIPPED and the flat skeleton is emitted:
          above the crossover, differentiated allocation measuredly loses to
          flat (-14.0% at Balanced).
  Step 1  Role skeleton: static, model-independent role priors taken from the
          unsloth UD allocations (Qwen3.5-4B headers) and the measured mini
          arm: ffn_down +1 rung over ffn_gate/ffn_up, attn_v +1 over the base
          attention group, ssm_out +1, output floored at Q5_K (Q6_K on deep
          tiers), ssm_small pinned at the ladder cap, token_embd tier-pinned
          (TIER_TOKEN_EMBD) unless the head is tied (no output.weight in the
          inventory) — then token_embd inherits the output floor instead of
          the deep-tier demotion. Unsloth drops token_embd to Q5_K only on
          untied models.
  Step 2  Per-layer imatrix modulation: for every imatrix-covered layer-scoped
          role the layers are ranked by their OWN imatrix mu and the top
          ceil(--boost-frac * N) layers get +1 rung over the skeleton. No
          demotion anywhere — modulation is purely additive.
  Step 4  Convexity invariants (mini-v2 lesson, 6.1σ): TIER_CAP kept (Q8_0
          only on tiers 1–2); the exchange ban is asserted — no group is ever
          demoted below its skeleton rung, and no group is pushed below Q3_K
          unless the skeleton put it there. Top-K cannot exchange by design;
          the assert exists so a future redistribution step cannot silently
          reintroduce the failure.
  Step 5  Optional KLD gate (--verify): after quantizing, run
          llama-perplexity --kl-divergence --kl-divergence-base against the
          reference logits and compare the optimized quant's KL against the
          flat curve at the same size (interpolated from the measured
          SENSITIVITY.md points, a TSV curve, an explicit --flat-kl, or a
          --flat control GGUF run). If the optimized quant is worse than flat
          at the same size → warning + flat-config suggestion. The gate is
          advisory: it never blocks.

Usage:
    ./scripts/generate_dense_hybrid_config.py --model model.gguf \
        --imatrix imatrix.gguf --tier tier13
    ./scripts/generate_dense_hybrid_config.py --inventory models/qwen38_27b_tensors.json \
        --imatrix imatrix.gguf --tier tier14 --dry-run
    ./scripts/generate_dense_hybrid_config.py --verify --optimized out.gguf \
        --reference-logits ref.bin --data calib.txt --flat-curve SENSITIVITY.md

The tier-continuum path of generate_dense_config.py is untouched (it is the
A/B control); its primitives are imported, not forked: read_imatrix,
classify/group_importance, total_bits, TIER_TOKEN_EMBD, TIER_CAP,
SAFE_LADDER, COVERED_LADDER.

Output is directly consumable by:
    ./scripts/quantize.py --config <out.txt> model.gguf out.gguf
    ./scripts/estimate_size.py --config <out.txt> model.gguf
"""

import argparse
import math
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from estimate_size import BPW, ALWAYS_F32  # noqa: E402
import generate_dense_config as gdc  # noqa: E402

# Primitives reused from the tier allocator (imported, not forked).
read_imatrix = gdc.read_imatrix
classify = gdc.classify
total_bits = gdc.total_bits
TIER_TOKEN_EMBD = gdc.TIER_TOKEN_EMBD
TIER_CAP = gdc.TIER_CAP
tier_quality_floor = gdc.tier_quality_floor
SAFE_LADDER = gdc.SAFE_LADDER
COVERED_LADDER = gdc.COVERED_LADDER
LADDER = gdc.LADDER


# ── Step 1: static role priors (unsloth-derived, model-independent) ─────────

# Positive rung bonuses over the tier-continuum base rung of the peer role.
# ffn_down is measured dearer than ffn_gate (0.00920 vs 0.00596 ΔKL/GB) and
# ffn_up (0.00806) — the old allocator only had a never-below convention for
# it; unsloth gives it +1–2 rungs outright. attn_v rides the base attention
# group (fullattn q/k/output) one rung up; ssm_out (linear-attn output
# projection, 0.01474 ΔKL/GB) likewise +1 over its own continuum rung.
ROLE_PRIOR_STEPS = {
    "ffn_down": ("ffn_gate", "ffn_up"),   # +1 over max of these peers
    "attn_v": ("fullattn",),              # +1 over the base attention group
    "linattn_out": ("linattn_out",),      # +1 over its own continuum rung
}

# Tiny per-layer tensors pinned at the ladder cap (Q8_0 on tiers 1–2, Q6_K
# elsewhere — TIER_CAP is kept, step 4). Their byte cost is negligible
# (ssm_alpha/beta ≈ 0.24M params/layer) but their function is not: unsloth
# pins the SSM gate parameters high. ssm_conv1d/ssm_dt.bias are already
# protected by ALWAYS_F32/F32_FLOOR (asserted in check_small_tensors()).
PINNED_CAP_ROLES = {"ssm_small"}

# output.weight: the dearest group on the measured curve (0.03526 ΔKL/GB,
# 15.3× token_embd). The tier allocator floors it at Q3_K; unsloth's mini
# allocation and the UD headers both sit higher. Floor raised to Q5_K, with a
# Q6_K target on the deep tiers (tier10–15, where the mini arm lives).
HYBRID_GROUP_FLOORS = {"output": "Q5_K"}
OUTPUT_DEEP_TIERS = {f"tier{t}" for t in range(10, 16)}
OUTPUT_DEEP_FLOOR = "Q6_K"

DEFAULT_CROSSOVER_GB = 15.2  # measured on qwen38_27b; CLI-overridable
DEFAULT_BOOST_FRAC = 0.25


# ── Grouping: (role, layer) granularity ──────────────────────────────────────

def build_layer_groups(tensors, layers, mtp_blocks):
    """Split quantizable tensors into per-layer role groups.

    Returns (groups, mtp_names, unclassified) where groups maps
    (role,) for global roles (token_embd, output) or (role, blk) for
    layer-scoped roles -> [(name, numel), ...].
    """
    groups = {}
    mtp_names = []
    unclassified = []
    for name, numel, stays in tensors:
        if stays or numel < gdc.F32_FLOOR:
            continue
        if any(p.fullmatch(name) for p in ALWAYS_F32):
            continue
        role, blk = classify(name, mtp_blocks)
        if role is None:
            unclassified.append(name)
            continue
        if role == "mtp":
            mtp_names.append(name)
            continue
        key = (role,) if blk is None else (role, blk)
        groups.setdefault(key, []).append((name, numel))
    return groups, mtp_names, unclassified


def role_aggregates(layer_groups):
    """Collapse (role, blk) groups into role-level groups for the skeleton.

    Returns {role: [(name, numel), ...]} — global roles pass through.
    """
    roles = {}
    for key, members in layer_groups.items():
        roles.setdefault(key[0], []).extend(members)
    return roles


def check_small_tensors(tensors):
    """Step-1 sanity: tiny SSM control tensors must not be quantized.

    ssm_conv1d/ssm_dt.bias are F32-protected (ALWAYS_F32 / below F32_FLOOR);
    warn if an inventory ever ships them quantizable. ssm_alpha/ssm_beta ARE
    quantized (too large for the F32 floor) — the skeleton pins them at the
    ladder cap instead.
    """
    protected = (re.compile(r"blk\.\d+\.ssm_conv1d\.(weight|bias)$"),
                 re.compile(r"blk\.\d+\.ssm_dt\.bias$"))
    problems = []
    for name, numel, stays in tensors:
        if any(rx.fullmatch(name) for rx in protected) and not stays \
                and numel >= gdc.F32_FLOOR \
                and not any(p.fullmatch(name) for p in ALWAYS_F32):
            problems.append(name)
    for name in problems:
        print(f"warning: {name} is not F32-protected and would be quantized; "
              f"add it to estimate_size.ALWAYS_F32", file=sys.stderr)
    return problems


def has_output_head(tensors):
    """False when the model has no output.weight — lm_head is tied into
    token_embd and token_embd must inherit the output floor."""
    return any(name == "output.weight" for name, _, _ in tensors)


# ── Step 1: skeleton allocation ──────────────────────────────────────────────

def bin_rung(pos, ladder):
    """Continuum position in [0..100] -> ladder rung (same binning as gdc)."""
    return min(int(pos * len(ladder) / 100.0), len(ladder) - 1)


def allocate_skeleton(role_groups, role_importance, cap_q, tier_floor, tier,
                      tied_head):
    """Step 1: flat per-role skeleton — continuum over roles + unsloth priors.

    The imatrix-covered roles are ranked by numel-weighted role importance
    (ascending mu) and stretched onto the tier continuum [tier_floor..100],
    binned into the role's ladder (COVERED_LADDER truncated at cap_q for
    covered roles, SAFE_LADDER for no-coverage ones — same ladder discipline
    as gdc.build_ladders). The static role priors are then applied ON TOP as
    positive rung adjustments, clamped to the ladder cap and the explicit
    HYBRID_GROUP_FLOORS entries:

      * ffn_down    = max(self, ffn_gate, ffn_up) + 1
      * attn_v      = max(self, fullattn + 1)
      * linattn_out = self + 1
      * output      >= Q5_K (>= Q6_K on deep tiers tier10–15)
      * ssm_small   = pinned at the ladder cap
      * token_embd  = TIER_TOKEN_EMBD; a tied head (no output.weight in the
        tensor set) -> at least the output floor instead of the deep-tier
        demotion (exempt from the cap, as in the tier allocator).

    Returns (levels, ladders) with levels keyed by role.
    """
    ladders = {}
    for role, members in role_groups.items():
        covered = role in role_importance
        ladder = COVERED_LADDER if covered else SAFE_LADDER
        cap_idx = ladder.index(cap_q) if cap_q in ladder else len(ladder) - 1
        ladders[role] = ladder[:cap_idx + 1]

    covered_roles = sorted((r for r in role_groups if r in role_importance),
                           key=lambda r: role_importance[r])
    n = len(covered_roles)
    base = {}
    for i, role in enumerate(covered_roles):
        pos = (100.0 if n == 1
               else tier_floor + (100.0 - tier_floor) * i / (n - 1))
        base[role] = bin_rung(pos, ladders[role])
    # No-coverage roles park at the Q3_K default floor, like gdc.
    for role in role_groups:
        if role not in base:
            base[role] = (ladders[role].index("Q3_K")
                          if "Q3_K" in ladders[role] else 0)

    def clamp(role, rung):
        ladder = ladders[role]
        hi = len(ladder) - 1
        # Only explicit HYBRID_GROUP_FLOORS entries clamp the continuum;
        # the Q3_K default is a no-coverage constraint — covered roles may
        # bin into the deep rungs on tier13+ (same semantics as gdc).
        floor_q = HYBRID_GROUP_FLOORS.get(role) if role in role_importance \
            else None
        lo = ladder.index(floor_q) if floor_q and floor_q in ladder else 0
        return min(max(rung, lo), hi)

    levels = {role: clamp(role, base[role]) for role in role_groups}

    # Priors: positive adjustments only — never a demotion.
    for role, peers in ROLE_PRIOR_STEPS.items():
        if role not in levels:
            continue
        peer_rungs = [levels[p] for p in peers if p in levels]
        if peer_rungs:
            levels[role] = clamp(role, max(levels[role], max(peer_rungs) + 1))

    # output floor: Q5_K everywhere, Q6_K on deep tiers (mini arm: output Q6_K).
    if "output" in levels and tier in OUTPUT_DEEP_TIERS:
        out_floor = OUTPUT_DEEP_FLOOR
        if out_floor in ladders["output"]:
            levels["output"] = max(levels["output"],
                                   ladders["output"].index(out_floor))

    # ssm_small pinned at the (cap-truncated) ladder top.
    for role in PINNED_CAP_ROLES:
        if role in levels:
            levels[role] = len(ladders[role]) - 1

    # token_embd: tier pin on the full (uncapped) SAFE_LADDER; a tied head
    # (no output.weight — lm_head folded into the embedding) inherits the
    # output floor instead of the deep-tier demotion. Unsloth drops
    # token_embd low only when the head is separate, never when tied.
    if "token_embd" in levels:
        ladders["token_embd"] = list(SAFE_LADDER)
        pin = SAFE_LADDER.index(TIER_TOKEN_EMBD[tier])
        if tied_head:
            floor_q = OUTPUT_DEEP_FLOOR if tier in OUTPUT_DEEP_TIERS \
                else HYBRID_GROUP_FLOORS["output"]
            pin = max(pin, SAFE_LADDER.index(floor_q))
        levels["token_embd"] = pin

    return levels, ladders


# ── Step 2: per-layer imatrix modulation ─────────────────────────────────────

def topk_layers(layer_importance, role, boost_frac):
    """Layer indices of *role* earning the +1 boost: top ceil(frac·N) by mu.

    Layers without imatrix coverage have no position and are never boosted.
    """
    covered = sorted(((key[1], mu) for key, mu in layer_importance.items()
                      if len(key) == 2 and key[0] == role and mu is not None),
                     key=lambda t: (-t[1], t[0]))
    k = math.ceil(boost_frac * len(covered))
    return {blk for blk, _ in covered[:k]}


def modulate(layer_groups, layer_importance, skel_levels, skel_ladders,
             boost_frac):
    """Step 2: top-K per-layer boosts over the skeleton, additive only.

    For every layer-scoped role with per-layer imatrix coverage, the top
    ceil(boost_frac · N) layers by their own mu get +1 rung over the skeleton
    (clamped to the role ladder — the cap is enforced). Adjacent layers of
    one role can then differ by at most one rung — the top-K construction
    guarantees it. ffn_down keeps its per-layer never-below-peers convention
    AFTER boosting. Conflicts resolve in favor of the skeleton: modulation
    only adds.

    Returns (levels, ladders, boosted) — levels keyed like layer_groups,
    boosted = {role: sorted blk list} for reporting.
    """
    levels = {}
    ladders = dict(skel_ladders)
    boosted = {}

    for key, members in layer_groups.items():
        role = key[0]
        ladder = ladders[role]
        rung = skel_levels[role]
        if len(key) == 2 and role not in PINNED_CAP_ROLES \
                and key in layer_importance:
            tops = topk_layers(layer_importance, role, boost_frac)
            if key[1] in tops:
                rung = min(rung + 1, len(ladder) - 1)
                boosted.setdefault(role, []).append(key[1])
        levels[key] = rung

    # Per-layer FFN convention survives modulation:
    # ffn_down >= ffn_gate/ffn_up of the same layer.
    for key in list(levels):
        if key[0] != "ffn_down" or len(key) < 2:
            continue
        peers = [levels.get((p, key[1])) for p in ("ffn_gate", "ffn_up")]
        need = max((p for p in peers if p is not None), default=0)
        levels[key] = min(max(levels[key], need),
                          len(ladders["ffn_down"]) - 1)

    for role in boosted:
        boosted[role].sort()
    return levels, ladders, boosted


# ── Step 4: convexity invariants ─────────────────────────────────────────────

def assert_no_exchanges(skel_levels, final_levels, ladders):
    """Mini-v2 guard: no group may be raised by lowering another one.

    The top-K construction is purely additive, so the asserted invariants are:
    (a) every final rung sits inside its ladder; (b) no group is demoted
    below its skeleton rung; (c) no group is pushed below Q3_K (the steep
    region of the convex quality curve) unless the skeleton already put it
    there. Raises SystemExit on violation — a future exchange/reallocation
    step must not silently reintroduce the 6.1σ mini-v2 failure.
    """
    for key, rung in sorted(final_levels.items()):
        role = key[0]
        ladder = ladders[role]
        if not 0 <= rung < len(ladder):
            raise SystemExit(f"convexity violation: {key} rung {rung} "
                             f"outside ladder {ladder}")
        skel = skel_levels[role]
        if rung < skel:
            raise SystemExit(f"convexity violation: {key} demoted below the "
                             f"skeleton ({ladder[rung]} < {ladder[skel]}) — "
                             f"exchanges are banned (mini-v2, 6.1σ)")
        if "Q3_K" in ladder and rung < ladder.index("Q3_K") \
                and skel >= ladder.index("Q3_K"):
            raise SystemExit(f"convexity violation: {key} pushed below Q3_K "
                             f"({ladder[rung]}) from skeleton {ladder[skel]}")


# ── Assembly ─────────────────────────────────────────────────────────────────

def group_levels(skel_levels, layer_groups):
    """Skeleton levels keyed like layer_groups (flat per-role recipe)."""
    return {key: skel_levels[key[0]] for key in layer_groups}


def build_assignment(layer_groups, levels, ladders):
    assignment = {}
    for key, members in layer_groups.items():
        for name, _ in members:
            assignment[name] = ladders[key[0]][levels[key]]
    return assignment


def _esc(name):
    return gdc._esc(name)


def _suffix(name):
    """blk.12.ffn_gate.weight -> ffn_gate.weight"""
    m = gdc.BLK_RE.match(name)
    return name[m.end():] if m else name


def emit_config(layer_groups, levels, ladders, mtp_names):
    """Emit anchored ^...$ tensor-type lines. llama-quantize matches with
    std::regex_search — unanchored first-match-wins (llama-quant.cpp:694) —
    so every pattern here is fully anchored on both ends."""
    lines = []
    if ("token_embd",) in levels:
        lines.append(f"^{_esc('token_embd.weight')}$="
                     f"{ladders['token_embd'][levels[('token_embd',)]]}")
    if ("output",) in levels:
        lines.append(f"^{_esc('output.weight')}$="
                     f"{ladders['output'][levels[('output',)]]}")

    def sort_key(item):
        key, members = item
        if len(key) < 2:
            return (-1, "")
        return (key[1], min(m[0] for m in members))

    for key, members in sorted(layer_groups.items(), key=sort_key):
        if len(key) < 2:
            continue
        blk = key[1]
        for name, _ in sorted(members):
            lines.append(f"^blk\\.{blk}\\.{_esc(_suffix(name))}$="
                         f"{ladders[key[0]][levels[key]]}")

    for name in mtp_names:
        lines.append(f"^{_esc(name)}$=f16")

    return lines


# ── Step 5: KLD gate (--verify) ──────────────────────────────────────────────

# Measured flat curve, qwen38_27b (SENSITIVITY.md): (size GB, flat KL),
# ascending in size. Interpolation is log-KL linear in size — KL grows
# near-geometrically with falling bpw on this model.
DEFAULT_FLAT_CURVE = [
    (11.025, 0.144783),
    (13.673, 0.061664),
    (15.455, 0.026947),
    (17.640, 0.009877),
    (22.082, 0.002111),
]


def parse_flat_curve(path):
    """Read flat-curve points from a TSV (size<TAB>kl per line, '#' comments)
    or from a markdown table (the SENSITIVITY.md '| size | flat KL |' rows)."""
    pts = []
    row_re = re.compile(r"^\|\s*([0-9.]+)\s*GB[^|]*\|\s*([0-9.]+)\s*\|")
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split(",")
            if len(parts) >= 2:
                try:
                    pts.append((float(parts[0]), float(parts[1])))
                    continue
                except ValueError:
                    pass
            m = row_re.match(line)
            if m:
                pts.append((float(m.group(1)), float(m.group(2))))
    if len(pts) < 2:
        raise SystemExit(f"verify: flat curve needs >= 2 points, "
                         f"got {len(pts)} from {path}")
    return sorted(pts)


def interp_flat_kl(points, size_gb):
    """Log-KL-linear interpolation of the flat curve at *size_gb*.

    Outside the measured range the nearest segment is extrapolated (the
    returned flag lets the caller mark the verdict).
    """
    pts = sorted(points, key=lambda p: p[0])
    xs = [p[0] for p in pts]
    ys = [math.log(p[1]) for p in pts]
    extrapolated = size_gb > max(xs) or size_gb < min(xs)
    return math.exp(float(np.interp(size_gb, xs, ys))), extrapolated


def run_verify(args):
    """Step 5: KLD gate. Runs llama-perplexity --kl-divergence against the
    reference logits on the optimized quant (and optionally a flat control),
    compares KL at matched size, and warns if optimized loses. Advisory
    only — always exits 0 once the comparison completes."""
    from batch_perplexity import (find_perplexity, run_llama_ppl,
                                  parse_metrics)

    ppl_bin = args.ppl_bin or find_perplexity()
    if not ppl_bin:
        print("error: llama-perplexity not found. Set LLAMA_PERPLEXITY or "
              "LLAMA_CPP_DIR, or pass --ppl-bin", file=sys.stderr)
        sys.exit(1)
    for req, label in [(args.optimized, "--optimized"),
                       (args.reference_logits, "--reference-logits"),
                       (args.data, "--data")]:
        if not os.path.isfile(req):
            print(f"error: {label} file not found: {req}", file=sys.stderr)
            sys.exit(1)

    size_gb = os.path.getsize(args.optimized) / 1e9
    report = args.optimized + "-kld-gate-report.txt"
    print(f"verify: KL eval of {os.path.basename(args.optimized)} "
          f"({size_gb:.3f} GB)", file=sys.stderr)
    run_llama_ppl(ppl_bin, args.optimized, args.data, report,
                  kl_base=args.reference_logits, ngl=args.ngl,
                  chunks=args.chunks)
    with open(report) as f:
        metrics = parse_metrics(f.read())
    if "kl_mean" not in metrics:
        print(f"error: no KLD line in {report} — did the run use "
              f"--kl-divergence?", file=sys.stderr)
        sys.exit(1)
    kl_opt = float(metrics["kl_mean"])

    if args.flat:
        flat_report = args.flat + "-kld-gate-report.txt"
        run_llama_ppl(ppl_bin, args.flat, args.data, flat_report,
                      kl_base=args.reference_logits, ngl=args.ngl,
                      chunks=args.chunks)
        with open(flat_report) as f:
            kl_flat = float(parse_metrics(f.read())["kl_mean"])
        source = f"control run {os.path.basename(args.flat)}"
    elif args.flat_kl is not None:
        kl_flat, extrap = args.flat_kl, False
        source = "--flat-kl"
    elif args.flat_curve:
        pts = parse_flat_curve(args.flat_curve)
        kl_flat, extrap = interp_flat_kl(pts, size_gb)
        source = "flat curve interpolation" + (" (EXTRAPOLATED)" if extrap
                                               else "")
    else:
        kl_flat, extrap = interp_flat_kl(DEFAULT_FLAT_CURVE, size_gb)
        source = "built-in qwen38_27b flat curve" + \
                 (" (EXTRAPOLATED)" if extrap else "")

    delta = (kl_opt - kl_flat) / kl_flat * 100.0
    print(f"verify: KL optimized = {kl_opt:.6f}; flat @ {size_gb:.3f} GB = "
          f"{kl_flat:.6f} ({source}); delta = {delta:+.1f}%", file=sys.stderr)
    if kl_opt > kl_flat:
        print(f"KLD GATE: optimized allocation is WORSE than flat at the same "
              f"size ({delta:+.1f}%). Ship the flat per-role skeleton recipe "
              f"for this tier instead (or regenerate with --crossover-gb "
              f"{size_gb:.1f}): above the crossover, differentiated "
              f"allocation measuredly loses to flat.", file=sys.stderr)
    else:
        print(f"KLD GATE: passed (optimized {delta:+.1f}% vs flat).",
              file=sys.stderr)
    return 0


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Dense/hybrid quant config: unsloth role skeleton + "
                    "per-layer imatrix modulation (steps 0,1,2,4,5)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--verify", action="store_true",
                   help="KLD gate mode (step 5): evaluate an already-"
                        "quantized GGUF against the flat curve; ignores the "
                        "generator arguments")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--model", help="Source GGUF file (header is read)")
    src.add_argument("--inventory",
                     help="Tensor inventory JSON (name -> [numel, stays_f32])")
    p.add_argument("--imatrix", "-i",
                   help="Imatrix GGUF produced by llama-imatrix -o")
    p.add_argument("--tier", "-t", choices=sorted(TIER_CAP),
                   help="Tier profile (tier1 = near-full … tier15 = deepest; "
                        "positions the quality continuum)")
    p.add_argument("--stat", choices=["mean", "p95"], default="mean",
                   help="Importance statistic (default: mean)")
    p.add_argument("--base", default="Q8_0",
                   help="Quant for tensors the config does not cover")
    p.add_argument("--layers", "-l", type=int, default=None,
                   help="Transformer layer count (default: auto-detect)")
    p.add_argument("--crossover-gb", type=float, default=DEFAULT_CROSSOVER_GB,
                   help="Step-0 gate: above this estimated skeleton size the "
                        "flat per-role recipe is emitted without modulation "
                        "(default: 15.2 — the measured qwen38_27b crossover)")
    p.add_argument("--boost-frac", type=float, default=DEFAULT_BOOST_FRAC,
                   help="Fraction of layers per role earning the +1 top-K "
                        "boost (default: 0.25)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the allocation summary instead of writing")
    p.add_argument("--output", "-o",
                   help="Write config to file instead of stdout")

    # --verify specifics
    p.add_argument("--optimized", help="verify: quantized GGUF to evaluate")
    p.add_argument("--flat", help="verify: flat-recipe control GGUF to run")
    p.add_argument("--flat-kl", type=float,
                   help="verify: known flat KL at this size")
    p.add_argument("--flat-curve",
                   help="verify: flat curve points (TSV 'size<TAB>kl' or a "
                        "SENSITIVITY.md-style markdown table)")
    p.add_argument("--reference-logits",
                   help="verify: logits from the source model "
                        "(--save-all-logits)")
    p.add_argument("--data", help="verify: perplexity corpus text file")
    p.add_argument("--ppl-bin", help="verify: llama-perplexity binary")
    p.add_argument("--ngl", type=int, default=99,
                   help="verify: GPU layers for llama-perplexity (default 99)")
    p.add_argument("--chunks", type=int, default=None,
                   help="verify: llama-perplexity --chunks")

    args = p.parse_args(argv)
    if args.verify:
        if not args.optimized or not args.reference_logits or not args.data:
            p.error("--verify requires --optimized, --reference-logits, "
                    "--data")
        if bool(args.flat) + bool(args.flat_kl is not None) \
                + bool(args.flat_curve) > 1:
            p.error("--flat, --flat-kl and --flat-curve are mutually "
                    "exclusive")
    else:
        if not args.model and not args.inventory:
            p.error("one of --model / --inventory is required")
        if not args.tier or not args.imatrix:
            p.error("--tier and --imatrix are required (or use --verify)")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.verify:
        sys.exit(run_verify(args))
    base_type = args.base.upper()

    if args.model:
        if not os.path.isfile(args.model):
            print(f"error: model GGUF not found: {args.model}", file=sys.stderr)
            sys.exit(1)
        from estimate_size import read_gguf_tensor_list
        tensors = [(n, n_el, False) for n, n_el, _ in
                   read_gguf_tensor_list(args.model)]
    else:
        if not os.path.isfile(args.inventory):
            print(f"error: inventory not found: {args.inventory}",
                  file=sys.stderr)
            sys.exit(1)
        tensors = gdc.load_inventory_json(args.inventory)

    mtp_blocks = gdc.find_mtp_blocks(tensors)
    layers = args.layers if args.layers else gdc.detect_layers(tensors,
                                                               mtp_blocks)
    if layers <= 0:
        print("error: could not detect layer count; pass --layers",
              file=sys.stderr)
        sys.exit(1)
    check_small_tensors(tensors)

    if not os.path.isfile(args.imatrix):
        print(f"error: imatrix not found: {args.imatrix}", file=sys.stderr)
        sys.exit(1)
    imx, chunk_count = read_imatrix(args.imatrix)

    layer_groups, mtp_names, unclassified = build_layer_groups(
        tensors, layers, mtp_blocks)
    layer_importance = gdc.group_importance(layer_groups, imx, args.stat)

    role_groups = role_aggregates(layer_groups)
    role_importance = gdc.group_importance(role_groups, imx, args.stat)

    covered = sum(1 for k in layer_groups if k in layer_importance)
    print(f"imatrix: {len(imx)} entries"
          + (f", {chunk_count} chunks" if chunk_count else "")
          + f"; groups: {len(layer_groups)} layer-level ({covered} covered),"
          f" {len(role_groups)} roles ({len(role_importance)} covered)",
          file=sys.stderr)
    for key in sorted(layer_groups):
        if key not in layer_importance:
            label = key[0] if len(key) == 1 else f"{key[0]}[{key[1]}]"
            print(f"  no imatrix coverage: {label} -> skeleton rung, "
                  f"no modulation", file=sys.stderr)
    if unclassified:
        print(f"warning: {len(unclassified)} tensors match no role "
              f"(fall back to {base_type}):", file=sys.stderr)
        for name in unclassified[:10]:
            print(f"  {name}", file=sys.stderr)
        if len(unclassified) > 10:
            print(f"  … and {len(unclassified) - 10} more", file=sys.stderr)

    cap_q = TIER_CAP[args.tier]
    q_floor = tier_quality_floor(args.tier)
    tied_head = not has_output_head(tensors)
    skel_levels, skel_ladders = allocate_skeleton(
        role_groups, role_importance, cap_q, q_floor, args.tier, tied_head)

    # Step 0: crossover gate on the flat per-role skeleton.
    skel_assignment = build_assignment(
        layer_groups, group_levels(skel_levels, layer_groups), skel_ladders)
    skel_gb = total_bits(tensors, skel_assignment, base_type,
                         mtp_blocks) / 8 / 1e9

    if skel_gb <= args.crossover_gb:
        levels, ladders, boosted = modulate(
            layer_groups, layer_importance, skel_levels, skel_ladders,
            args.boost_frac)
        assert_no_exchanges(skel_levels, levels, ladders)
        mode = "modulated"
    else:
        print(f"crossover gate: flat skeleton estimates {skel_gb:.3f} GB > "
              f"crossover {args.crossover_gb} GB — emitting the FLAT "
              f"per-role recipe (modulation disabled)", file=sys.stderr)
        levels = group_levels(skel_levels, layer_groups)
        ladders = skel_ladders
        boosted = {}
        mode = "flat (crossover gate)"

    assignment = build_assignment(layer_groups, levels, ladders)
    est_gb = total_bits(tensors, assignment, base_type,
                        mtp_blocks) / 8 / 1e9

    print(f"tier:      {args.tier} (quality band {q_floor:.0f}–100, "
          f"ladder cap {cap_q}, {mode})", file=sys.stderr)
    print(f"estimated: {est_gb:.3f} GB  (flat skeleton: {skel_gb:.3f} GB)",
          file=sys.stderr)
    for role in sorted(boosted):
        blks = boosted[role]
        print(f"  topK boost {role}: +1 on {len(blks)}/{layers} layers "
              f"(ceil({args.boost_frac:g}·N)), layers "
              f"{blks[:8]}{'…' if len(blks) > 8 else ''}", file=sys.stderr)

    if args.dry_run:
        print(f"\n{'role':<14}{'skeleton':>9}{'boosted':>9}{'params':>14}"
              f"{'est GB':>10}")
        print("-" * 60)
        total_params = 0
        for role in sorted(role_groups):
            numel = sum(n for _, n in role_groups[role])
            total_params += numel
            q_skel = skel_ladders[role][skel_levels[role]]
            n_boost = len(boosted.get(role, []))
            role_gb = sum(n * BPW[assignment[name]] / 8 / 1e9
                          for name, n in role_groups[role])
            print(f"{role:<14}{q_skel:>9}{n_boost:>9}"
                  f"{numel / 1e6:>13.1f}M{role_gb:>10.3f}")
        print("-" * 60)
        print(f"{'TOTAL':<32}{total_params / 1e9:>13.2f} B{est_gb:>10.3f}")
        return

    lines = emit_config(layer_groups, levels, ladders, mtp_names)
    output = "\n".join(lines) + "\n"
    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"config written: {args.output} ({len(lines)} lines, "
              f"{layers} layers)", file=sys.stderr)
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
