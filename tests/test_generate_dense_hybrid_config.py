#!/usr/bin/env python3
"""Behavioural tests for scripts/generate_dense_hybrid_config.py.

Runs the hybrid allocator through --inventory (name -> [numel, stays_f32])
so no model GGUF is needed, and feeds it a synthetic imatrix GGUF written by
write_imatrix() — the same minimal GGUF v3 layout the shared reader parses
(legacy "imatrix.<tensor>" F32 entries; the reader itself is exercised by
tests/test_generate_dense_config.py, this file covers the hybrid layer on
top: role priors, tied-head detection, top-K per-layer modulation, the
crossover gate, the convexity invariants).

Asserted (task spec, steps 0/1/2/4):
  * every emitted pattern is anchored (^…$) — llama-quantize matches with
    std::regex_search, unanchored first-match-wins (llama-quant.cpp:694);
  * every quantizable inventory tensor is covered (no silent base-type leaks);
  * role priors: ffn_down >= ffn_gate/ffn_up per layer, attn_v >= the base
    attention group, ssm_alpha/ssm_beta pinned at the ladder cap with no
    per-layer modulation;
  * tied head: without output.weight token_embd inherits the output floor
    (>= Q5_K, Q6_K on deep tiers); with output.weight it stays on
    TIER_TOKEN_EMBD;
  * top-K modulation: exactly ceil(boost_frac * N) layers of a covered role
    sit one rung above the skeleton, chosen by mu, adjacent layers of one
    role never more than one rung apart, allocation monotone in mu;
  * crossover gate: above --crossover-gb the flat per-role skeleton is
    emitted (no per-layer variation) and the gate is reported on stderr;
  * convexity: modulation never demotes anything relative to the flat
    skeleton (no exchanges), and no Q8_0 off the near-full tiers
    (TIER_CAP kept; token_embd exempt via its tier table).

The tier-continuum path of generate_dense_config.py must stay untouched —
that is asserted by tests/test_generate_dense_config.py running unmodified.

Usage: python3 tests/run_all.py
  (or: python3 -m unittest tests.test_generate_dense_hybrid_config)
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HYBRID = os.path.join(REPO_ROOT, "scripts", "generate_dense_hybrid_config.py")
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import generate_dense_config as gdc  # noqa: E402
import generate_dense_hybrid_config as ghc  # noqa: E402
from estimate_size import ALWAYS_F32, BPW  # noqa: E402

NLAYERS = 16

# Tensor-name suffixes per layer, grouped the way the allocator sees them.
ROLES = ("ffn_gate", "ffn_up", "ffn_down",
         "attn_q", "attn_k", "attn_v", "attn_output",
         "attn_qkv", "attn_gate", "ssm_out", "ssm_alpha", "ssm_beta")

BASE_IMPORTANCE = 1.0
OUTPUT_IMPORTANCE = 10.0

# ffn_gate gets a strictly ascending per-layer importance: layer i has
# mu = 1.0 + i*0.1 — the topK selection then must pick the top
# ceil(0.25*16)=4 layers (12..15) regardless of the skeleton.
def ffn_gate_mu(i):
    return 1.0 + 0.1 * i


# Ladder-ordered ranks. Each role draws its types from ONE ladder
# (COVERED_LADDER = gdc.LADDER for imatrix-covered roles, SAFE_LADDER for
# no-coverage ones), and both ladders are ordered chains — so the meaningful
# rank is the position within the role's own ladder. (A global bpw sort is
# ambiguous: Q4_K and IQ4_NL share 4.5 bpw.)
def rank(qtype):
    if qtype == "f16":
        return 99  # f16 pins rank above everything
    for ladder in (gdc.LADDER, gdc.SAFE_LADDER):
        if qtype in ladder:
            return ladder.index(qtype)
    raise AssertionError(f"unknown quant type: {qtype}")


def write_inventory(path, with_output_head=True):
    tensors = {
        "token_embd.weight": [4096 * 128, False],
        "output_norm.weight": [4096, True],  # stays f32, never allocated
    }
    if with_output_head:
        tensors["output.weight"] = [4096 * 128, False]
    for i in range(NLAYERS):
        for role in ROLES:
            numel = 245_760 if role in ("ssm_alpha", "ssm_beta") \
                else 100_000 + i
            tensors[f"blk.{i}.{role}.weight"] = [numel, False]
        tensors[f"blk.{i}.ffn_norm.weight"] = [4096, True]  # below F32_FLOOR
    tensors[f"blk.{NLAYERS}.nextn.eh_proj.weight"] = [4096 * 64, False]
    with open(path, "w") as f:
        json.dump(tensors, f)


def write_imatrix(path, entries):
    """Minimal GGUF v3 with legacy `imatrix.<name>` F32 entries."""
    infos = [(f"imatrix.{name}", arr) for name, arr in entries.items()]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(infos), 0)
    info_bytes = b""
    offset = 0
    for name, arr in infos:
        nb = name.encode()
        info_bytes += struct.pack("<Q", len(nb)) + nb
        info_bytes += struct.pack("<I", 1)          # n_dims
        info_bytes += struct.pack("<Q", len(arr))   # dim0
        info_bytes += struct.pack("<I", 0)          # ggml type F32
        info_bytes += struct.pack("<Q", offset)
        offset += len(arr) * 4
    pad = (-(len(header) + len(info_bytes))) % 32
    with open(path, "wb") as f:
        f.write(header + info_bytes + b"\x00" * pad)
        for _, arr in infos:
            f.write(struct.pack(f"<{len(arr)}f", *arr))


def make_importance(with_output_head=True):
    """Importance map; token_embd left uncovered (get_rows, not matmul).

    ffn_gate ascends with the layer index (topK must pick layers 12–15),
    everything else flat so the skeleton is the only other mover.
    """
    entries = {}
    for i in range(NLAYERS):
        for role in ROLES:
            if role == "ffn_gate":
                mu = ffn_gate_mu(i)
            elif role == "ssm_out":
                mu = 2.0 + 0.05 * i
            else:
                mu = BASE_IMPORTANCE
            entries[f"blk.{i}.{role}.weight"] = [mu] * 8
    if with_output_head:
        entries["output.weight"] = [OUTPUT_IMPORTANCE] * 8
    # token_embd.weight intentionally absent: zero imatrix coverage
    return entries


class HybridAllocatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="apex_hybrid_alloc_")
        tmp = cls._tmp.name
        cls.inventory = os.path.join(tmp, "inventory.json")
        write_inventory(cls.inventory)
        cls.inventory_tied = os.path.join(tmp, "inventory_tied.json")
        write_inventory(cls.inventory_tied, with_output_head=False)
        cls.imatrix = os.path.join(tmp, "imx.gguf")
        write_imatrix(cls.imatrix, make_importance())
        cls.imatrix_tied = os.path.join(tmp, "imx_tied.gguf")
        write_imatrix(cls.imatrix_tied,
                      make_importance(with_output_head=False))
        cls.configs = {}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def run_allocator(cls, tier, inventory, imatrix, extra=()):
        key = (tier, inventory, imatrix, extra)
        if key not in cls.configs:
            proc = subprocess.run(
                [sys.executable, HYBRID, "--inventory", inventory,
                 "--imatrix", imatrix, "--tier", tier, *extra],
                capture_output=True, text=True)
            if proc.returncode != 0:
                raise AssertionError(
                    f"allocator tier={tier} failed rc={proc.returncode}:\n"
                    f"{proc.stderr}")
            cls.configs[key] = (proc.stdout, proc.stderr)
        return cls.configs[key]

    def rules(self, tier, inventory=None, imatrix=None, extra=()):
        out, _ = self.run_allocator(tier, inventory or self.inventory,
                                    imatrix or self.imatrix, extra)
        rules = []
        for line in out.splitlines():
            line = line.strip()
            if line:
                pat, qtype = line.rsplit("=", 1)
                rules.append((pat, qtype))
        return rules

    def stderr(self, tier, inventory=None, imatrix=None, extra=()):
        return self.run_allocator(tier, inventory or self.inventory,
                                  imatrix or self.imatrix, extra)[1]

    def assigned(self, tier, name, inventory=None, imatrix=None, extra=()):
        """First-match (std::regex_search) type for a tensor name."""
        for pat, qtype in self.rules(tier, inventory, imatrix, extra):
            if re.search(pat, name):
                return qtype
        return None

    # ── anchoring & coverage ─────────────────────────────────────────────

    def test_every_pattern_is_anchored(self):
        out, _ = self.run_allocator("tier13", self.inventory, self.imatrix)
        for line in out.splitlines():
            self.assertRegex(line, r"^\^[^\s=]+\$=(f16|[A-Za-z0-9_]+)$",
                             f"unanchored or malformed line: {line!r}")

    def test_covers_every_quantizable_inventory_tensor(self):
        with open(self.inventory) as f:
            tensors = json.load(f)
        rules = self.rules("tier13")
        uncovered = []
        for name, (numel, stays) in tensors.items():
            if stays or numel < gdc.F32_FLOOR:
                continue
            if any(p.fullmatch(name) for p in ALWAYS_F32):
                continue
            if not any(re.search(pat, name) for pat, _ in rules):
                uncovered.append(name)
        self.assertEqual(uncovered, [],
                         "tensors falling through to the base type")

    def test_mtp_block_pinned_f16(self):
        self.assertEqual(
            self.assigned("tier13", f"blk.{NLAYERS}.nextn.eh_proj.weight"),
            "f16")

    # ── step 1: role priors ──────────────────────────────────────────────

    def test_ffn_down_never_below_gate_or_up(self):
        # Positive prior: ffn_down sits at/above the same layer's ffn_gate
        # and ffn_up on every layer, after modulation.
        for tier in ("tier7", "tier13"):
            with self.subTest(tier=tier):
                for i in range(NLAYERS):
                    down = rank(self.assigned(tier,
                                              f"blk.{i}.ffn_down.weight"))
                    gate = rank(self.assigned(tier,
                                              f"blk.{i}.ffn_gate.weight"))
                    up = rank(self.assigned(tier, f"blk.{i}.ffn_up.weight"))
                    self.assertGreaterEqual(down, max(gate, up),
                                            f"{tier} layer {i}: ffn_down "
                                            f"below gate/up")

    def test_attn_v_never_below_base_attention(self):
        for tier in ("tier7", "tier13"):
            with self.subTest(tier=tier):
                for i in range(NLAYERS):
                    v = rank(self.assigned(tier, f"blk.{i}.attn_v.weight"))
                    q = rank(self.assigned(tier, f"blk.{i}.attn_q.weight"))
                    self.assertGreaterEqual(v, q,
                                            f"{tier} layer {i}: attn_v "
                                            f"below attn_q")

    def test_ssm_small_pinned_at_ladder_cap(self):
        # ssm_alpha/beta: pinned at the (cap-truncated) ladder top, no
        # per-layer modulation — a single type across all layers.
        for tier in ("tier1", "tier7", "tier13"):
            with self.subTest(tier=tier):
                types = {self.assigned(tier, f"blk.{i}.ssm_alpha.weight")
                         for i in range(NLAYERS)}
                types |= {self.assigned(tier, f"blk.{i}.ssm_beta.weight")
                          for i in range(NLAYERS)}
                self.assertEqual(len(types), 1,
                                 f"{tier}: ssm_small modulated: {types}")
                t = types.pop()
                cap = "Q8_0" if tier in ("tier1", "tier2") else "Q6_K"
                self.assertEqual(t, cap,
                                 f"{tier}: ssm_small not at ladder cap ({t})")

    def test_output_floor(self):
        # Q5_K floor everywhere; Q6_K target on the deep tiers (mini arm).
        for tier, floor in [("tier7", "Q5_K"), ("tier13", "Q5_K"),
                            ("tier10", "Q6_K"), ("tier14", "Q6_K")]:
            with self.subTest(tier=tier, floor=floor):
                t = self.assigned(tier, "output.weight")
                self.assertGreaterEqual(rank(t), rank(floor),
                                        f"{tier}: output.weight at {t} "
                                        f"below its {floor} floor")

    def test_token_embd_tier_pinned_with_output_head(self):
        # With output.weight present (untied head): plain TIER_TOKEN_EMBD.
        for tier in sorted(gdc.TIER_TOKEN_EMBD):
            with self.subTest(tier=tier):
                t = self.assigned(tier, "token_embd.weight")
                self.assertEqual(t, gdc.TIER_TOKEN_EMBD[tier])

    def test_tied_head_token_embd_inherits_output_floor(self):
        # No output.weight -> lm_head tied into the embedding: token_embd
        # must NOT take the deep-tier demotion, it gets the output floor
        # (>= Q5_K; Q6_K on deep tiers tier10–15).
        cases = [("tier13", "Q5_K"), ("tier14", "Q6_K"), ("tier7", "Q5_K")]
        for tier, floor in cases:
            with self.subTest(tier=tier, floor=floor):
                t = self.assigned(tier, "token_embd.weight",
                                  self.inventory_tied, self.imatrix_tied)
                self.assertGreaterEqual(rank(t), rank(floor),
                                        f"{tier}: tied token_embd parked "
                                        f"at {t} (floor {floor})")
                pin = gdc.TIER_TOKEN_EMBD[tier]
                self.assertGreaterEqual(rank(t), rank(pin),
                                        f"{tier}: floor did not lift the "
                                        f"{pin} tier pin")

    # ── step 2: top-K per-layer modulation ───────────────────────────────

    def test_topk_boost_exactly_ceil_frac(self):
        # ffn_gate's mu ascends with the layer index, so the top
        # ceil(0.25*16)=4 layers by mu are 12..15: exactly those sit one
        # rung above the (uniform) skeleton, the other 12 at the skeleton.
        tier = "tier13"
        per_layer = [self.assigned(tier, f"blk.{i}.ffn_gate.weight")
                     for i in range(NLAYERS)]
        ranks = [rank(q) for q in per_layer]
        base = min(ranks)             # deepest rung = skeleton
        boosted = [i for i, r in enumerate(ranks) if r == base + 1]
        self.assertEqual(ranks.count(base), NLAYERS - 4,
                         f"expected exactly ceil(0.25·16)=4 boosted layers, "
                         f"got {per_layer}")
        self.assertEqual(boosted, [12, 13, 14, 15],
                         "topK boost did not follow the ascending mu")

    def test_allocation_monotone_in_mu(self):
        # With mu ascending in the layer index, no layer may get a better
        # type than any higher-index layer of the same role.
        tier = "tier13"
        for role in ("ffn_gate", "ssm_out"):
            with self.subTest(role=role):
                seq = [rank(self.assigned(tier, f"blk.{i}.{role}.weight"))
                       for i in range(NLAYERS)]
                self.assertEqual(seq, sorted(seq),
                                 f"{role}: allocation not monotone in mu: "
                                 f"{seq}")

    def test_adjacent_layers_at_most_one_rung_apart(self):
        tier = "tier13"
        for role in ROLES:
            seq = [rank(self.assigned(tier, f"blk.{i}.{role}.weight"))
                   for i in range(NLAYERS)]
            for a, b in zip(seq, seq[1:]):
                self.assertLessEqual(abs(a - b), 1,
                                     f"{role}: adjacent layers jump more "
                                     f"than one rung ({seq})")

    # ── step 0: crossover gate ───────────────────────────────────────────

    def test_crossover_gate_emits_flat_recipe(self):
        # A tiny crossover forces the flat per-role skeleton: no per-layer
        # variation anywhere, and the gate is reported on stderr.
        tier = "tier13"
        extra = ("--crossover-gb", "0.001")
        per_layer = [self.assigned(tier, f"blk.{i}.ffn_gate.weight",
                                   extra=extra) for i in range(NLAYERS)]
        self.assertEqual(len(set(per_layer)), 1,
                         f"modulation ran above the crossover: {per_layer}")
        err = self.stderr(tier, extra=extra)
        self.assertIn("crossover gate", err)
        self.assertIn("FLAT", err)

    def test_below_crossover_modulation_is_active(self):
        # With the default crossover (huge relative to this toy model) the
        # ffn_gate layers must show the boosted split.
        per_layer = [self.assigned("tier13", f"blk.{i}.ffn_gate.weight")
                     for i in range(NLAYERS)]
        self.assertGreater(len(set(per_layer)), 1,
                           "modulation inactive below the crossover")

    # ── step 4: convexity invariants ─────────────────────────────────────

    def test_modulation_never_demotes_vs_flat_skeleton(self):
        # Exchange ban, end to end: the modulated config's per-tensor type
        # must never be deeper than the flat skeleton's (crossover-gb 0.001
        # run) type for the same tier.
        tier = "tier13"
        flat = self.rules(tier, extra=("--crossover-gb", "0.001"))
        with open(self.inventory) as f:
            tensors = json.load(f)
        for name, (numel, stays) in tensors.items():
            if stays or numel < gdc.F32_FLOOR:
                continue
            q_mod = self.assigned(tier, name)
            for pat, q in flat:
                if re.search(pat, name):
                    self.assertGreaterEqual(rank(q_mod), rank(q),
                                            f"{name}: modulated to {q_mod}, "
                                            f"deeper than flat skeleton {q}")
                    break

    def test_no_q8_0_off_near_full_tiers(self):
        # TIER_CAP kept: tier7 must not contain Q8_0 anywhere (token_embd's
        # tier pin at tier7 is Q5_K, ssm_small pins at the Q6_K cap).
        types = {q for _, q in self.rules("tier7")}
        self.assertNotIn("Q8_0", types)
        # tier1 anchors at Q8_0 (near-full precision is allowed there).
        types1 = {q for _, q in self.rules("tier1")}
        self.assertIn("Q8_0", types1)

    def test_output_never_below_q3_k_even_on_deepest_tier(self):
        t = self.assigned("tier15", "output.weight")
        self.assertGreaterEqual(rank(t), rank("Q3_K"))


class VerifyModeTests(unittest.TestCase):
    """Step 5 helpers: flat-curve parsing, log-KL interpolation, CLI guards."""

    def test_parse_flat_curve_markdown(self):
        md = (
            "# header\n"
            "| size | flat KL |\n|---|---|\n"
            "| 22.082 GB (uniform Q6_K) | 0.002111 |\n"
            "| 17.640 GB | 0.009877 |\n"
            "| 13.673 GB | 0.061664 |\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
            f.write(md)
            path = f.name
        try:
            pts = ghc.parse_flat_curve(path)
            self.assertEqual(pts, [(13.673, 0.061664), (17.64, 0.009877),
                                   (22.082, 0.002111)])
        finally:
            os.unlink(path)

    def test_parse_flat_curve_tsv(self):
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
            f.write("# size\tkl\n13.673\t0.061664\n17.640\t0.009877\n")
            path = f.name
        try:
            self.assertEqual(len(ghc.parse_flat_curve(path)), 2)
        finally:
            os.unlink(path)

    def test_interp_flat_kl_exact_at_knots(self):
        pts = ghc.DEFAULT_FLAT_CURVE
        for size, kl in pts:
            got, extrap = ghc.interp_flat_kl(pts, size)
            self.assertFalse(extrap)
            self.assertAlmostEqual(got, kl, places=12)

    def test_interp_flat_kl_monotone_and_flags_extrapolation(self):
        pts = ghc.DEFAULT_FLAT_CURVE
        kl_small, ex1 = ghc.interp_flat_kl(pts, 9.0)
        self.assertTrue(ex1)
        kl_mid, ex2 = ghc.interp_flat_kl(pts, 14.0)
        self.assertFalse(ex2)
        # smaller size -> strictly worse (higher) KL
        self.assertGreater(kl_small, ghc.interp_flat_kl(pts, 13.673)[0])
        self.assertGreater(ghc.interp_flat_kl(pts, 13.673)[0], kl_mid)

    def test_parse_args_verify_requires_inputs(self):
        with self.assertRaises(SystemExit):
            ghc.parse_args(["--verify"])
        with self.assertRaises(SystemExit):
            ghc.parse_args(["--verify", "--optimized", "a.gguf"])
        with self.assertRaises(SystemExit):
            ghc.parse_args(["--verify", "--optimized", "a.gguf",
                            "--reference-logits", "r.bin", "--data", "d.txt",
                            "--flat", "f.gguf", "--flat-kl", "0.1"])
        # generator mode requires a source and a tier/imatrix
        with self.assertRaises(SystemExit):
            ghc.parse_args(["--imatrix", "i.gguf", "--tier", "tier13"])

    def test_parse_args_verify_accepts_minimal(self):
        args = ghc.parse_args(["--verify", "--optimized", "a.gguf",
                               "--reference-logits", "r.bin",
                               "--data", "d.txt"])
        self.assertTrue(args.verify)
        self.assertEqual(args.ngl, 99)


if __name__ == "__main__":
    unittest.main()
