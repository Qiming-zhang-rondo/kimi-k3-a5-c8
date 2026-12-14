"""GLM Recent-128 single traversal of the original TopK.

A5 Triton candidate. Uses the same BF16 queries and raw caches as main's
native v4.2. The FP8 ring is never expanded into a BF16 cache. The two
same-storage aliases expose aligned FP32 scales and BF16 RoPE to the kernel.
A program owns a query, a group of 16 heads and a contiguous range of 128-ID
tiles. Within a tile we decode 16 keys at a time for UB residency, reusing
each latent tile in QK and PV. For multiple splits, only FP32 (m, l, numerator)
is written per split, no logits or probabilities. One final FP32 reduction
normalizes once after merging. Single-split needs no intermediate storage.
"""
import numpy as np

_KERNELS = None


def _load_kernels():
    global tl, extension, _KERNELS, _latent
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl
    import triton.language.extra.cann.extension as extension
    if not hasattr(extension, "insert_slice"):
        raise RuntimeError("This explicit reader requires Ascend Triton extension.insert_slice")

    @triton.jit
    def _latent(C4, C8, S8, off4, off8, cold, hot, R: tl.constexpr, BK: tl.constexpr,
                KIND: tl.constexpr):
        # KIND is compiled into three paths: cold only, hot only, or mixed.
        result = tl.full((BK, 512), 0, tl.bfloat16)
        for f in tl.range(0, 512, 64):
            d = f + tl.arange(0, 64)
            if KIND != 1:
                raw = tl.load(C4 + off4[:, None] + d[None, :] // 2,
                              mask=cold[:, None], other=0).to(tl.int32)
                code = (raw >> (4 * (d[None, :] & 1))) & 15
                m = code & 7
                val = tl.where(m <= 4, m * 0.5, tl.where(m == 5, 3.0, tl.where(m == 6, 4.0, 6.0)))
                val = tl.where((code & 8) != 0, -val, val)
                g = f // 32 + tl.arange(0, 2)
                e = tl.load(C4 + off4[:, None] + 256 + 2 * R + g[None, :],
                            mask=cold[:, None], other=127).to(tl.int32)
                scale = tl.where(e == 255, float("nan"), tl.exp2((e - 127).to(tl.float32)))
                x4 = tl.reshape(tl.reshape(val, (BK, 2, 32)) * scale[:, :, None], (BK, 64))
            if KIND != 0:
                b = tl.load(C8 + off8[:, None] + d[None, :], mask=hot[:, None], other=0).to(tl.uint8)
                value = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                scale8 = tl.load(S8 + off8 // 4 + 128 + R // 2 + f // 128, mask=hot, other=0.0)
                x8 = value * scale8[:, None]
            if KIND == 0:
                part = x4
            elif KIND == 1:
                part = x8
            else:
                part = tl.where(hot[:, None], x8, x4)
            result = extension.insert_slice(result, part.to(tl.bfloat16), [0, f], [BK, 64], [1, 1])
        return result

    @triton.jit
    def _read(Q, QR, IDX, POS, C4, ROPE4, TABLE, C8, S8, TAGS, PART, MAXES, SUMS, OUT,
              H: tl.constexpr, S: tl.constexpr, R: tl.constexpr, PAGE: tl.constexpr,
              PAGES: tl.constexpr, CAP: tl.constexpr, LENGTH: tl.constexpr, SCALE: tl.constexpr,
              BK: tl.constexpr, BH: tl.constexpr, SPLITS: tl.constexpr, ENABLE_HOT: tl.constexpr):
        # B=1 fixed trailing Q rows, S is divisible by SPLITS * 128.
        row = tl.program_id(0)
        pid = tl.program_id(1)
        shard = pid % SPLITS
        heads = (pid // SPLITS) * BH + tl.arange(0, BH)
        rh = row * H + heads
        d = tl.arange(0, 512)
        k = tl.arange(0, BK)
        pos = tl.load(POS + row).to(tl.int32)
        bad = (pos < 0) | (pos >= LENGTH)
        q = tl.load(Q + rh[:, None] * 512 + d[None, :])
        if R > 0:
            r = tl.arange(0, R)
            qr = tl.load(QR + rh[:, None] * R + r[None, :])
        m = tl.full((BH,), float("-inf"), tl.float32)
        z = tl.full((BH,), 0.0, tl.float32)
        acc = tl.full((BH, 512), 0.0, tl.float32)
        for start in tl.range(0, S // SPLITS, BK):
            ids = tl.load(IDX + row * S + shard * (S // SPLITS) + start + k)
            bad = bad | (tl.sum(((ids < -1) | (ids > pos) | (ids >= LENGTH)).to(tl.int32), 0) > 0)
            valid = (ids >= 0) & (ids <= pos) & (ids < LENGTH)
            token = tl.maximum(ids, 0)
            page = tl.load(TABLE + token // PAGE, mask=valid, other=0)
            page_ok = (page >= 0) & (page < PAGES)
            bad = bad | (tl.sum((valid & (page_ok == 0)).to(tl.int32), 0) > 0)
            valid = valid & page_ok
            off4 = (tl.where(valid, page, 0) * PAGE + token % PAGE) * (272 + 2 * R)
            slot = token % CAP
            off8 = slot * (528 + 2 * R)
            if ENABLE_HOT:
                wanted = valid & (ids > pos - 128)
                tag = tl.load(TAGS + slot, mask=wanted, other=-1)
                bad = bad | (tl.sum((wanted & (tag != ids)).to(tl.int32), 0) > 0)
                hot = wanted & (tag == ids)
                cold = valid & (wanted == 0)
                if tl.sum(hot.to(tl.int32), 0) == 0:
                    kv = _latent(C4, C8, S8, off4, off8, cold, hot, R, BK, 0)
                elif tl.sum(cold.to(tl.int32), 0) == 0:
                    kv = _latent(C4, C8, S8, off4, off8, cold, hot, R, BK, 1)
                else:
                    kv = _latent(C4, C8, S8, off4, off8, cold, hot, R, BK, 2)
            else:
                kv = _latent(C4, C8, S8, off4, off8, valid, valid, R, BK, 0)
            scores = tl.dot(q, tl.trans(kv))
            if R > 0:
                # Identical BF16 rope bytes in both records. Use one source.
                kr = tl.load(ROPE4 + off4[:, None] // 2 + 128 + r[None, :],
                             mask=valid[:, None], other=0)
                scores = scores + tl.dot(qr, tl.trans(kr))
            scores = tl.where(valid[None, :], scores * SCALE, float("-inf"))
            new_m = tl.maximum(m, tl.max(scores, 1))
            safe = tl.where(new_m == float("-inf"), 0.0, new_m)
            alpha = tl.where(z > 0, tl.exp(m - safe), 0.0)
            prob = tl.where(valid[None, :], tl.exp(scores - safe[:, None]), 0.0)
            acc = acc * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), kv)
            z = z * alpha + tl.sum(prob, 1)
            m = new_m
        if SPLITS == 1:
            value = acc / tl.where(z > 0, z, 1.0)[:, None]
            value = tl.where((z > 0)[:, None] & (bad == 0), value, float("nan"))
            tl.store(OUT + rh[:, None] * 512 + d[None, :], value)
        else:
            idx = (row * SPLITS + shard) * H + heads
            tl.store(MAXES + idx, m)
            tl.store(SUMS + idx, tl.where(bad, float("nan"), z))
            tl.store(PART + idx[:, None] * 512 + d[None, :], acc)

    @triton.jit
    def _reduce(PART, MAXES, SUMS, OUT, H: tl.constexpr, SPLITS: tl.constexpr):
        rh = tl.program_id(0)
        p = (rh // H * SPLITS + tl.arange(0, SPLITS)) * H + rh % H
        d = tl.arange(0, 512)
        m = tl.load(MAXES + p)
        z = tl.load(SUMS + p)
        # Empty shard has exactly (-inf,0). Never exponentiate -inf - -inf.
        valid = z > 0
        empty = (z == 0) & (m == float("-inf"))
        good = valid & (z < float("inf")) & (m > float("-inf")) & (m < float("inf"))
        bad = tl.sum(((good | empty) == 0).to(tl.int32), 0) > 0
        high = tl.max(tl.where(good, m, float("-inf")), 0)
        safe = tl.where(high == float("-inf"), 0.0, high)
        factors = tl.where(good, tl.exp(m - safe), 0.0)
        denominator = tl.sum(factors * tl.where(good, z, 0.0), 0)
        values = tl.load(PART + p[:, None] * 512 + d[None, :], mask=good[:, None], other=0.0)
        numerator = tl.sum(values * factors[:, None], 0)
        result = numerator / tl.where(denominator > 0, denominator, 1.0)
        tl.store(OUT + rh * 512 + d, tl.where(bad | (denominator <= 0), float("nan"), result))

    _KERNELS = _read, _reduce
    return _KERNELS


class SinglePass:
    """Prepared reader bound to the fixed GLM case and a private two-format writer."""

    def __init__(self, owner, *, splits, multibuffer=False):
        b, t = owner.base, owner.base.torch
        shape = (b.batch, b.keys, b.queries, b.rows, b.heads, b.dim, b.page)
        if shape != (1, 8192, 4, 4, 64, 512, 128) or b.rope_dim not in (0, 64):
            raise ValueError("SinglePass requires B1 K8192 Q4 H64 D512 R0/R64 page128")
        if tuple(b.indices.shape) != (4, 1, 2048) or b.indices.dtype != t.int32:
            raise ValueError("SinglePass requires 2048 INT32 indices per query")
        if type(splits) is not int or splits not in (1, 2, 4) or type(multibuffer) is not bool:
            raise ValueError("Unsupported split count or multibuffer selector")
        if (owner.mode != "mixed" or owner.window != 128 or owner.writer_kind != "fused_store"
                or owner.capacity != 256 or owner.plan["tags"].shape != (1, 256)
                or not np.array_equal(owner.ring_table.cpu().numpy(), [[0, 1]])
                or int(b.data["k_lengths"][0]) != 8192):
            raise ValueError("Requires a fixed 256-slot identity-mapped FP8 ring and 8192 real tokens")
        self.owner, self.splits, self.mb = owner, splits, multibuffer
        c4, c8 = owner.cold_cache.view(t.uint8), owner.hot_cache.view(t.uint8)
        if tuple(c4.shape) != (64, 128, 1, 272+2*b.rope_dim) or tuple(c8.shape) != (2,128,1,528+2*b.rope_dim):
            raise ValueError("Packed C4/C8 page shape mismatch")
        tags = b.tensor(owner.plan["tags"], t.int32)
        self.inputs = (b.q_nope, b.q_rope if b.rope_dim else b.q_nope, b.indices, b.positions,
                       c4, c4.view(t.bfloat16), b.table, c8, c8.view(t.float32), tags)
        if any(not x.is_contiguous() or x.device != b.q_nope.device or x.requires_grad for x in self.inputs):
            raise ValueError("All tensors must be contiguous, on one device and inference-only")
        if b.rope_dim == 0:
            # This specialization never dereferences RoPE. Use a valid pointer
            # without changing any original native writer launch contract.
            owner._store_runner.rope_bytes = b.current_kv.view(t.uint8)
        self.kernels = _load_kernels()
        self.out = t.empty_like(owner.variant.call())
        if self.out.shape != b.q_nope.shape or self.out.dtype not in (t.bfloat16, t.float32):
            raise ValueError("Native output must be BF16 or FP32 in TND")
        if splits > 1:
            make = lambda shape: t.empty(shape, dtype=t.float32, device=b.device)
            self.partial = (make((4,splits,64,512)), make((4,splits,64)), make((4,splits,64)))
        else:
            self.partial = (self.out, self.out, self.out)
        self.constants = dict(H=64, S=2048, R=b.rope_dim, PAGE=128, PAGES=64, CAP=256, LENGTH=8192,
                              SCALE=b.scale, BK=16, BH=16, SPLITS=splits)
        self.metadata = dict(reader="glm_fp8_single_traversal", splits=splits, tile=128,
                             microtile_keys=16, head_group=16, multibuffer_requested=multibuffer,
                             read_programs=16*splits, read_launches=1+int(splits > 1),
                             scratch_bytes=4*4*splits*64*514 if splits > 1 else 0,
                             hot="E4M3FN + FP32/128", cold="E2M1 + E8M0/32",
                             ring_capacity=256, output_dtype=str(self.out.dtype),
                             writer=owner.metadata["writer_implementation"])

    def scan(self, hot=True):
        self.kernels[0][(4, 4*self.splits)](*self.inputs, *self.partial, self.out,
                                           **self.constants, ENABLE_HOT=hot, multibuffer=self.mb)
        return self.partial[0]

    def reduce(self):
        if self.splits > 1:
            self.kernels[1][(256,)](*self.partial, self.out, H=64, SPLITS=self.splits)
        return self.out

    def read(self, hot=True):
        self.scan(hot)
        return self.reduce()

    def pipeline(self):
        self.owner._write()
        return self.read()

    def component_calls(self):
        stages = {"dual_store": self.owner._write, "scan": self.scan}
        if self.splits > 1:
            stages["reduce"] = self.reduce
        return stages
