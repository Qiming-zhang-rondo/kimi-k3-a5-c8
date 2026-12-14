"""Fixed GLM inputs for the Ascend C C4 / BF16 / FP8 reader comparison.

Only the installed NPU quantizers produce cache bytes. CPU math decodes those
bytes independently and applies the supplied, unmodified sparse selection.
Every variant owns private writable caches. Preparation, hashes and references
are outside graph capture. write() contains only device-side work.
"""
import hashlib

import numpy as np

from kv_window_common import (attention_reference, dequantize_mxfp4, paged_array,
                              query_positions, validate_case)

CAPACITY = 256
WINDOW = 128
C4_ARGS = dict(axis=-1, round_mode="rint", block_size=32, scale_alg=2, dst_type_max=7.0)
FP8_ARGS = dict(row_block_size=1, col_block_size=128)


def _checked_case(data, keys=8192):
    d = validate_case(data)
    if (keys not in (4096, 8192) or d["q_nope"].shape != (1, 4, 64, 512) or d["kv"].shape != (1, keys, 1, 512)
            or d["indices"].shape != (1, 4, 1, 2048) or d["page"] != 128
            or d["k_lengths"].tolist() != [keys] or d["q_lengths"].tolist() != [4]):
        raise ValueError(f"Ascend C test requires B1 Q4 H64 D512 K{keys} S2048 page128")
    return d


def _rope64(x):
    # R0 keeps its original attention scale. Only the fixed-width ABI is padded.
    return x if x.shape[-1] == 64 else np.zeros((*x.shape[:-1], 64), np.float32)


def _decode_hot(records):
    """Read the actual 544-byte ring ABI, including signed subnormals."""
    if records.ndim != 2 or records.shape[1] != 544 or records.dtype != np.uint8:
        raise ValueError("FP8 ring requires uint8 [N,544]")
    if np.any(records[:, 528:]):
        raise ValueError("FP8 ring padding must be zero")
    raw = records[:, :512]
    mag = raw & 127
    if np.any(mag == 127):
        raise ValueError("NaN E4M3FN payload")
    mantissa = (mag & 7).astype(np.float32)
    exponent = (mag >> 3).astype(np.int32)
    values = np.where(exponent == 0, mantissa / 512,
                      np.ldexp(1 + mantissa / 8, exponent - 7))
    scales = records[:, 512:528].view("<f4")
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("Invalid FP8 block scale")
    result = np.where(raw & 128, -values, values) * scales.repeat(128, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite FP8 reconstruction")
    return result


class _Packer:
    def __init__(self, torch, torch_npu, device):
        self.t, self.npu = torch, torch_npu
        self.padding = torch.zeros((CAPACITY, 16), dtype=torch.uint8, device=device)

    def cold(self, kv, rope, *, out=None):
        q, s = self.npu.npu_dynamic_mx_quant(
            kv.view(-1, 1, 512), dst_type=self.npu.float4_e2m1fn_x2, **C4_ARGS)
        n = len(kv)
        if (q.element_size() != 1 or s.element_size() != 1 or
                q.numel() != n * 256 or s.numel() != n * 16):
            raise RuntimeError("Expected packed E2M1[256] and E8M0[16] per C4 record")
        u8 = self.t.uint8
        return self.t.cat((q.contiguous().view(u8).reshape(n, 256),
                           rope.view(u8).reshape(n, 128),
                           s.contiguous().view(u8).reshape(n, 16)), dim=-1, out=out)

    def hot(self, kv):
        q, s = self.npu.npu_dynamic_block_quant(
            kv.view(-1, 1, 512), dst_type=self.t.float8_e4m3fn, **FP8_ARGS)
        n = len(kv)
        if (q.dtype != self.t.float8_e4m3fn or s.dtype != self.t.float32 or
                q.numel() != n * 512 or s.numel() != n * 4):
            raise RuntimeError("Expected E4M3FN[512] and FP32[4] per FP8 record")
        u8 = self.t.uint8
        return self.t.cat((q.contiguous().view(u8).reshape(n, 512),
                           s.contiguous().view(u8).reshape(n, 16),
                           self.padding[:n]), dim=-1)


class _Variant:
    def __init__(self, name, buffers, reference, packer, current, cold_slots, hot_slots):
        self.name, self.buffers, self.reference = name, buffers, reference
        self._packer, self._current = packer, current
        self.metadata = dict(window=0 if name == "A" else WINDOW,
                             hot_format={"A": "disabled", "B": "BF16", "C": "E4M3FN"}[name],
                             writer="four original BF16 tokens -> quantize, pack, index_copy_")
        # Replay checks can poison each current row and verify all other bytes.
        u8 = packer.t.uint8
        self.records = [(buffers["cold"].view(u8).view(-1, 400), cold_slots)]
        if name != "A":
            for field in ("hot", "hot_rope", "tags", "epoch_tags"):
                self.records.append((buffers[field].view(u8).view(CAPACITY, -1), hot_slots))

    def write(self):
        """Publish private KV rows before tags, in stream order, for this fixed input."""
        kv, rope, positions, epochs = self._current
        payloads = [self._packer.cold(kv, rope)]
        if self.name != "A":
            hot = kv if self.name == "B" else self._packer.hot(kv)
            payloads.extend((hot, rope, positions, epochs))
        for (cache, slots), payload in zip(self.records, payloads):
            cache.index_copy_(0, slots, payload.view(self._packer.t.uint8).view(4, -1))


class AscendInputs:
    """Prepare all three controls with identical queries, cold bytes and TopK."""

    @staticmethod
    def host(output):
        return output.detach().float().cpu().numpy().copy()

    def __init__(self, data, device="npu:0", *, keys=8192, b_only=False):
        d = _checked_case(data, keys)
        import torch
        import torch_npu

        def tensor(a, dtype=None):
            return torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dtype)

        self.scale = d["scale"]
        bf = torch.bfloat16
        kv = tensor(d["kv"][0, :, 0], bf)
        rope = tensor(_rope64(d["k_rope"][0, :, 0]), bf)
        qn = tensor(d["q_nope"][0], bf)
        qr = tensor(_rope64(d["q_rope"][0]), bf)
        packer = _Packer(torch, torch_npu, device)
        packed = packer.cold(kv, rope).cpu().numpy()
        decoded = dequantize_mxfp4(packed[:, :256], packed[:, 384:]).reshape(d["kv"].shape)
        # Capacity and K are multiples of 256, so slot i holds K-256+i.
        # Four overlapping W128 queries require 131 distinct recent rows.
        hot_hash = None
        if not b_only:
            fp8 = packer.hot(kv[-CAPACITY:])
            hot_bytes = fp8.cpu().numpy()
            hot_decoded = decoded.copy()
            hot_decoded[0, -CAPACITY:, 0] = _decode_hot(hot_bytes)
            hot_hash = hashlib.sha256(hot_bytes.tobytes()).hexdigest()
        self.bf16_reference = attention_reference(d)
        table = np.random.default_rng(d["seed"]).permutation(keys // 128).astype(np.int32)[None, :]
        physical = paged_array(packed[None, :, None, :], 128, table)
        positions = query_positions(d)
        cold_slots = tensor(table[0, positions // 128] * 128 + positions % 128)
        hot_slots = tensor(positions % CAPACITY)
        common = dict(query=torch.cat((qn, qr), dim=-1), q_nope=qn, q_rope=qr,
                      indices=tensor(d["indices"][0]), table=tensor(table),
                      qcum=tensor(d["q_lengths"]), kvlen=tensor(d["k_lengths"]),
                      positions=tensor(positions), banks=tensor(np.zeros(1, np.int32)),
                      epochs=tensor(np.array([10], np.int64)), valid=tensor(np.ones(4, bool)))
        current = (kv[-4:], rope[-4:], common["positions"], tensor(np.full(4, 10, np.int64)))
        self.metadata = dict(
            recipe="alg2_max7", c4_args=dict(C4_ARGS), fp8_args=dict(FP8_ARGS),
            ring_capacity=CAPACITY, rope_dim=d["q_rope"].shape[-1], physical_rope_dim=64,
            scale=self.scale, reference="FP64 attention over decoded bytes, original sparse selection",
            cold_sha256=hashlib.sha256(packed.tobytes()).hexdigest(),
            fp8_ring_sha256=hot_hash, keys=keys,
            topk_sha256=hashlib.sha256(d["indices"].tobytes()).hexdigest(),
            page_table_sha256=hashlib.sha256(table.tobytes()).hexdigest())
        self.variants = {}
        for name in (("A", "B") if b_only else ("A", "B", "C")):
            # Independent cold, ring and metadata storage even when using CPU test doubles.
            tags = np.arange(len(kv) - CAPACITY, len(kv), dtype=np.int64)[None, :]
            if name == "A":
                tags.fill(-1)
            buffers = dict(common, cold=tensor(physical.copy()).view(torch.int8),
                           hot=fp8[None, :, :] if name == "C" else kv[None, -CAPACITY:].clone(),
                           hot_rope=rope[None, -CAPACITY:].clone(), tags=tensor(tags),
                           epoch_tags=tensor(np.full_like(tags, -1 if name == "A" else 10)))
            if not all(x.is_contiguous() for x in buffers.values()):
                raise RuntimeError("All Ascend C input buffers must be contiguous")
            ref = attention_reference(d, kv_c4=decoded, window=0 if name == "A" else WINDOW,
                                      hot_kv=hot_decoded if name == "C" else None)
            self.variants[name] = _Variant(name, buffers, ref, packer, current, cold_slots, hot_slots)
