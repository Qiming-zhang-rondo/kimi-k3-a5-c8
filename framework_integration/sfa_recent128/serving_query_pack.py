"""One-launch BF16 Q/RoPE packing for the isolated batched S>1 reader.

Writes the existing [groups,T,64,576] scratch, including zero padded heads.
No device allocation, host value extraction, or implicit first compile in a
captured graph. This is an opt-in A5 candidate with no device performance claim.
"""
from functools import lru_cache


class QueryPackError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise QueryPackError(message)


@lru_cache(maxsize=1)
def _default_kernel_factory():
    try:
        import triton
        global tl
        import triton.language as tl
    except ImportError as error:
        raise QueryPackError("Fused query packing requires the existing matched Triton runtime") from error

    @triton.jit
    def fused_serving_query_pack(Query, Rope, Output,
                                TOKENS: tl.constexpr, HEADS: tl.constexpr,
                                GROUPS: tl.constexpr, Q0: tl.constexpr,
                                Q1: tl.constexpr, Q2: tl.constexpr,
                                R0: tl.constexpr, R1: tl.constexpr,
                                R2: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = GROUPS * TOKENS * 64 * 576
        inside = offsets < total
        column = offsets % 576
        local_head = offsets // 576 % 64
        token = offsets // (576 * 64) % TOKENS
        group = offsets // (576 * 64 * TOKENS)
        head = group * 64 + local_head
        live_head = inside & (head < HEADS)
        query = tl.load(Query + token * Q0 + head * Q1 + column * Q2,
                        mask=live_head & (column < 512), other=0)
        rope = tl.load(Rope + token * R0 + head * R1 + (column - 512) * R2,
                       mask=live_head & (column >= 512), other=0)
        # Both loads return zero for padded heads. Every destination element
        # is overwritten on every invocation/replay, with no stale padding.
        value = tl.where(column < 512, query, rope)
        tl.store(Output + offsets, value, mask=inside)

    return fused_serving_query_pack


@lru_cache(maxsize=1)
def _row_kernel_factory():
    try:
        import triton
        global tl
        import triton.language as tl
    except ImportError as error:
        raise QueryPackError("Row-tiled query packing requires the existing matched Triton runtime") from error

    @triton.jit
    def fused_serving_query_pack_rows(Query, Rope, Output,
                                     TOKENS: tl.constexpr, HEADS: tl.constexpr,
                                     GROUPS: tl.constexpr, Q0: tl.constexpr,
                                     Q1: tl.constexpr, Q2: tl.constexpr,
                                     R0: tl.constexpr, R1: tl.constexpr,
                                     R2: tl.constexpr, ROW_TILE: tl.constexpr):
        rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
        inside = rows < GROUPS * TOKENS * 64
        group = rows // (TOKENS * 64)
        token = rows // 64 % TOKENS
        head = group * 64 + rows % 64
        live = inside & (head < HEADS)
        # Compute row metadata once per head, then copy two contiguous planes.
        # No flattened per-element division/modulo by576 and no dual masked
        # Q/RoPE loads for every destination lane.
        qcol = tl.arange(0, 512)
        qmask = inside[:,None] & (qcol[None,:] < 512)
        query = tl.load(Query + token[:,None] * Q0 + head[:,None] * Q1 + qcol[None,:] * Q2,
                        mask=live[:,None] & qmask, other=0)
        tl.store(Output + rows[:,None] * 576 + qcol[None,:], query, mask=qmask)
        rcol = tl.arange(0, 64)
        rmask = inside[:,None] & (rcol[None,:] < 64)
        rope = tl.load(Rope + token[:,None] * R0 + head[:,None] * R1 + rcol[None,:] * R2,
                       mask=live[:,None] & rmask, other=0)
        tl.store(Output + rows[:,None] * 576 + 512 + rcol[None,:], rope, mask=rmask)

    return fused_serving_query_pack_rows


def _metadata(value, shape, device, dtype, name):
    _require(tuple(value.shape) == shape and value.device == device and value.dtype == dtype,
             name + " shape/device/BF16 dtype changed")
    stride = tuple(value.stride())
    _require(len(stride) == len(shape) and all(type(x) is int and x >= 0 for x in stride),
             name + " requires concrete nonnegative strides")
    return (shape, stride, str(value.dtype), str(value.device))


class PreparedQueryPack:
    def __init__(self, *, torch_module, output, heads, kernel_factory=None, layout="flat"):
        self.torch, self.output, self.device = torch_module, output, output.device
        self.heads = heads
        _require(type(heads) is int and heads > 0, "Positive local heads required")
        shape = tuple(output.shape)
        _require(len(shape) == 4 and shape[0] == (heads+63)//64 and
                 shape[1] > 0 and shape[2:] == (64,576), "Invalid existing packed query scratch")
        self.groups, self.tokens = shape[:2]
        _metadata(output, shape, self.device, torch_module.bfloat16, "packed output")
        _require(output.is_contiguous(), "Packed query output must retain contiguous storage")
        _require(layout in ("flat","rows4","native_concat"), "Query pack layout must be flat, rows4 or native_concat")
        self.layout = layout
        self.kernel = (kernel_factory or (_row_kernel_factory if layout == "rows4" else _default_kernel_factory))()
        self.warmed = set()
        self.launches = 0
        self.last_implementation = "NOT_EXERCISED"

    def pack(self, query, rope):
        q = _metadata(query, (self.tokens,self.heads,512), self.device, self.torch.bfloat16, "query")
        r = _metadata(rope, (self.tokens,self.heads,64), self.device, self.torch.bfloat16, "RoPE")
        signature = q,r
        if signature not in self.warmed:
            probe = getattr(getattr(self.torch,"npu",None),"is_current_stream_capturing",None)
            _require(callable(probe), "Fused query pack first launch requires the real NPU capture-state API")
            capturing = probe()
            _require(type(capturing) is bool, "NPU capture-state API did not return bool")
            _require(not capturing, "Warm this fused query pack input signature before Graph capture")
        constants = dict(TOKENS=self.tokens, HEADS=self.heads, GROUPS=self.groups,
            Q0=q[1][0], Q1=q[1][1], Q2=q[1][2],
            R0=r[1][0], R1=r[1][1], R2=r[1][2])
        native = self.layout == "native_concat" and self.heads == 64 and query.is_contiguous() and rope.is_contiguous()
        if native:
            concatenate = getattr(self.torch,"cat",None)
            _require(callable(concatenate), "Native query packing requires torch.cat with a preallocated out tensor")
            concatenate((query,rope),dim=-1,out=self.output[0])
            self.last_implementation = "native_concat"
        elif self.layout == "rows4":
            grid = ((self.groups*self.tokens*64+3)//4,)
            constants["ROW_TILE"] = 4
            self.kernel[grid](query,rope,self.output,**constants)
            self.last_implementation = "fused_serving_query_pack_rows"
        else:
            elements = self.groups*self.tokens*64*576
            grid = ((elements+1023)//1024,)
            constants["BLOCK"] = 1024
            self.kernel[grid](query,rope,self.output,**constants)
            self.last_implementation = "fused_serving_query_pack"
        self.warmed.add(signature)
        self.launches += 1
        return self.output

    def configuration(self):
        implementation = ("native_concat_or_flat_fallback" if self.layout == "native_concat" else
                          "fused_serving_query_pack_rows" if self.layout == "rows4" else "fused_serving_query_pack")
        return dict(implementation=implementation, last_implementation=self.last_implementation,
                    layout=self.layout, kernel_launches_per_pack=None if self.layout == "native_concat" else 1,
                    native_concat_calls_last_pack=1 if self.last_implementation == "native_concat" else 0,
                    tokens=self.tokens, heads=self.heads, head_groups=self.groups,
                    warmed_signatures=len(self.warmed), python_launches=self.launches,
                    writes_all_padded_heads=True, device_allocations=0, device_value_host_reads=0,
                    device_validation="PENDING", performance_claim=False)
