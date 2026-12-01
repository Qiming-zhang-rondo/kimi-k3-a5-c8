"""One-kernel device route construction; opt-in A5 candidate, not validated.

The caller owns fixed output storage and original scheduler validation. This
module never reads tensor contents on the host or changes request ownership.
Preparation imports the existing Triton runtime; first-launch specializations
must be warmed before capture. Corrected positions and boundaries remain device
inputs and are consumed afresh on every launch/replay.
"""
from functools import lru_cache


class RouteBuildError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise RouteBuildError(message)


@lru_cache(maxsize=1)
def _default_kernel_factory():
    try:
        import triton
        global tl
        import triton.language as tl
    except ImportError as error:
        raise RouteBuildError("Fused serving routes require the existing matched Triton runtime") from error

    @triton.jit(do_not_specialize=["NumActual"])
    def fused_serving_routes(Positions, Boundaries, RequestIndices, InputValid,
                             RequestBanks, RequestEpochs, BanksOut, PositionsOut,
                             EpochsOut, ValidOut, IndicesOut, NumActual,
                             ROWS: tl.constexpr, REQUESTS: tl.constexpr,
                             TABLE_CAPACITY: tl.constexpr, SEARCH_STEPS: tl.constexpr,
                             HAS_ACTUAL: tl.constexpr, DIRECT: tl.constexpr,
                             HAS_VALID: tl.constexpr, POSITION_STRIDE: tl.constexpr,
                             BOUNDARY_STRIDE: tl.constexpr, INDEX_STRIDE: tl.constexpr,
                             VALID_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        in_bounds = rows < ROWS
        if DIRECT:
            index = tl.load(RequestIndices + rows * INDEX_STRIDE,
                            mask=in_bounds, other=-1).to(tl.int64)
        else:
            # Upper-bound on cumulative request ends, identical to
            # searchsorted(query_start_loc[1:], rows, right=True). Empty and
            # repeated boundaries intentionally skip zero-length requests.
            low = tl.full((BLOCK,), 0, tl.int32)
            high = tl.full((BLOCK,), REQUESTS, tl.int32)
            for _ in tl.static_range(0, SEARCH_STEPS):
                searching = low < high
                middle = (low + high) // 2
                end = tl.load(Boundaries + (middle + 1) * BOUNDARY_STRIDE,
                              mask=in_bounds & searching, other=0)
                right = searching & (rows >= end)
                low = tl.where(right, middle + 1, low)
                high = tl.where(searching & ~right, middle, high)
            index = low.to(tl.int64)
        position = tl.load(Positions + rows * POSITION_STRIDE,
                           mask=in_bounds, other=-1).to(tl.int64)
        active = in_bounds & (index >= 0) & (index < REQUESTS) & (position >= 0)
        if HAS_VALID:
            active = active & (tl.load(InputValid + rows * VALID_STRIDE,
                                       mask=in_bounds, other=0) != 0)
        if HAS_ACTUAL:
            active = active & (rows < NumActual)
        clamped = tl.minimum(tl.maximum(index, 0), TABLE_CAPACITY - 1)
        bank = tl.load(RequestBanks + clamped, mask=active, other=-1)
        epoch = tl.load(RequestEpochs + clamped, mask=active, other=-1)
        tl.store(BanksOut + rows, bank, mask=in_bounds)
        tl.store(PositionsOut + rows, tl.where(active, position, -1), mask=in_bounds)
        tl.store(EpochsOut + rows, epoch, mask=in_bounds)
        tl.store(ValidOut + rows, active, mask=in_bounds)
        tl.store(IndicesOut + rows, clamped, mask=in_bounds)

    return fused_serving_routes


def _metadata(value, *, rows=None, device=None, name="input"):
    _require(value is not None, name + " is required")
    shape = tuple(value.shape)
    stride = tuple(value.stride())
    _require(len(shape) == 1 and len(stride) == 1 and type(stride[0]) is int and stride[0] >= 0,
             name + " requires a nonnegative one-dimensional device stride")
    _require(rows is None or shape == (rows,), name + " shape changed")
    _require(device is None or value.device == device, name + " device changed")
    return (shape, stride, str(value.dtype), str(value.device))


class PreparedServingRoutes:
    """One lane's persistent outputs and warmed Triton specializations."""
    def __init__(self, *, torch_module, request_banks, request_epochs,
                 banks, positions, epochs, valid, indices, kernel_factory=None):
        self.torch, self.device = torch_module, banks.device
        self.request_banks, self.request_epochs = request_banks, request_epochs
        self.outputs = (banks, positions, epochs, valid, indices)
        self.capacity = int(banks.shape[0])
        self.table_capacity = int(request_banks.shape[0])
        _require(self.capacity > 0 and self.table_capacity > 0, "Positive route capacities required")
        for value in self.outputs:
            metadata = _metadata(value, rows=self.capacity, device=self.device, name="route output")
            _require(metadata[1] == (1,), "Preallocated route outputs must be contiguous")
        for value in (request_banks, request_epochs):
            metadata = _metadata(value, rows=self.table_capacity, device=self.device, name="request table")
            _require(metadata[1] == (1,), "Preallocated request tables must be contiguous")
        self.kernel = (kernel_factory or _default_kernel_factory)()
        self.warmed = set()
        self.launches = 0

    def _capturing(self):
        probe = getattr(getattr(self.torch,"npu",None),"is_current_stream_capturing",None)
        _require(callable(probe), "Fused route first launch requires the real NPU capture-state API")
        value = probe()
        _require(type(value) is bool, "NPU capture-state API did not return bool")
        return value

    def build(self, *, positions, query_start_loc, token_to_req, valid,
              num_actual_tokens, requests, count):
        _require(type(count) is int and 0 < count <= self.capacity, "Invalid route row count")
        _require(type(requests) is int and 0 <= requests <= self.table_capacity,
                 "Invalid route request count")
        metadata = [_metadata(positions, rows=count, device=self.device, name="corrected positions")]
        direct = token_to_req is not None
        if direct:
            metadata.append(_metadata(token_to_req, rows=count, device=self.device, name="token_to_req"))
            index_stride, boundary_stride = metadata[-1][1][0], 1
        else:
            metadata.append(_metadata(query_start_loc, rows=requests+1, device=self.device, name="query_start_loc"))
            index_stride, boundary_stride = 1, metadata[-1][1][0]
        valid_stride = 1
        if valid is not None:
            metadata.append(_metadata(valid, rows=count, device=self.device, name="valid"))
            valid_stride = metadata[-1][1][0]
        actual = 0 if num_actual_tokens is None else num_actual_tokens
        _require(type(actual) is int and 0 <= actual <= count, "Invalid actual token count")
        # Actual counts change after MTP acceptance. Keep their VALUE a runtime
        # scalar, never a new specialization or a host warmup requirement.
        signature = (tuple(metadata), count, requests, num_actual_tokens is not None, direct, valid is not None)
        if signature not in self.warmed:
            _require(not self._capturing(), "Warm this fused-route static signature before Graph capture")
        constants = dict(ROWS=count, REQUESTS=requests, TABLE_CAPACITY=self.table_capacity,
                         SEARCH_STEPS=requests.bit_length(), HAS_ACTUAL=num_actual_tokens is not None,
                         DIRECT=direct, HAS_VALID=valid is not None,
                         POSITION_STRIDE=metadata[0][1][0], BOUNDARY_STRIDE=boundary_stride,
                         INDEX_STRIDE=index_stride, VALID_STRIDE=valid_stride, BLOCK=128)
        self.kernel[((count+127)//128,)](
            positions, query_start_loc if query_start_loc is not None else positions,
            token_to_req if token_to_req is not None else positions,
            valid if valid is not None else positions,
            self.request_banks, self.request_epochs, *self.outputs, actual, **constants)
        self.warmed.add(signature)
        self.launches += 1

    def configuration(self):
        return dict(implementation="fused_integer_serving_routes", kernel_launches_per_build=1,
                    warmed_signatures=len(self.warmed), python_launches=self.launches,
                    device_value_host_reads=0, dynamic_device_allocations=0,
                    device_validation="PENDING", performance_claim=False)
