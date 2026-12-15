"""Communication setup shared by EP8 decode and the HCCL-only probe."""


def warmup(torch, dist, rank):
    # Materialize the communicator before obtaining its name. Verify every rank contributed.
    probe = torch.tensor([int(rank == i) for i in range(8)], device='npu', dtype=torch.int32)
    dist.all_reduce(probe)
    if probe.cpu().tolist() != [1] * 8:
        raise RuntimeError('EP8 one-hot sum mismatch')


def make_buffer(dg, group, capacity, mma_type, base=None, transport="hccl", model_hidden=3072):
    return dg.SymmBuffer(group, 512, capacity, 12, 1536, 1536,
                         num_shared_experts=1, mma_type=mma_type, activation='situglu',
                         m2_projected=True, model_hidden=model_hidden, base=base,
                         local_ipc=base is None and transport == "ipc")
