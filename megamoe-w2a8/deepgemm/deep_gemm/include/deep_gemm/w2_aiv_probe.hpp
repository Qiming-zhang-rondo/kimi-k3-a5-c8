#pragma once

#include <deep_gemm/mega_moe.hpp>

namespace deep_gemm::mega_moe {

template <uint32_t Decoder, uint32_t elems>
__aicore__ inline void probe_decode(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    if constexpr (Decoder == 0)
        vf_cast_fp4_to_fp8_scaled<elems>(src, dst);
    else if constexpr (Decoder == 10 || Decoder == 11)
        vf_unpack_mxfp2_zip4<elems, Decoder == 11>(src, dst);
    else if constexpr (Decoder == 8 || Decoder == 9)
        vf_unpack_mxfp2_mul<elems, Decoder == 9, 4>(src, dst);
    else if constexpr (Decoder == 7)
        vf_unpack_mxfp2_hybrid<elems, 8>(src, dst);
    else if constexpr (Decoder == 6)
        vf_unpack_mxfp2_hybrid<elems>(src, dst);
    else if constexpr (Decoder == 1)
        vf_unpack_mxfp2_mask<elems>(src, dst);
    else if constexpr (Decoder == 2)
        vf_unpack_mxfp2_fast<elems>(src, dst);
    else if constexpr (Decoder == 3)
        vf_unpack_mxfp2_fast2<elems>(src, dst);
    else if constexpr (Decoder == 4)
        vf_unpack_w2_bits<elems>(src, dst);
    else
        vf_unpack_w2_nz<elems, layout::kMxFp2Lut>(src, dst);
}

// Equal work per AIC as the single-producer probe, with K tiles 0/2/4 on
// AIV0 and 1/3/5 on AIV1. These scratch offsets are probe-only. In the
// real epilogue AIV1 has live FIX, dispatch and combine buffers.
template <uint32_t Decoder, uint32_t Sub, uint32_t Stage>
__aicore__ inline void dual_b_producer(__gm__ uint8_t* input, __gm__ uint8_t* output, uint32_t count) {
    // Stages 15..18 split a striped K256 tile at K128. Unlike the
    // alternating path, both producers write different halves of each slot.
    constexpr bool half_tile = Stage >= 15;
    constexpr bool small = Stage == 14 && Sub == 1;
    constexpr uint32_t width = half_tile ? BLOCK_K / 2 : BLOCK_K;
    constexpr uint32_t elems = BLOCK_N * width, bytes = elems / (Decoder == 0 ? 2 : 4);
    constexpr uint32_t steps = half_tile ? 6 : 3;
    constexpr uint32_t slots = small ? 1 : (half_tile && Sub && Stage < 17 ? Stage - 14 : 3);
    constexpr uint32_t nz_slots = small ? 1 : 2;
    static_assert(!half_tile || (Decoder > 0 && Decoder < 8));
    static_assert(!half_tile || !Sub || slots * bytes + nz_slots * elems ==
                  (Stage == 15 ? 72 : Stage == 16 ? 80 : 88) * 1024);
    constexpr ub_ptr<uint8_t> packed(1, bytes);
    constexpr ub_ptr<uint8_t> nz(1, elems, packed.offset(slots));
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    static_assert(Sub < 2 && nz.offset(nz_slots) <= UBSizeBytes);
    constexpr IntraBlockEvent<Sub> credit{Sub ? 5u : 0u};
    auto src = input + (block_idx * (2 * steps) + Sub) * bytes;
    notify<PIPE_V, PIPE_MTE2, slots>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, nz_slots>(kNZEmpty);
    for (uint32_t i = 0; i < count; i += 6, src += 32 * (2 * steps) * bytes) {
        const auto prefetch = [&](uint32_t j) __aicore__ {
            const uint32_t p = j % slots;
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
            copy_gm_to_ub(packed[p], src + j * 2 * bytes, bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, p);
        };
        for (uint32_t j = 0; j < slots; ++j) prefetch(j);
        for (uint32_t j = 0; j < steps; ++j) {
            const uint32_t p = j % slots, z = ((half_tile ? i : i / 2) + j) % nz_slots;
            const uint32_t b = (half_tile ? j : 2 * j + Sub) % 3;
            wait<PIPE_MTE2, PIPE_V>(kFP4Full, p);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
            probe_decode<Decoder, elems>(packed[p].ptr(), nz[z].ptr());
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, z);
            if (j + slots < steps) prefetch(j + slots);
            wait<PIPE_V, PIPE_MTE3>(kNZFull, z);
            wait_intra_block<PIPE_MTE3, Sub>(credit, b);
            asc_copy_ub2l1(l1b[b].template ptr<uint8_t>() + (half_tile ? Sub * elems : 0),
                           nz[z].ptr(), width / get_frac_k<uint8_t>(), BLOCK_N, 0, 0);
            notify_intra_block<PIPE_MTE3, Sub>(credit, b);
            notify<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
        }
    }
    wait<PIPE_MTE3, PIPE_V, nz_slots>(kNZEmpty);
    wait<PIPE_V, PIPE_MTE2, slots>(kFP4Empty);
    // count is a multiple of six. The last three returned credits have
    // the same ownership as at startup. Drain them before the next launch.
    for (uint32_t b = half_tile ? 0 : Sub; b < 3; b += half_tile ? 1 : 2)
        wait_intra_block<PIPE_MTE3, Sub>(credit, b);
    notify<PIPE_V, PIPE_MTE3>(kNZFull);
    wait<PIPE_V, PIPE_MTE3>(kNZFull);
    copy_ub_to_gm(output + (2 * block_idx + Sub) * elems, nz[((half_tile ? count : count / 2) - 1) % nz_slots].ptr(), 1, elems, elems);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

template <bool LoadB, bool HalfTile>
__aicore__ inline void dual_b_consumer(uint32_t count) {
    static_assert(kNumL1BStages == 3);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    constexpr l0b_ptr<float8_e4m3_t> l0b(BLOCK_N, BLOCK_K);
    // Leave AIV1 flags 0..4 free for FIX and cleanup in a mixed kernel.
    const auto release = [&](uint32_t next, uint32_t b) __aicore__ {
        if constexpr (HalfTile) {
            set_intra_block(PIPE_MTE1, 0, b);
            set_intra_block(PIPE_MTE1, 1, b + 5);
        } else {
            set_intra_block(PIPE_MTE1, next & 1u, (next & 1u) ? b + 5 : b);
        }
    };
    for (uint32_t b = 0; b < 3; ++b) release(b, b);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t b = i % 3;
        if constexpr (HalfTile) {
            wait_intra_block(PIPE_MTE1, 0, b);
            wait_intra_block(PIPE_MTE1, 1, b + 5);
        } else {
            wait_intra_block(PIPE_MTE1, i & 1u, (i & 1u) ? b + 5 : b);
        }
        if constexpr (LoadB)
            copy_l1_to_l0b(l0b, l1b[b], 0, 0);
        // Three slots, two owners. Free for the producer of i+3.
        release(i + 3, b);
    }
}

// Stages 0..11 use 32 independent AIV0 lanes. The GM order is stripe, core, K tile, byte.
// AIC can return credits immediately or perform the real N256 x K256
// L1B -> L0B load before returning each slot. No MMAD or AIV1.
template <uint32_t Decoder, uint32_t Stage>
__global__ __mix__(1, 2) void w2_aiv_probe_impl(__gm__ uint8_t* input, __gm__ uint8_t* output,
                                                uint32_t count) {
    constexpr bool fp4 = Decoder == 0;
    // Stages 19..24 repeat one resident tile, as in decode_write. Vary
    // only the number of vector operations or the bytes sent to L1.
    // No L0 consumer or MMAD is allowed to use a partial L1 transfer.
    constexpr bool sweep = Stage >= 19;
    constexpr uint32_t vec_parts = sweep && Stage <= 21 ? Stage - 18 : 4;
    constexpr uint32_t copy_parts = Stage >= 22 ? Stage - 21 : 4;
    static_assert(!sweep || Decoder == 0 || Decoder == 9);
    constexpr bool read = !sweep && (Stage == 0 or Stage == 3 or Stage >= 5);
    constexpr bool decode = Stage != 0 and Stage != 2;
    constexpr bool write = Stage == 2 or Stage >= 4;
    constexpr bool credits = Stage >= 6 && !sweep;
    constexpr bool resident = Stage == 9 or Stage == 11;
    constexpr bool load_b = Stage == 10 or Stage == 11;
    // Vary only the number of decoded FP8 tiles held in UB. AIC still
    // returns three L1 credits. W4 cannot fit three NZ + four packed slots.
    constexpr uint32_t nz_slots = Stage == 7 ? 1 : Stage == 8 ? 3 : 2;
    static_assert(6 % nz_slots == 0);
    constexpr uint32_t elems = BLOCK_N * BLOCK_K, bytes = elems / (fp4 ? 2 : 4);
    constexpr uint32_t slots = fp4 ? kNumFP4Stages : 3;
    constexpr bool zipi = Decoder >= 11;
    constexpr bool lut = Decoder >= 12;
    constexpr bool native4 = Decoder == 12 || Decoder == 13 || Decoder >= 16;
    static_assert(!lut || Stage == 1 || Stage == 4 || Stage == 6);
    static_assert(elems == 65536 and kNumL1BStages == 3 and Decoder <= 19 and Stage <= 24);
    static_assert(!zipi || Stage == 1 || Stage == 4 || Stage == 6 || Stage == 10 || Stage == 11);
    static_assert(!zipi || (slots == 3 && nz_slots == 2 && vec_parts == 4 && copy_parts == 4));
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    asc_init();
    if constexpr (Stage >= 12 && !sweep) {
        if ASCEND_IS_AIC {
            dual_b_consumer<(Stage != 12 && Stage != 18), (Stage >= 15)>(count);
        } else if (asc_get_sub_block_id() == 0) {
            dual_b_producer<Decoder, 0, Stage>(input, output, count);
        } else {
            dual_b_producer<Decoder, 1, Stage>(input, output, count);
        }
        return;
    }
    if ASCEND_IS_AIC {
        if constexpr (credits) {
            constexpr l0b_ptr<float8_e4m3_t> l0b(BLOCK_N, BLOCK_K);
            static_assert(elems == L0BSizeBytes);
            notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
            for (uint32_t i = 0; i < count; ++i) {
                wait_intra_block<PIPE_MTE1, 0>(kL1BFull, i % 3);
                if constexpr (load_b)
                    copy_l1_to_l0b(l0b, l1b[i % 3], 0, 0);
                notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, i % 3);
            }
        } else {
            wait_intra_block<PIPE_MTE1, 0>(kL1BFull, 0);
        }
        return;
    }
    if (asc_get_sub_block_id() != 0)
        return;
    constexpr ub_ptr<uint8_t> packed(1, bytes);
    constexpr ub_ptr<uint8_t> nz(1, elems, packed.offset(slots));
    static_assert(nz.offset(nz_slots) <= UBSizeBytes);
    constexpr ub_ptr<uint8_t> tables(1, six::kW2TableBytes, nz.offset(nz_slots));
    if constexpr (lut) {
        static_assert(tables.offset(1) <= UBSizeBytes);
        six::init_w2_lut<(Decoder & 1) != 0, true, (Decoder >= 18)>(tables.ptr());
    }
    // Both zipi slots occupy the full 128 KiB. Offset the starting
    // vector by 256 bytes and use a 512-byte pitch within each slot.
    const auto nz_ptr = [&](uint32_t z) __aicore__ {
        if constexpr (zipi)
            return nz[0].ptr() + 256 * z;
        else
            return nz[z].ptr();
    };
    const uint32_t lane = static_cast<uint32_t>(block_idx);
    auto src = input + lane * 6 * bytes;
    auto out = output + lane * elems;
    constexpr auto hint = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    const auto publish = [&](uint32_t b, uint32_t z) __aicore__ {
        if constexpr (credits)
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, b);
        if constexpr (zipi)
            // UB -> L1 uses lengths and gaps in 32-byte blocks.
            asc_copy_ub2l1(l1b[b].template ptr<uint8_t>(), nz_ptr(z), native4 ? 128 : 256, 8, 8, 0);
        else
            asc_copy_ub2l1(l1b[b].template ptr<uint8_t>(), nz[z].ptr(),
                           (BLOCK_K / get_frac_k<uint8_t>()) * copy_parts / 4, BLOCK_N, 0, 0);
        if constexpr (credits)
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, b);
    };

    if constexpr (Stage == 0) {
        // Keep the packed-slot credits even without VF work. Concurrent
        // MTE2 requests can complete out of order on the same UB address.
        notify<PIPE_V, PIPE_MTE2, slots>(kFP4Empty);
        for (uint32_t i = 0; i < count; i += 6, src += 32 * 6 * bytes) {
            for (uint32_t t = 0; t < 6; ++t) {
                const uint32_t p = (i+t) % slots;
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
                copy_gm_to_ub(packed[p], src + t * bytes, bytes, hint);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, p);
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, p);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
            }
        }
        wait<PIPE_V, PIPE_MTE2, slots>(kFP4Empty);
        notify<PIPE_MTE2, PIPE_MTE3>(kPackedFull);
        wait<PIPE_MTE2, PIPE_MTE3>(kPackedFull);
        copy_ub_to_gm(out, packed[(count-1) % slots].ptr(), 1, bytes, bytes);
    } else if constexpr (Stage == 2) {
        // The same initialized 64 KiB is read repeatedly by MTE3.
        copy_gm_to_ub(nz[0], src, elems, hint);
        notify<PIPE_MTE2, PIPE_MTE3>(kPackedFull);
        wait<PIPE_MTE2, PIPE_MTE3>(kPackedFull);
        for (uint32_t i = 0; i < count; ++i)
            publish(i % 3, 0);
        copy_ub_to_gm(out, nz[0].ptr(), 1, elems, elems);
    } else if constexpr (decode) {
        if constexpr (read) {
            // Seed each physical slot once. In resident mode retain the
            // exact same slot rotation and MTE2/V handshake in the loop.
            // Each slot's first MTE2 -> V signal also covers its initial DMA.
            if constexpr (resident)
                for (uint32_t p = 0; p < slots; ++p)
                    copy_gm_to_ub(packed[p], src + p * bytes, bytes, hint);
            notify<PIPE_V, PIPE_MTE2, slots>(kFP4Empty);
        } else {
            copy_gm_to_ub(packed[0], src, bytes, hint);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full);
            wait<PIPE_MTE2, PIPE_V>(kFP4Full);
            if constexpr (vec_parts < 4) {
                // Seed both NZ slots once so every MTE3 read is defined.
                for (uint32_t z = 0; z < nz_slots; ++z)
                    probe_decode<Decoder, elems>(packed[0].ptr(), nz[z].ptr());
            }
        }
        if constexpr (write)
            notify<PIPE_MTE3, PIPE_V, nz_slots>(kNZEmpty);
        for (uint32_t i = 0; i < count; i += 6, src += 32 * 6 * bytes) {
            const auto prefetch = [&](uint32_t t) __aicore__ {
                const uint32_t p = (i+t) % slots;
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
                if constexpr (not resident)
                    copy_gm_to_ub(packed[p], src + t * bytes, bytes, hint);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, p);
            };
            if constexpr (read and not fp4)
                for (uint32_t t = 0; t < slots; ++t)
                    prefetch(t);
            for (uint32_t t = 0; t < 6; ++t) {
                const uint32_t p = read ? (i+t) % slots : 0, z = t % nz_slots;
                if constexpr (read and fp4)
                    prefetch(t);
                if constexpr (read)
                    wait<PIPE_MTE2, PIPE_V>(kFP4Full, p);
                if constexpr (write)
                    wait<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
                if constexpr (Decoder >= 18)
                    six::unpack_bits4<(Decoder & 1) != 0>(packed[p].ptr(), nz_ptr(z));
                else if constexpr (Decoder >= 16)
                    six::unpack_native4(packed[p].ptr(), nz_ptr(z), tables.ptr());
                else if constexpr (native4)
                    six::unpack_w2(packed[p].ptr(), nz_ptr(z), tables.ptr());
                else if constexpr (lut)
                    six::unpack_w2_fp8(packed[p].ptr(), nz_ptr(z), tables.ptr());
                else if constexpr (vec_parts == 4)
                    probe_decode<Decoder, elems>(packed[p].ptr(), nz_ptr(z));
                else if constexpr (fp4)
                    vf_cast_fp4_to_fp8_scaled<elems * vec_parts / 4>(packed[p].ptr(), nz[z].ptr());
                else
                    vf_unpack_mxfp2_mul<elems, true, 4, vec_parts>(packed[p].ptr(), nz[z].ptr());
                if constexpr (read)
                    notify<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
                if constexpr (write)
                    notify<PIPE_V, PIPE_MTE3>(kNZFull, z);
                if constexpr (read and not fp4)
                    if (t + slots < 6)
                        prefetch(t + slots);
                if constexpr (write) {
                    wait<PIPE_V, PIPE_MTE3>(kNZFull, z);
                    publish(t % 3, z);
                    notify<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
                }
            }
        }
        if constexpr (write)
            wait<PIPE_MTE3, PIPE_V, nz_slots>(kNZEmpty);
        if constexpr (read)
            wait<PIPE_V, PIPE_MTE2, slots>(kFP4Empty);
        if constexpr (credits)
            for (uint32_t b = 0; b < 3; ++b)
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, b);
        // One final UB sample per lane is outside the repeated loop.
        notify<PIPE_V, PIPE_MTE3>(kNZFull);
        wait<PIPE_V, PIPE_MTE3>(kNZFull);
        if constexpr (zipi)
            // UB -> GM takes full pitches in bytes. Export only the last slot.
            asc_copy_ub2gm_align(out, nz_ptr(nz_slots-1), native4 ? 128 : 256, 256,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 256, 512);
        else
            copy_ub_to_gm(out, nz[nz_slots-1].ptr(), 1, elems, elems);
    }
    if constexpr (not credits)
        notify_intra_block<PIPE_MTE3, 0>(kL1BFull, 0);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

} // namespace deep_gemm::mega_moe
