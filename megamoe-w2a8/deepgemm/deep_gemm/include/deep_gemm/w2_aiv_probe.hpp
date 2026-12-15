#pragma once

#include <deep_gemm/mega_moe.hpp>

namespace deep_gemm::mega_moe {

// 32 independent AIV0 lanes. The GM order is stripe, core, K tile, byte.
// AIC can return credits immediately or perform the real N256 x K256
// L1B -> L0B load before returning each slot. No MMAD or AIV1.
template <uint32_t Decoder, uint32_t Stage>
__global__ __mix__(1, 2) void w2_aiv_probe_impl(__gm__ uint8_t* input, __gm__ uint8_t* output,
                                                uint32_t count) {
    constexpr bool fp4 = Decoder == 0;
    constexpr bool read = Stage == 0 or Stage == 3 or Stage >= 5;
    constexpr bool decode = Stage != 0 and Stage != 2;
    constexpr bool write = Stage == 2 or Stage >= 4;
    constexpr bool credits = Stage >= 6;
    constexpr bool resident = Stage == 9 or Stage == 11;
    constexpr bool load_b = Stage == 10 or Stage == 11;
    // Vary only the number of decoded FP8 tiles held in UB. AIC still
    // returns three L1 credits. W4 cannot fit three NZ + four packed slots.
    constexpr uint32_t nz_slots = Stage == 7 ? 1 : Stage == 8 ? 3 : 2;
    static_assert(6 % nz_slots == 0);
    constexpr uint32_t elems = BLOCK_N * BLOCK_K, bytes = elems / (fp4 ? 2 : 4);
    constexpr uint32_t slots = fp4 ? kNumFP4Stages : 3;
    static_assert(elems == 65536 and kNumL1BStages == 3 and Decoder <= 9 and Stage <= 11);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    asc_init();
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
    const uint32_t lane = static_cast<uint32_t>(block_idx);
    auto src = input + lane * 6 * bytes;
    auto out = output + lane * elems;
    constexpr auto hint = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    const auto publish = [&](uint32_t b, uint32_t z) __aicore__ {
        if constexpr (credits)
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, b);
        asc_copy_ub2l1(l1b[b].template ptr<uint8_t>(), nz[z].ptr(), BLOCK_K / get_frac_k<uint8_t>(), BLOCK_N, 0, 0);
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
                if constexpr (fp4)
                    vf_cast_fp4_to_fp8_scaled<elems>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 8 || Decoder == 9)
                    vf_unpack_mxfp2_mul<elems, Decoder == 9, 4>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 7)
                    vf_unpack_mxfp2_hybrid<elems, 8>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 6)
                    vf_unpack_mxfp2_hybrid<elems>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 1)
                    vf_unpack_mxfp2_mask<elems>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 2)
                    vf_unpack_mxfp2_fast<elems>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 3)
                    vf_unpack_mxfp2_fast2<elems>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (Decoder == 4)
                    vf_unpack_w2_bits<elems>(packed[p].ptr(), nz[z].ptr());
                else
                    vf_unpack_w2_nz<elems, layout::kMxFp2Lut>(packed[p].ptr(), nz[z].ptr());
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
        copy_ub_to_gm(out, nz[nz_slots-1].ptr(), 1, elems, elems);
    }
    if constexpr (not credits)
        notify_intra_block<PIPE_MTE3, 0>(kL1BFull, 0);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

} // namespace deep_gemm::mega_moe
