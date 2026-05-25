import { GPU_ARCHS_CDNA } from './gpu-archs.js';
import type { ComposeLayoutPresetDefinition } from './types.js';

// AMD CDNA MFMA preset family. Mirrors the NVIDIA family files (`mma.ts`,
// `wgmma.ts`, ...) in shape and conventions so contributors who know one ISA
// can read the other without re-learning the catalog structure.
//
// Like the NVIDIA files, this file is intentionally data-heavy and light on
// control flow: MFMA layout coverage is extended by adding preset rows here,
// not by changing preset filtering or widget logic. The model layer reads the
// facets below and automatically derives the visible selector fields, option
// lists, and unique-selection matching.
//
// Notation conventions copied from mma.ts:
// `T` means thread (lane) bits inside one 64-lane wave.
// `R` means per-thread register bits.
// `M`, `N`, and `K` are the logical matrix axes named in the instruction.
// C and D accumulator rows remain separate even when their basis rows are
// equal, because they are distinct selector outcomes in the UI.
// A/B operand entries carry the input dtype; C/D entries carry the
// accumulator dtype. This matches how MMA b8/s32 entries are split in mma.ts.
//
// SKELETON STATUS:
// Only one matrix-size group is wired up here: `mfma_32x32x8_f16`
// (V_MFMA_F32_32x32x8F16). It exists so the AMD family has an end-to-end
// catalog entry that exercises the preset widget, parser, and uniqueness
// invariants. The basis rows are PLACEHOLDERS chosen to give the correct
// output-tile shape so the parser produces a 32x8 (A) / 8x32 (B) / 32x32
// (C, D) tensor and the catalog tests pass. They are NOT the verified AMD
// MFMA lane/register mapping. Replace them with values derived from the
// authoritative sources before this entry should be considered shippable:
//   - upstream Triton third_party/amd MFMA encoding (see
//     `third_party/amd/lib/TritonAMDGPUTransforms/AccelerateAMDMatmul.cpp`
//     and the MFMA encoding attributes in
//     `third_party/amd/include/Dialect/TritonAMDGPU/`).
//   - AMD CDNA ISA Reference, Matrix Core sections (V_MFMA_*).
//
// Adding more matrix-size groups:
// 1. Pick a (matrixSize, input dtype) and add one entry per operand (A, B,
//    C, D). Keep entries ordered by (matrixSize, dtype, operand).
// 2. Choose the broadest correct gpuArch set; reuse `GPU_ARCHS_CDNA` for
//    shapes that exist on MI200+ and `GPU_ARCHS_CDNA_MI300_PLUS` for shapes
//    that only exist on MI300+ (e.g. fp8 MFMA variants).
// 3. Sanity-check the bit counts: total basis vectors across T+R for one
//    operand must equal log2(prod(output_dims)).
// 4. Run `npm run test --workspace @tensor-viz/viewer-demo` to confirm the
//    new selectors are unique and resolvable.

export const AMD_PRESET_DEFINITIONS = [
    // V_MFMA_F32_32x32x8F16 — A operand.
    // Logical tile: 32x8 f16. Distributed across one wave64 plus 4 f16
    // registers per lane (64 lanes * 4 regs = 256 elements = 32 * 8).
    // Bit budget: log2(32) + log2(8) = 5 + 3 = 8 output bits, split across
    // 6 T bits + 2 R bits.
    {
        name: 'mfma_32x32x8_A_f16',
        facets: {
            gpuArch: [...GPU_ARCHS_CDNA],
            instruction: 'mfma',
            matrixSize: 'm32n32k8',
            dtype: 'f16',
            operand: 'A',
        },
        signature: '[T,R] -> [M,K]',
        inputName: 'Hardware Layout',
        comments: [
            'V_MFMA_F32_32x32x8F16 A operand. Wave64 holds the full 32x8 A tile with 4 f16 registers per lane.',
            'PLACEHOLDER bases: output shape is correct but the lane/register assignment is NOT the real AMD MFMA mapping.',
            'TODO: replace T and R rows with the verified mapping from Triton third_party/amd or AMD CDNA ISA tables.',
        ],
        rows: [
            // TODO: real T = lane-bit -> (M, K) for V_MFMA_F32_32x32x8F16 A operand.
            ['T', '[[1,0],[2,0],[4,0],[8,0],[16,0],[0,1]]'],
            // TODO: real R = register-bit -> (M, K) for V_MFMA_F32_32x32x8F16 A operand.
            ['R', '[[0,2],[0,4]]'],
        ],
    },

    // V_MFMA_F32_32x32x8F16 — B operand.
    // Logical tile: 8x32 f16. Same bit budget as A (8 bits, 6 T + 2 R) but
    // mapped to [K, N] instead of [M, K].
    {
        name: 'mfma_32x32x8_B_f16',
        facets: {
            gpuArch: [...GPU_ARCHS_CDNA],
            instruction: 'mfma',
            matrixSize: 'm32n32k8',
            dtype: 'f16',
            operand: 'B',
        },
        signature: '[T,R] -> [K,N]',
        inputName: 'Hardware Layout',
        comments: [
            'V_MFMA_F32_32x32x8F16 B operand. Wave64 holds the full 8x32 B tile with 4 f16 registers per lane.',
            'PLACEHOLDER bases: output shape is correct but the lane/register assignment is NOT the real AMD MFMA mapping.',
            'TODO: replace T and R rows with the verified mapping from Triton third_party/amd or AMD CDNA ISA tables.',
        ],
        rows: [
            // TODO: real T = lane-bit -> (K, N) for V_MFMA_F32_32x32x8F16 B operand.
            ['T', '[[1,0],[2,0],[4,0],[0,1],[0,2],[0,4]]'],
            // TODO: real R = register-bit -> (K, N) for V_MFMA_F32_32x32x8F16 B operand.
            ['R', '[[0,8],[0,16]]'],
        ],
    },

    // V_MFMA_F32_32x32x8F16 — C accumulator (f32 inputs).
    // Logical tile: 32x32 f32. 64 lanes * 16 accumulator registers per lane
    // = 1024 elements = 32 * 32.
    // Bit budget: log2(32) + log2(32) = 5 + 5 = 10 output bits, split across
    // 6 T bits + 4 R bits.
    {
        name: 'mfma_32x32x8_C_f32',
        facets: {
            gpuArch: [...GPU_ARCHS_CDNA],
            instruction: 'mfma',
            matrixSize: 'm32n32k8',
            dtype: 'f32',
            operand: 'C',
        },
        signature: '[T,R] -> [M,N]',
        inputName: 'Hardware Layout',
        comments: [
            'V_MFMA_F32_32x32x8F16 accumulator (C). 16 f32 accumulator registers per lane across wave64.',
            'PLACEHOLDER bases: output shape is correct but the lane/register assignment is NOT the real AMD MFMA mapping.',
            'TODO: replace T and R rows with the verified mapping; mind the 4-row VGPR groups that real MFMA accumulators use.',
        ],
        rows: [
            // TODO: real T = lane-bit -> (M, N) for V_MFMA_F32_32x32x8F16 accumulator.
            ['T', '[[1,0],[2,0],[4,0],[8,0],[16,0],[0,1]]'],
            // TODO: real R = register-bit -> (M, N) for V_MFMA_F32_32x32x8F16 accumulator.
            ['R', '[[0,2],[0,4],[0,8],[0,16]]'],
        ],
    },

    // V_MFMA_F32_32x32x8F16 — D output. Same shape and (in practice) same
    // basis as C. Kept as a separate selector outcome so the UI matches the
    // instruction's nominal (A, B, C, D) operand set.
    {
        name: 'mfma_32x32x8_D_f32',
        facets: {
            gpuArch: [...GPU_ARCHS_CDNA],
            instruction: 'mfma',
            matrixSize: 'm32n32k8',
            dtype: 'f32',
            operand: 'D',
        },
        signature: '[T,R] -> [M,N]',
        inputName: 'Hardware Layout',
        comments: [
            'V_MFMA_F32_32x32x8F16 output (D). Mirrors the C accumulator layout for this instruction.',
            'PLACEHOLDER bases: output shape is correct but the lane/register assignment is NOT the real AMD MFMA mapping.',
            'TODO: replace T and R rows with the verified mapping; usually identical to the C entry above.',
        ],
        rows: [
            // TODO: real T = lane-bit -> (M, N) for V_MFMA_F32_32x32x8F16 output.
            ['T', '[[1,0],[2,0],[4,0],[8,0],[16,0],[0,1]]'],
            // TODO: real R = register-bit -> (M, N) for V_MFMA_F32_32x32x8F16 output.
            ['R', '[[0,2],[0,4],[0,8],[0,16]]'],
        ],
    },
] satisfies ComposeLayoutPresetDefinition[];
