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
// For the V_MFMA_F32_32x32x8 family that means C/D appear under dtype='f32'
// and are shared between the f16 and bf16 input variants.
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

// V_MFMA_F32_32x32x8 family. Same lane/register layout for f16 and bf16
// inputs because both are 16-bit. 64 lanes hold the full 32x8 A tile (and
// 8x32 B tile) with 4 input registers per lane; the 32x32 accumulator uses
// 16 f32 registers per lane.
//
// Lane mapping (T) for A/C/D: lane bits 0..4 scan the 32-wide contiguous
// dimension (M for A; N for C/D), lane bit 5 jumps the strided dimension
// (K for A, M for C/D) by 4. For B the same pattern is transposed: bits
// 0..4 walk N; bit 5 jumps K by 4.
// Register mapping (R) for A/B: 2 input regs span the remaining 2 bits of
// the K dimension (K=0..3 packed contiguously). For C/D: 4 accumulator regs
// form VGPR groups of 4 contiguous M rows (R0=M+1, R1=M+2) separated by 8
// rows (R2=M+8, R3=M+16); combined with lane bit 5 (M+4), all 32 M rows are
// covered across the 16 registers and 2 lane-halves.
const MFMA_32X32X8_A_ROWS: Array<[label: string, bases: string]> = [
    ['T', '[[1,0],[2,0],[4,0],[8,0],[16,0],[0,4]]'],
    ['R', '[[0,1],[0,2]]'],
];

const MFMA_32X32X8_B_ROWS: Array<[label: string, bases: string]> = [
    ['T', '[[0,1],[0,2],[0,4],[0,8],[0,16],[4,0]]'],
    ['R', '[[1,0],[2,0]]'],
];

const MFMA_32X32X8_CD_ROWS: Array<[label: string, bases: string]> = [
    ['T', '[[0,1],[0,2],[0,4],[0,8],[0,16],[4,0]]'],
    ['R', '[[1,0],[2,0],[8,0],[16,0]]'],
];

export const AMD_PRESET_DEFINITIONS = [
    // V_MFMA_F32_32x32x8F16 — f16 input, f32 accumulator.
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
        rows: MFMA_32X32X8_A_ROWS,
    },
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
        rows: MFMA_32X32X8_B_ROWS,
    },
    // C and D accumulator entries are shared between the f16 and bf16 input
    // variants because both MFMA forms produce an f32 32x32 accumulator.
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
        rows: MFMA_32X32X8_CD_ROWS,
    },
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
        rows: MFMA_32X32X8_CD_ROWS,
    },

    // V_MFMA_F32_32x32x8BF16 — bf16 input, identical lane/register layout
    // to the f16 variant. Only A and B are listed; C/D live under dtype=f32
    // above and cover both input variants.
    {
        name: 'mfma_32x32x8_A_bf16',
        facets: {
            gpuArch: [...GPU_ARCHS_CDNA],
            instruction: 'mfma',
            matrixSize: 'm32n32k8',
            dtype: 'bf16',
            operand: 'A',
        },
        signature: '[T,R] -> [M,K]',
        inputName: 'Hardware Layout',
        rows: MFMA_32X32X8_A_ROWS,
    },
    {
        name: 'mfma_32x32x8_B_bf16',
        facets: {
            gpuArch: [...GPU_ARCHS_CDNA],
            instruction: 'mfma',
            matrixSize: 'm32n32k8',
            dtype: 'bf16',
            operand: 'B',
        },
        signature: '[T,R] -> [K,N]',
        inputName: 'Hardware Layout',
        rows: MFMA_32X32X8_B_ROWS,
    },
] satisfies ComposeLayoutPresetDefinition[];
