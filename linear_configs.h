#pragma once

#include <cstdint>
#include <iostream>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/mma.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"

#include "cutlass/gemm/device/gemm.h"



template <int EpilogueAlign>   // 4 when N_out % 4 == 0, 2 for N_out = 10
struct Uint8ToInt32LinearOpConfig
{
    using ElementInputA = uint8_t;
    using ElementInputB = int8_t;
    using ElementC = int32_t;
    using ElementAccumulator = int32_t;
    using ElementCompute = float;

    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;

    using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 64>;
    using WarpShape = cutlass::gemm::GemmShape<64, 64, 64>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;

    static constexpr int AlignmentA = 16;
    static constexpr int AlignmentB = 16;
    static constexpr int kEpilogueAlign = EpilogueAlign;

    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        ElementC, EpilogueAlign, ElementAccumulator, ElementCompute>;

    using Gemm = cutlass::gemm::device::Gemm<
        ElementInputA, LayoutA, ElementInputB, LayoutB, ElementC, LayoutC, ElementAccumulator,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        ThreadblockShape, WarpShape, InstructionShape, EpilogueOp,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        3, AlignmentA, AlignmentB>;
};

template <int EpilogueAlign>
struct UInt4Int4LinearOpConfig
{
    using ElementInputA = cutlass::uint4b_t;   // packed post-ReLU activations
    using ElementInputB = cutlass::int4b_t;    // packed weights
    using ElementC = int32_t;
    using ElementAccumulator = int32_t;
    using ElementCompute = float;

    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;   // [N_out][K] row-major in memory
    using LayoutC = cutlass::layout::RowMajor;

    using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 128>;
    using WarpShape = cutlass::gemm::GemmShape<64, 64, 128>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;

    static constexpr int AlignmentA = 32;      // 128-bit access = 32 int4 elements
    static constexpr int AlignmentB = 32;
    static constexpr int kEpilogueAlign = EpilogueAlign;

    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        ElementC, EpilogueAlign, ElementAccumulator, ElementCompute>;

    using Gemm = cutlass::gemm::device::Gemm<
        ElementInputA, LayoutA, ElementInputB, LayoutB, ElementC, LayoutC, ElementAccumulator,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        ThreadblockShape, WarpShape, InstructionShape, EpilogueOp,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        3, AlignmentA, AlignmentB>;
};