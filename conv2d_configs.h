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

struct Int8ToInt32OpConfig {
    using ElementInputA = int8_t;       // data type of input tensor A (how they are stored in memory)
    using ElementInputB = int8_t;       // data type of input tensor B (how they are stored in memory)
    using ElementC = int32_t;           // data type of the output tensor D and also of the source tensor C (how they are stored in memory)  
    using ElementAccumulator = int32_t; // data type of accumulator (how they are stored in registers)
    using ElementCompute = float;       // the data type in which epilogue does its arithmetic

    using LayoutInputA = cutlass::layout::TensorNHWC; // memory layout of input tensor A
    using LayoutInputB = cutlass::layout::TensorNHWC; // memory layout of input tensor B
    using LayoutC = cutlass::layout::TensorNHWC;      // memory layout of output tensor D and source tensor C

    using MMAOp = cutlass::arch::OpClassTensorOp;     // the kind of matrix multiply operation (SIMT, TensorOp, etc.)
    using SmArch = cutlass::arch::Sm80;               // the target GPU architecture (Ampere, compute capability 8.6)

    using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 64>;
    using WarpShape = cutlass::gemm::GemmShape<64, 64, 64>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
    using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    static constexpr int NumStages = 3;


    // Access granularity/alignment in elements.
    // With INT8, 4 elements occupy 4 bytes (32 bits).

    // for INT8 operands, the defacult is 128-bit access
    // 128 bits / 8 bits per element = 16 elements
    // this is a 16 element access but according to this configuration 
    // the input has 4 channels. 

    // the allignment values are in elements, for INT8,
    // 4 elements x 8 bits = 32 bits
    static constexpr int AlignmentA = 4;
    static constexpr int AlignmentB = 4;


    // these lines define what type of operations cutlass applies to the convolution's 
    // accumulated results before writing them to the output tensor
    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        ElementC, 128 / cutlass::sizeof_bits<ElementC>::value,
        ElementAccumulator, ElementCompute>;


    // The activation type produced after this operation's postprocessing.
    //using ElementActivationOutput = int8_t;

    // The layout of the activation output.
    //using LayoutActivationOutput = cutlass::layout::TensorNHWC;
};

struct UInt8Int8ToInt32OpConfig {
    using ElementInputA = uint8_t;      // unsigned post-ReLU activations (0..255)
    using ElementInputB = int8_t;       // signed weights, unchanged
    using ElementC = int32_t;
    using ElementAccumulator = int32_t;
    using ElementCompute = float;

    using LayoutInputA = cutlass::layout::TensorNHWC; // memory layout of input tensor A
    using LayoutInputB = cutlass::layout::TensorNHWC; // memory layout of input tensor B
    using LayoutC = cutlass::layout::TensorNHWC;      // memory layout of output tensor D and source tensor C

    using MMAOp = cutlass::arch::OpClassTensorOp;     // the kind of matrix multiply operation (SIMT, TensorOp, etc.)
    using SmArch = cutlass::arch::Sm80;               // the target GPU architecture (Ampere, compute capability 8.6)

    using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 64>;
    using WarpShape = cutlass::gemm::GemmShape<64, 64, 64>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
    using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    static constexpr int NumStages = 3;

    static constexpr int AlignmentA = 16;   // C = 64..512, divisible by 16
    static constexpr int AlignmentB = 16;

    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        ElementC, 128 / cutlass::sizeof_bits<ElementC>::value,
        ElementAccumulator, ElementCompute>;
};

struct UInt4Int4ToInt32OpConfig {
    using ElementInputA = cutlass::uint4b_t;   // unsigned post-ReLU activations (0..15), packed
    using ElementInputB = cutlass::int4b_t;    // signed weights (-8..7), packed
    using ElementC = int32_t;
    using ElementAccumulator = int32_t;
    using ElementCompute = float;

    using LayoutInputA = cutlass::layout::TensorNHWC;
    using LayoutInputB = cutlass::layout::TensorNHWC;
    using LayoutC = cutlass::layout::TensorNHWC;

    using MMAOp = cutlass::arch::OpClassTensorOp;
    using SmArch = cutlass::arch::Sm80;

    // int4 instruction is 16x8x64, so the K extent of the tiles doubles compared to int8
    using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 128>;
    using WarpShape = cutlass::gemm::GemmShape<64, 64, 128>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;
    using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    static constexpr int NumStages = 3;

    // alignment is in ELEMENTS: 128-bit access = 32 int4 elements.
    // C = 64..512 is divisible by 32, so the full-width access is fine.
    static constexpr int AlignmentA = 32;
    static constexpr int AlignmentB = 32;

    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        ElementC, 128 / cutlass::sizeof_bits<ElementC>::value,
        ElementAccumulator, ElementCompute>;

    // new: the math op becomes a config member (see below)
    using MathOp = cutlass::arch::OpMultiplyAdd;
};


// defining a convolution kernel using CUTLASS's default conv2d fprop kernel with the specified configuration
template <typename Cfg>
struct ConvKernel
{
    using Kernel =
        typename cutlass::conv::kernel::DefaultConv2dFprop<
        typename Cfg::ElementInputA,
        typename Cfg::LayoutInputA,

        typename Cfg::ElementInputB,
        typename Cfg::LayoutInputB,

        typename Cfg::ElementC,
        typename Cfg::LayoutC,

        typename Cfg::ElementAccumulator,
        typename Cfg::MMAOp,
        typename Cfg::SmArch,

        typename Cfg::ThreadblockShape,
        typename Cfg::WarpShape,
        typename Cfg::InstructionShape,

        typename Cfg::EpilogueOp,
        typename Cfg::Swizzle,

        Cfg::NumStages,
        cutlass::arch::OpMultiplyAddSaturate,

        cutlass::conv::IteratorAlgorithm::kOptimized,
        cutlass::conv::StrideSupport::kStrided,

        Cfg::AlignmentA,
        Cfg::AlignmentB
        > ::Kernel;

    using Op =
        cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

// conv_kernel_config<Int8ToInt32OpConfig> use this to set the configuration 

template <typename Cfg> // for instance, Int8ToInt32OpConfig
struct conv_kernel_config
{
    using Operation = typename ConvKernel<Cfg>::Op;
    using Operation = typename ConvKernel<Cfg>::Op;
};



