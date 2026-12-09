### Tensor allocation for a convolution layer

Each convolution layer is wrapped in a `conv2d_kernel<Cfg>` object. The template parameter `Cfg` fixes the element types, tile shapes and memory alignment, and the pipeline builder picks it per layer from `model.json` (compute path and input signedness). When the object is constructed, it validates the layer, computes the CUTLASS problem size from the layer's input shape and filter shape, and allocates its tensors with `cutlass::HostTensor`, which owns one host buffer and one device buffer per tensor. All tensors use a densely packed NHWC layout.

| Config | A (input) | B (weights) | Used for |
|---|---|---|---|
| `Int8ToInt32OpConfig` | int8 | int8 | First layer (signed input), alignment 4 |
| `UInt8Int8ToInt32OpConfig` | uint8 | int8 | w8a8 layers after a ReLU |
| `UInt4Int4ToInt32OpConfig` | uint4, packed | int4, packed | w4a4 layers |

**Construction steps**

1. **Validate against the manifest.** The bit widths, signedness, `packed` flags, compute path (`int4`/`int8`) and the `KRSC` weight layout from `model.json` must match the config. A mismatch throws an error.
2. **Compute the problem size.** N, H, W and C come from the input tensor's entry in the shape map. K, R, S and C come from the weight shape, where C is already padded. Padding, stride and dilation come from the manifest. CUTLASS derives the output size (P, Q).
3. **Validate the problem.** C must be a multiple of the operand alignment (4, 16 or 32 elements), K must be a multiple of the epilogue width, and the shape map's output shape must equal CUTLASS's output extent.
4. **Allocate tensors** (B, C, D) with `HostTensor`.
5. **Fill host tensors.** The weight file size is checked against the expected number of bytes, the weights are read in, C and D are zeroed, and B and C are copied to the device.

| Tensor | Meaning | Type | Size, first layer (3→64, 32×32) | Size, int4 layer (512→512, 4×4) | Notes |
|---|---|---|---|---|---|
| **A** | Input activations | int8 / uint8, or uint4 packed | 1×32×32×4 int8 (4,096 B) | 1×4×4×512 uint4 (8,192 values, 4,096 B) | Not allocated by the class. It is passed to `run()` as a raw device pointer, so a layer reads the previous layer's output without a copy. The input has 3 real channels, padded to 4. |
| **B** | Weights | int8, or int4 packed | 64×3×3×4 (K×R×S×C), 2,304 B | 512×3×3×512, 2,359,296 values, 1,179,648 B | Read from the exported weight file, then copied to the device. Packed two values per byte along C for int4. |
| **C** | Epilogue source | INT32 | 1×32×32×64, 65,536 values (256 KiB) | 1×4×4×512, 8,192 values (32 KiB) | Filled with zeros. CUTLASS computes `D = alpha * accumulator + beta * C`, and with `beta = 0` it contributes nothing. |
| **D** | Raw accumulators | INT32 | 1×32×32×64, 65,536 values (256 KiB) | 1×4×4×512, 8,192 values (32 KiB) | Written by the CUTLASS kernel on the GPU. It is the input of the requantization kernel. |

(The byte counts follow from the shapes. Linear layers are similar but use plain device buffers instead of `HostTensor`: weights as raw bytes, packed for int4, and an INT32 output.)

**Data flow.** The CUTLASS kernel reads A and B and writes the exact INT32 accumulators to D. A separate GPU kernel then applies the per-channel multiplier `s_x·s_w[k]/s_y` and bias `b[k]/s_y` (both folded at export time and loaded from files), rounds to nearest even, and clamps to `[requant_min, requant_max]`. Setting the lower bound to 0 fuses the ReLU. The result is uint8, or two uint4 values per byte when the next layer runs on the int4 path, and it becomes the next layer's tensor A. D and the activation buffers stay in device memory between layers. The last linear layer skips the requantization and a dequantization kernel produces float logits.

**Verification.** There is no CPU reference tensor in the class. Correctness is checked by comparing each layer's output against golden files exported from the Brevitas model, either per layer with golden inputs or through the whole chain.

**Memory and overhead notes.**
- C is allocated for every layer but is never read, because `beta = 0`. Passing D as the source would remove it. This is an optional cleanup.
- `run()` currently calls `can_implement`, `initialize` and the workspace allocation on every call. Moving them into a one-time setup step would remove the per-call host overhead, but doesn't change the results.

```mermaid
flowchart LR
    A["A: input activations<br/>uint8 / int8, or packed uint4<br/>owned outside the class"] --> K
    B["B: weights, KRSC<br/>int8 or packed int4<br/>read from weight file"] --> K
    C["C: epilogue source<br/>zeros, unused when β=0"] -.-> K
    K["CUTLASS implicit-GEMM conv<br/>D = α·acc + β·C"] --> D["D: raw accumulators<br/>INT32, NHWC"]
    D --> R["Requantize kernel<br/>round, clamp, ReLU via q_min"]
    M["mult and bias per channel<br/>float, from export files"] --> R
    R --> N["Next layer input<br/>uint8 or packed uint4"]

    classDef used fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef unused fill:#F1EFE8,stroke:#5F5E5A,color:#444441,stroke-dasharray:4 3
    classDef neutral fill:#ffffff,stroke:#5F5E5A,color:#2C2C2A
    class A,B,D,N used
    class C unused
    class K,R,M neutral
```

**How the tensors fit together.** Input activations (tensor A) are allocated outside the convolution class and passed to `run()`, so each layer can read the previous layer's output without copying it. Inside the class, the wrapper allocates the weights (B), an epilogue source tensor (C, filled with zeros and never changed), and the raw output (D). Depending on the layer's configuration, activations and weights are 8-bit values or packed 4-bit values, but the tensor cores always accumulate in INT32, so D holds INT32 values. The CUTLASS kernel reads A and B and writes D. A separate GPU requantization kernel then applies the per-channel multiplier and bias, rounds to nearest even, applies ReLU and clamps to the next layer's range. Its output, packed two values per byte when the next layer is int4, is the next layer's input tensor A.
