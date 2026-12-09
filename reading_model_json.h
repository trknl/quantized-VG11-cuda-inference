#pragma once
#include <vector>
#include <fstream>
#include <string>
#include <map>
#include "json.hpp"

using json = nlohmann::json;

// -------------------------------------------------------------------------------------------
// Op Structs
// -------------------------------------------------------------------------------------------

struct InputSpec
{
    std::vector<int> shape_nhwc;        // logical shape in elements
    int channels_orig = 0;              // channels before padding for alignment
    std::string dtype;                  // logical element type (not the container)
    int bits = 0;                       // bit width of the input quantizer
    bool packed = false;                // false: one value per byte, true: two per byte
    float scale = 0.0f;                 // input quantizer scale
    std::string note;                   // human-readable description of how the values are made
};

struct Conv2dOp
{
    std::string type, name, in, out;
    std::string compute;                // "int4" or "int8": which tensor-core path to use
    int  in_bits = 0;                   // bit width of the input activation
    bool in_signed = false;             // signedness of the input activation
    std::string weight_file, weight_dtype, weight_layout;
    bool weight_packed = false;         // false: one value per byte, true: two per byte
    std::vector<int> weight_shape;      // logical shape in elements {K, R, S, C}
    int  w_bits = 0;
    std::string mult_file, bias_file;
    int  in_channels_orig = 0;
    std::vector<int> stride, padding, dilation;
    std::string out_dtype;              // "uint4" / "uint8" (conv output is always requantized)
    int  act_bits = 0;                  // bit width of the output activation
    int  requant_min = 0, requant_max = 0;
    bool in_packed = false;             // input buffer is packed
    bool out_packed = false;            // output buffer must be written packed
};

struct MaxPoolOp
{
    std::string type, name, in, out;
    std::vector<int> kernel, stride, padding;
    bool in_packed = false;     // input buffer holds two 4-bit values per byte
    bool out_packed = false;    // output buffer holds two 4-bit values per byte
};

struct FlattenOp
{
    std::string type, name, in, out;
    bool in_packed = false;     // input buffer holds two 4-bit values per byte
    bool out_packed = false;    // output buffer holds two 4-bit values per byte
};

struct LinearOp
{
    std::string type, name, in, out;
    std::string compute;                // "int4" or "int8": which tensor-core path to use
    int  in_bits = 0;                   // bit width of the input activation
    bool in_signed = false;             // signedness of the input activation
    std::string weight_file, weight_dtype, weight_layout;
    bool weight_packed = false;         // false: one value per byte, true: two per byte
    std::vector<int> weight_shape;      // logical shape in elements {N_out, K_in}
    int  w_bits = 0;
    std::string mult_file, bias_file;
    int  in_features_orig = 0;
    std::string out_dtype;              // "uint4" / "uint8" / "float32"
    std::string check_file;             // only set for the float32 output layer
    int  act_bits = 0;                  // unused when out_dtype == "float32"
    int  requant_min = 0, requant_max = 0;   // unused when out_dtype == "float32"
    bool in_packed = false;             // input buffer is packed
    bool out_packed = false;            // output buffer must be written packed
};

enum class OpKind { Input, Conv, MaxPool, Linear, Flatten };

struct Layer {
    OpKind kind;
    InputSpec input;
    Conv2dOp conv;
    MaxPoolOp pool;
    FlattenOp flatten;
    LinearOp linear;
};

// -------------------------------------------------------------------------------------------
// Op parsers
// -------------------------------------------------------------------------------------------

InputSpec input_parse(const json& op)
{
    InputSpec in;

    in.shape_nhwc = op.at("shape_nhwc").get<std::vector<int>>();
    in.channels_orig = op.at("channels_orig").get<int>();
    in.dtype = op.at("dtype").get<std::string>();
    in.bits = op.at("bits").get<int>();
    in.scale = op.at("scale").get<float>();

    // optional: absent in format_version 1 manifests
    in.packed = op.value("packed", false);
    in.note = op.value("note", std::string{});

    return in;
}

Conv2dOp conv2d_parse(const json& op)
{
    Conv2dOp c;

    // identity and wiring
    c.type = op.at("type").get<std::string>();
    c.name = op.at("name").get<std::string>();
    c.in = op.at("in").get<std::string>();
    c.out = op.at("out").get<std::string>();

    // compute path and input description
    c.compute = op.at("compute").get<std::string>();
    c.in_bits = op.at("in_bits").get<int>();
    c.in_signed = op.at("in_signed").get<bool>();

    // weights
    c.weight_file = op.at("weight_file").get<std::string>();
    c.weight_dtype = op.at("weight_dtype").get<std::string>();
    c.weight_packed = op.at("weight_packed").get<bool>();
    c.weight_layout = op.at("weight_layout").get<std::string>();
    c.weight_shape = op.at("weight_shape").get<std::vector<int>>();
    c.w_bits = op.at("w_bits").get<int>();

    // requantization constants
    c.mult_file = op.at("mult_file").get<std::string>();
    c.bias_file = op.at("bias_file").get<std::string>();

    // conv geometry
    c.in_channels_orig = op.at("in_channels_orig").get<int>();
    c.stride = op.at("stride").get<std::vector<int>>();
    c.padding = op.at("padding").get<std::vector<int>>();
    c.dilation = op.at("dilation").get<std::vector<int>>();

    // output description
    c.out_dtype = op.at("out_dtype").get<std::string>();
    c.act_bits = op.at("act_bits").get<int>();
    c.requant_min = op.at("requant_min").get<int>();
    c.requant_max = op.at("requant_max").get<int>();

    // packing of the activation buffers
    c.in_packed = op.at("in_packed").get<bool>();
    c.out_packed = op.at("out_packed").get<bool>();

    // ---- consistency checks: fail at parse time, not in a kernel ----
    if (c.compute != "int4" && c.compute != "int8")
        throw std::runtime_error(c.name + ": unknown compute path '" + c.compute + "'");

    const bool int4 = (c.compute == "int4");

    if (int4 && (c.in_bits != 4 || c.w_bits != 4))
        throw std::runtime_error(c.name + ": int4 path needs 4-bit input and 4-bit weights");

    // the exporter packs the input and the weights exactly when the layer runs on int4
    if (c.weight_packed != int4 || c.in_packed != int4)
        throw std::runtime_error(c.name + ": packing flags disagree with the compute path");

    // an output packed as nibbles must hold 4-bit values
    if (c.out_packed && c.act_bits != 4)
        throw std::runtime_error(c.name + ": out_packed requires 4-bit output activations");

    if (c.weight_shape.size() != 4 || c.stride.size() != 2 ||
        c.padding.size() != 2 || c.dilation.size() != 2)
        throw std::runtime_error(c.name + ": malformed weight_shape/stride/padding/dilation");

    // packing runs along C, so C must be even
    if (c.weight_packed && c.weight_shape[3] % 2 != 0)
        throw std::runtime_error(c.name + ": packed weights need an even channel count");

    return c;
}

MaxPoolOp maxpool_parse(const json& op)
{
    MaxPoolOp m;

    m.type = op.at("type").get<std::string>();
    m.name = op.at("name").get<std::string>();
    m.in = op.at("in").get<std::string>();
    m.out = op.at("out").get<std::string>();

    m.kernel = op.at("kernel").get<std::vector<int>>();
    m.stride = op.at("stride").get<std::vector<int>>();
    m.padding = op.at("padding").get<std::vector<int>>();

    // packing of the activation buffers (written by the exporter in format_version 2)
    m.in_packed = op.at("in_packed").get<bool>();
    m.out_packed = op.at("out_packed").get<bool>();

    // ---- consistency checks ----
    if (m.kernel.size() != 2 || m.stride.size() != 2 || m.padding.size() != 2)
        throw std::runtime_error(m.name + ": malformed kernel/stride/padding");

    // maxpool does not change values or bit-width, so the packing cannot change either
    if (m.in_packed != m.out_packed)
        throw std::runtime_error(m.name + ": maxpool input and output packing must match");

    return m;
}

FlattenOp flatten_parse(const json& op)
{
    FlattenOp f;

    f.type = op.at("type").get<std::string>();
    f.name = op.at("name").get<std::string>();
    f.in = op.at("in").get<std::string>();
    f.out = op.at("out").get<std::string>();

    // packing of the activation buffers (written by the exporter in format_version 2)
    f.in_packed = op.at("in_packed").get<bool>();
    f.out_packed = op.at("out_packed").get<bool>();

    // flatten is a pure reshape: it moves no data, so the packing cannot change
    if (f.in_packed != f.out_packed)
        throw std::runtime_error(f.name + ": flatten input and output packing must match");

    return f;
}

LinearOp linear_parse(const json& op)
{
    LinearOp l;

    // identity and wiring
    l.type = op.at("type").get<std::string>();
    l.name = op.at("name").get<std::string>();
    l.in = op.at("in").get<std::string>();
    l.out = op.at("out").get<std::string>();

    // compute path and input description
    l.compute = op.at("compute").get<std::string>();
    l.in_bits = op.at("in_bits").get<int>();
    l.in_signed = op.at("in_signed").get<bool>();

    // weights
    l.weight_file = op.at("weight_file").get<std::string>();
    l.weight_dtype = op.at("weight_dtype").get<std::string>();
    l.weight_packed = op.at("weight_packed").get<bool>();
    l.weight_layout = op.at("weight_layout").get<std::string>();
    l.weight_shape = op.at("weight_shape").get<std::vector<int>>();
    l.w_bits = op.at("w_bits").get<int>();
    l.in_features_orig = op.at("in_features_orig").get<int>();

    // requantization / dequantization constants
    l.mult_file = op.at("mult_file").get<std::string>();
    l.bias_file = op.at("bias_file").get<std::string>();

    // output description
    l.out_dtype = op.at("out_dtype").get<std::string>();

    // optional: only present for some layers
    l.check_file = op.value("check_file", std::string{});
    l.act_bits = op.value("act_bits", 0);
    l.requant_min = op.value("requant_min", 0);
    l.requant_max = op.value("requant_max", 0);

    // packing of the activation buffers
    l.in_packed = op.at("in_packed").get<bool>();
    l.out_packed = op.at("out_packed").get<bool>();

    // ---- consistency checks: fail at parse time, not in a kernel ----
    if (l.compute != "int4" && l.compute != "int8")
        throw std::runtime_error(l.name + ": unknown compute path '" + l.compute + "'");

    const bool int4 = (l.compute == "int4");

    if (int4 && (l.in_bits != 4 || l.w_bits != 4))
        throw std::runtime_error(l.name + ": int4 path needs 4-bit input and 4-bit weights");

    if (l.weight_packed != int4 || l.in_packed != int4)
        throw std::runtime_error(l.name + ": packing flags disagree with the compute path");

    if (l.weight_shape.size() != 2)
        throw std::runtime_error(l.name + ": malformed weight_shape");

    // packing runs along K, so K must be even
    if (l.weight_packed && l.weight_shape[1] % 2 != 0)
        throw std::runtime_error(l.name + ": packed weights need an even K");

    if (l.out_dtype == "float32")
    {
        // final layer: dequantize only, nothing can be packed
        if (l.out_packed)
            throw std::runtime_error(l.name + ": float32 output cannot be packed");
    }
    else
    {
        if (l.out_packed && l.act_bits != 4)
            throw std::runtime_error(l.name + ": out_packed requires 4-bit output activations");
    }

    return l;
}


// -------------------------------------------------------------------------------------------
// Model parser
// -------------------------------------------------------------------------------------------
// every tensor must be written and read with the same packing
inline void validate_packing_chain(const std::vector<Layer>& layers)
{
    std::map<std::string, bool> packed;     // tensor name -> is it packed

    for (const Layer& L : layers)
    {
        std::string name, in, out;
        bool in_p = false, out_p = false;

        switch (L.kind)
        {
        case OpKind::Input:
            packed["input"] = L.input.packed;
            continue;
        case OpKind::Conv:
            name = L.conv.name;    in = L.conv.in;    out = L.conv.out;
            in_p = L.conv.in_packed;    out_p = L.conv.out_packed;    break;
        case OpKind::MaxPool:
            name = L.pool.name;    in = L.pool.in;    out = L.pool.out;
            in_p = L.pool.in_packed;    out_p = L.pool.out_packed;    break;
        case OpKind::Flatten:
            name = L.flatten.name; in = L.flatten.in; out = L.flatten.out;
            in_p = L.flatten.in_packed; out_p = L.flatten.out_packed; break;
        case OpKind::Linear:
            name = L.linear.name;  in = L.linear.in;  out = L.linear.out;
            in_p = L.linear.in_packed;  out_p = L.linear.out_packed;  break;
        }

        if (packed.at(in) != in_p)
            throw std::runtime_error(name + ": reads '" + in + "' as "
                + (in_p ? "packed" : "unpacked") + " but it was written "
                + (packed.at(in) ? "packed" : "unpacked"));

        packed[out] = out_p;
    }
}



std::vector<Layer> parse_model(const std::string& json_file, const std::string& dir)
{
    const std::string path = dir + "/" + json_file;
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }

    json manifest = json::parse(f);          // throws json::parse_error if the file is invalid

    std::vector<Layer> layers;
    Layer input_layer;
    input_layer.kind = OpKind::Input;
    input_layer.input = input_parse(manifest.at("input"));
    layers.push_back(input_layer);

    for (auto& op : manifest.at("ops"))
    {
        std::string type = op.at("type").get<std::string>();
        Layer L;

        if (type == "conv2d")
        {
            L.kind = OpKind::Conv;
            L.conv = conv2d_parse(op);
        }
        else if (type == "maxpool")
        {
            L.kind = OpKind::MaxPool;
            L.pool = maxpool_parse(op);
        }
        else if (type == "flatten")
        {
            L.kind = OpKind::Flatten;
            L.flatten = flatten_parse(op);
        }
        else if (type == "linear")
        {
            L.kind = OpKind::Linear;
            L.linear = linear_parse(op);
        }
        else 
        {
            throw std::runtime_error("unknown op type: " + type);
        }
        layers.push_back(L);
    }

    validate_packing_chain(layers);
    return layers;
    
    return layers;
}

// -------------------------------------------------------------------------------------------
// Tensor map parser
// -------------------------------------------------------------------------------------------

// Tensor shape table (NHWC). Needed because when we build a kernel for a layer,
// we need the shape of its input tensor to define the problem size.
inline std::map<std::string, std::vector<int>> get_tensor_shape_map(const std::vector<Layer>& layers)
{
    std::map<std::string, std::vector<int>> shapes;

    for (const Layer& L : layers)
    {
        switch (L.kind)
        {
        case OpKind::Input:
        {
            shapes["input"] = L.input.shape_nhwc;                    // {N, H, W, Cpadded}
            break;
        }

        case OpKind::Conv:
        {
            const Conv2dOp& c = L.conv;
            const std::vector<int>& s = shapes.at(c.in);             // {N, H, W, C}

            // weight_shape = {K, R, S, Cpadded}
            const int K = c.weight_shape[0];
            const int R = c.weight_shape[1];
            const int S = c.weight_shape[2];

            const int P = (s[1] + 2 * c.padding[0] - c.dilation[0] * (R - 1) - 1) / c.stride[0] + 1;
            const int Q = (s[2] + 2 * c.padding[1] - c.dilation[1] * (S - 1) - 1) / c.stride[1] + 1;

            shapes[c.out] = { s[0], P, Q, K };                       // {N, P, Q, K}
            break;
        }

        case OpKind::MaxPool:
        {
            const MaxPoolOp& p = L.pool;
            const std::vector<int>& s = shapes.at(p.in);             // {N, H, W, C}

            const int P = (s[1] + 2 * p.padding[0] - p.kernel[0]) / p.stride[0] + 1;
            const int Q = (s[2] + 2 * p.padding[1] - p.kernel[1]) / p.stride[1] + 1;

            shapes[p.out] = { s[0], P, Q, s[3] };                    // channels unchanged
            break;
        }

        case OpKind::Flatten:
        {
            const FlattenOp& f = L.flatten;
            const std::vector<int>& s = shapes.at(f.in);

            // Stored as {N, 1, 1, H*W*C}. Matches the exporter's NHWC flatten
            // (only valid order-wise because H = W = 1 at this point in VGG11).
            shapes[f.out] = { s[0], 1, 1, s[1] * s[2] * s[3] };
            break;
        }

        case OpKind::Linear:
        {
            const LinearOp& l = L.linear;
            const std::vector<int>& s = shapes.at(l.in);

            // weight_shape = {N_out, K_in (padded)}
            if (s[1] * s[2] * s[3] != l.weight_shape[1])
                throw std::runtime_error("linear '" + l.name + "': input features "
                    + std::to_string(s[1] * s[2] * s[3]) + " != weight K "
                    + std::to_string(l.weight_shape[1]));

            shapes[l.out] = { s[0], 1, 1, l.weight_shape[0] };       // {N, 1, 1, N_out}
            break;
        }
        }
    }

    return shapes;
}