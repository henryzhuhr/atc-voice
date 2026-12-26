import MLX
import MLXNN

extension FastTalkerModel {
  /// Run once after strict checkpoint loading, before prefix prefill or graph tracing.
  func fuseProjections(_ target: FastQwen3Target) throws {
    if target.includesCP {
      try fuseLayers(codePredictor.model.layers, path: "talker.code_predictor.model.layers")
    }
    if target.includesTalker {
      try fuseLayers(model.layers, path: "talker.model.layers")
    }
  }

  private func fuseLayers(_ layers: [FastTalkerDecoderLayer], path: String) throws {
    guard !layers.isEmpty else {
      throw MLXBackendError.missingComponent("fast_fuse_projections requires nonempty \(path)")
    }
    for (index, layer) in layers.enumerated() {
      try fusePackedRows(
        layer.selfAttn, into: "q_proj", with: ["k_proj", "v_proj"],
        path: "\(path).\(index).self_attn")
      try fusePackedRows(
        layer.mlp, into: "gate_proj", with: ["up_proj"], path: "\(path).\(index).mlp")
    }
  }
}

/// Affine groups run across input columns. Joining complete output rows preserves
/// the packed UInt32 words, scales and offsets without a dequantize/quantize cycle.
private func fusePackedRows(
  _ owner: Module, into firstKey: String, with otherKeys: [String], path: String
) throws {
  let children = owner.children()
  let parts = try ([firstKey] + otherKeys).map { key -> QuantizedLinear in
    guard let part = children[unwrapping: key] as? QuantizedLinear,
      part.mode == .affine, part.groupSize == 64, [4, 8].contains(part.bits),
      part.globalScale == nil, part.weight.dtype == .uint32, part.weight.ndim == 2,
      part.weight.dim(0) > 0, part.weight.dim(1) > 0,
      [.float16, .bfloat16, .float32].contains(part.scales.dtype),
      part.scales.shape == [part.weight.dim(0), part.weight.dim(1) * (32 / part.bits) / 64],
      part.weight.dim(1) * (32 / part.bits) % 64 == 0,
      part.biases?.shape == part.scales.shape, part.biases?.dtype == part.scales.dtype,
      part.bias == nil || part.bias?.shape == [part.weight.dim(0)]
    else {
      throw MLXBackendError.invalidConfiguration(
        "fast_fuse_projections needs 4/8-bit affine group_size=64 at \(path).\(key)")
    }
    return part
  }
  let first = parts[0]
  guard parts.dropFirst().allSatisfy({
    $0.bits == first.bits && $0.weight.dim(1) == first.weight.dim(1)
      && $0.scales.dtype == first.scales.dtype && $0.bias?.dtype == first.bias?.dtype
  }) else {
    throw MLXBackendError.invalidConfiguration(
      "fast_fuse_projections found incompatible projections at \(path)")
  }

  // The optional linear bias is distinct from the per-group affine offsets.
  let bias = parts.compactMap(\.bias)
  let fused = QuantizedLinear(
    weight: concatenated(parts.map(\.weight), axis: 0),
    bias: bias.isEmpty ? nil : concatenated(bias, axis: 0),
    scales: concatenated(parts.map(\.scales), axis: 0),
    biases: concatenated(parts.compactMap(\.biases), axis: 0),
    groupSize: first.groupSize, bits: first.bits, mode: first.mode)

  // Materialize one group at a time so lazy concatenation cannot retain all source
  // tensors. update(modules:) also refreshes MLXNN's cached module references.
  eval(fused.parameters())
  var updates = ModuleChildren(values: [firstKey: .value(fused)])
  for key in otherKeys { updates[key] = .some(.none) }
  try owner.update(modules: updates, verify: .noUnusedKeys)
}
