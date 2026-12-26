import Foundation

/// Inspect headers only. Reading every weight byte for a digest would prime the disk cache
/// inside the cold-start measurement. The run inventory can hash entire files separately.
struct MLXWeightHeader: Decodable {
  let shape: [Int]
  let dtype: String
  let dataOffsets: [UInt64]
  enum CodingKeys: String, CodingKey {
    case shape, dtype
    case dataOffsets = "data_offsets"
  }
}

func weightHeaders(in directory: URL) throws -> [String: MLXWeightHeader] {
  let files = try FileManager.default.contentsOfDirectory(
    at: directory, includingPropertiesForKeys: nil
  )
  .filter { $0.pathExtension == "safetensors" }
  var result: [String: MLXWeightHeader] = [:]
  for file in files {
    func invalid(_ reason: String) -> MLXBackendError {
      .invalidModelDirectory(path: file.path, reason: reason)
    }
    let handle = try FileHandle(forReadingFrom: file)
    defer { try? handle.close() }
    let size = try handle.seekToEnd()
    try handle.seek(toOffset: 0)
    guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else {
      throw invalid("incomplete safetensors header")
    }
    let length = UInt64(littleEndian: prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
    guard length > 0, length <= 100_000_000, length + 8 < size,
      let header = try handle.read(upToCount: Int(length)),
      var object = try JSONSerialization.jsonObject(with: header) as? [String: Any]
    else { throw invalid("invalid safetensors header or truncated file") }
    object.removeValue(forKey: "__metadata__")
    let tensors = try JSONDecoder().decode(
      [String: MLXWeightHeader].self, from: JSONSerialization.data(withJSONObject: object))
    for (key, tensor) in tensors {
      let offsets = tensor.dataOffsets
      guard offsets.count == 2, offsets[0] <= offsets[1], offsets[1] <= size - 8 - length,
        result.updateValue(tensor, forKey: key) == nil
      else { throw invalid("duplicate or truncated tensor \(key)") }
    }
  }
  guard !result.isEmpty else {
    throw MLXBackendError.invalidModelDirectory(path: directory.path, reason: "no safetensors")
  }
  return result
}

extension CheckpointProbe {
  func verifyWeights(at directory: URL) throws -> [String: String] {
    func invalid(_ reason: String) -> MLXBackendError {
      .invalidModelDirectory(path: directory.path, reason: reason)
    }
    let model = try weightHeaders(in: directory)
    let speechDir = directory.appendingPathComponent("speech_tokenizer", isDirectory: true)
    let speech = try weightHeaders(in: speechDir)
    let config = try Data(contentsOf: speechDir.appendingPathComponent("config.json"))
    guard let tokenizer = try JSONSerialization.jsonObject(with: config) as? [String: Any],
      tokenizer["model_type"] as? String == "qwen3_tts_tokenizer_12hz",
      tokenizer["output_sample_rate"] as? Int == MLXBackendInfo.expectedSampleRate,
      tokenizer["decode_upsample_rate"] as? Int == MLXBackendInfo.samplesPerFrame,
      let decoder = tokenizer["decoder_config"] as? [String: Any],
      decoder["num_quantizers"] as? Int == 16,
      let decoderType = speech["decoder.decoder.0.conv.weight"]?.dtype
    else { throw invalid("expected 24 kHz, 1920 samples/frame and a 16-codebook decoder") }
    if ttsModelType == "base" {
      guard tokenizer["encoder_config"] as? [String: Any] != nil,
        tokenizer["input_sample_rate"] as? Int == MLXBackendInfo.expectedSampleRate,
        tokenizer["encoder_valid_num_quantizers"] as? Int == 16,
        speech.keys.contains(where: { $0.hasPrefix("encoder.") || $0.hasPrefix("encoder_model.") }),
        model.keys.contains(where: { $0.split(separator: ".").contains("speaker_encoder") })
      else { throw invalid("Base checkpoint lacks the speech or speaker encoder") }
    }

    guard let norm = model["talker.model.norm.weight"], norm.shape == [hiddenSize],
      let query = model["talker.model.layers.0.self_attn.q_proj.weight"], query.shape.count == 2
    else { throw invalid("talker tensors disagree with hidden_size") }
    let packed = model.filter { $0.key.hasPrefix("talker.") && $0.value.dtype == "U32" }
    if let bits = quantizationBits, let group = quantizationGroupSize {
      guard query.dtype == "U32", query.shape[1] == hiddenSize / (32 / bits) else {
        throw invalid("packed q_proj columns disagree with declared \(bits)-bit weights")
      }
      for (key, tensor) in packed {
        let base = key.dropLast(".weight".count)
        guard key.hasSuffix(".weight"), tensor.shape.count == 2,
          let scales = model[base + ".scales"], scales.shape.count == 2,
          tensor.shape[0] == scales.shape[0], tensor.shape[1] > 0,
          tensor.shape[1] <= Int.max / 8, scales.shape[1] > 0, scales.shape[1] <= Int.max / group,
          tensor.shape[1] * (32 / bits) == scales.shape[1] * group,
          model[base + ".biases"]?.shape == scales.shape
        else { throw invalid("inconsistent affine packing or missing scales/biases for \(key)") }
      }
    } else if !packed.isEmpty || query.shape[1] != hiddenSize {
      throw invalid("packed weights with no matching quantization declaration")
    }
    return [
      "quantization_verified": "safetensors U32 packing, scales, biases and q_proj input width",
      "talker_packed_tensors": String(packed.count),
      "talker_norm_dtype": norm.dtype,
      "speech_decoder_checkpoint_dtype": decoderType,
      "speech_codec_samples_per_frame": String(MLXBackendInfo.samplesPerFrame),
    ]
  }
}
