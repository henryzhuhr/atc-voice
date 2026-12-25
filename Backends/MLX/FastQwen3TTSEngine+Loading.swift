import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN
import Tokenizers

extension FastQwen3TTSEngine {
  // MARK: - Loading

  static func load(
    from modelDir: URL,
    modelConfig: FastQwen3ModelConfig,
    decoderDType: FastDecoderDType,
    enableCompile: Bool,
    compileTalker: Bool = true
  ) async throws -> FastQwen3TTSEngine {
    let fm = FileManager.default
    let tc = modelConfig.talkerConfig

    // 1. Load Talker + CodePredictor weights
    var talkerWeights: [String: MLXArray] = [:]
    let modelFiles = try fm.contentsOfDirectory(at: modelDir, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension == "safetensors" }
    for file in modelFiles {
      let loaded = try MLX.loadArrays(url: file)
      for (k, v) in loaded where k.hasPrefix("talker.") {
        talkerWeights[String(k.dropFirst("talker.".count))] = v
      }
    }

    // Detect model floating dtype from a floating tensor (scales or norms).
    let modelDType: DType =
      talkerWeights.values.first(where: {
        $0.dtype == .bfloat16 || $0.dtype == .float16 || $0.dtype == .float32
      })?.dtype ?? .bfloat16

    let talker = FastTalkerModel(config: tc)
    if let q = modelConfig.quantization {
      let qTuple = (groupSize: q.groupSize, bits: q.bits, mode: QuantizationMode.affine)
      quantize(model: talker) { path, _ in
        guard talkerWeights["\(path).scales"] != nil else { return nil }
        return qTuple
      }
    }
    try talker.update(
      parameters: ModuleParameters.unflattened(talkerWeights.map { ($0.key, $0.value) }),
      verify: .all)
    eval(talker.parameters())
    // Release raw dictionary immediately before loading decoder.
    talkerWeights.removeAll(keepingCapacity: false)

    // 2. Load Tokenizer (requires tokenizer.json; fallback to existing overlay generation handled by BackendMLX)
    let tokenizer = try await AutoTokenizer.from(modelFolder: modelDir)

    // 3. Load Decoder-only Speech Tokenizer (skips 225 MB encoder!)
    let stDir = modelDir.appendingPathComponent("speech_tokenizer", isDirectory: true)
    let stConfigURL = stDir.appendingPathComponent("config.json")
    let stConfigData = try Data(contentsOf: stConfigURL)
    let stConfig = try JSONDecoder().decode(FastTokenizerConfig.self, from: stConfigData)
    let decoder = try FastQwen3SpeechDecoder.load(
      from: stDir,
      config: stConfig.decoderConfig,
      dtype: decoderDType.mlxDType
    )

    return FastQwen3TTSEngine(
      modelConfig: modelConfig,
      tokenizerConfig: stConfig,
      talker: talker,
      decoder: decoder,
      tokenizer: tokenizer,
      decoderDType: decoderDType,
      modelDType: modelDType,
      enableCompile: enableCompile,
      compileTalker: compileTalker
    )
  }

  // MARK: - Prefix KV Cache

  /// Prebuilds invariant `(speaker, language)` prefix KV state for instant per-request reuse.
  func buildPrefixCache(speaker: String, language: String, instruction: String?) -> Int {
    let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
    if let existing = prefixCache[key] { return existing.offset }

    let prefixEmbeds = buildInvariantPrefixEmbeds(
      speaker: speaker, language: language, instruction: instruction)
    let cache = talker.makeCache()
    _ = talker.forward(
      prefixEmbeds, cosTable: talkerCosTable, sinTable: talkerSinTable, cache: cache)
    var snapshot: [(MLXArray, MLXArray)] = []
    var toEval: [MLXArray] = []
    for layerCache in cache {
      let st = layerCache.state
      if st.count == 2 {
        let ks = st[0]
        let vs = st[1]
        snapshot.append((ks, vs))
        toEval.append(ks)
        toEval.append(vs)
      }
    }
    eval(toEval)
    let offset = cache[0].offset
    prefixCache[key] = PrefixCacheEntry(kvStates: snapshot, offset: offset)
    return offset
  }

  func restorePrefixCache(speaker: String, language: String, instruction: String?) -> [any KVCache]
  {
    let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
    let cache = talker.makeCache()
    guard let entry = prefixCache[key], entry.kvStates.count == cache.count else {
      return cache
    }
    for i in 0..<cache.count {
      if let kv = cache[i] as? KVCacheSimple {
        kv.state = [entry.kvStates[i].0, entry.kvStates[i].1]
      }
    }
    return cache
  }

  func buildInvariantPrefixEmbeds(speaker: String, language: String, instruction: String?)
    -> MLXArray
  {
    let tc = modelConfig.talkerConfig
    let chatPrefix = "<|im_start|>assistant\n"
    let roleIds = tokenizer.encode(text: chatPrefix).prefix(3).map { Int32($0) }
    let roleEmbed = talker.textProjection(
      talker.model.textEmbedding(MLXArray(roleIds).reshaped(1, -1)))

    var langId = tc.codecLanguageId[language.lowercased()]
    if let dialect = tc.spkIsDialect[speaker.lowercased()], dialect.isDialect,
      let dName = dialect.dialectName, let dId = tc.codecLanguageId[dName]
    {
      langId = dId
    }
    let codecPrefill: [Int32] =
      if let langId {
        [
          Int32(tc.codecThinkId), Int32(tc.codecThinkBosId), Int32(langId),
          Int32(tc.codecThinkEosId),
        ]
      } else {
        [Int32(tc.codecNothinkId), Int32(tc.codecThinkBosId), Int32(tc.codecThinkEosId)]
      }
    var codecEmbed = talker.model.codecEmbedding(MLXArray(codecPrefill).reshaped(1, -1))
    if let spkId = tc.spkId[speaker.lowercased()]?.intValue {
      let spkEmbed = talker.model.codecEmbedding(MLXArray([Int32(spkId)]).reshaped(1, 1))
      codecEmbed = concatenated(
        [codecEmbed, spkEmbed.asType(codecEmbed.dtype), codecPadEmbed, codecBosEmbed], axis: 1)
    } else {
      codecEmbed = concatenated([codecEmbed, codecPadEmbed, codecBosEmbed], axis: 1)
    }
    let padCount = codecEmbed.dim(1) - 2
    let padEmbeds = broadcast(ttsPadEmbed, to: [1, padCount, ttsPadEmbed.dim(-1)])
    var combined = concatenated([padEmbeds, ttsBosEmbed], axis: 1)
    combined = combined + codecEmbed[0..., ..<(-1), 0...]

    if let instruction, !instruction.isEmpty {
      let instText = "<|im_start|>user\n\(instruction)<|im_end|>\n"
      let instIds = tokenizer.encode(text: instText).map { Int32($0) }
      let instEmbed = talker.textProjection(
        talker.model.textEmbedding(MLXArray(instIds).reshaped(1, -1)))
      return concatenated([instEmbed, roleEmbed, combined], axis: 1)
    }
    return concatenated([roleEmbed, combined], axis: 1)
  }

  func buildVariableTextEmbeds(text: String) -> (MLXArray, Int) {
    let chatText = "<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n"
    let fullIds = tokenizer.encode(text: chatText).map { Int32($0) }
    let start = min(3, fullIds.count)
    let end = max(start, fullIds.count - 5)
    let textIds = Array(fullIds[start..<end])
    let textEmbed = talker.textProjection(
      talker.model.textEmbedding(MLXArray(textIds).reshaped(1, -1)))
    let textAll = concatenated([textEmbed, ttsEosEmbed], axis: 1)
    let textWithCodecPad = textAll + codecPadEmbed
    let bosStep = ttsPadEmbed + codecBosEmbed
    let variable = concatenated([textWithCodecPad, bosStep], axis: 1)
    return (variable, textIds.count)
  }
}
