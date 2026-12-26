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
    reference: MLXReference?,
    decoderDType: FastDecoderDType,
    enableCompile: Bool,
    compileTalker: Bool = true,
    captureWeights: FastQwen3Target = .none,
    fuseProjections: FastQwen3Target = .none,
    compactPrefix: Bool = false,
    ropeView: Bool = false
  ) async throws -> FastQwen3TTSEngine {
    let fm = FileManager.default
    let tc = modelConfig.talkerConfig
    guard (modelConfig.ttsModelType == "base") == (reference != nil) else {
      throw MLXBackendError.invalidConfiguration("Fast Base requires reference conditioning")
    }
    guard tc.codePredictorConfig.numCodeGroups == tc.numCodeGroups else {
      throw MLXBackendError.missingComponent("Talker and code predictor codebook counts differ")
    }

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

    // Dictionary iteration order is randomized. Resolve the precision from a known
    // floating tensor so mixed checkpoints cannot change RoPE precision between runs.
    guard let modelDType = talkerWeights["model.norm.weight"]?.dtype,
      [.bfloat16, .float16, .float32].contains(modelDType)
    else { throw MLXBackendError.missingComponent("floating talker.model.norm.weight") }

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
    // Drop the checkpoint references before replacing each group of projections.
    talkerWeights.removeAll(keepingCapacity: false)
    try talker.fuseProjections(fuseProjections)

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
      reference: reference,
      tokenizerConfig: stConfig,
      talker: talker,
      decoder: decoder,
      tokenizer: tokenizer,
      decoderDType: decoderDType,
      modelDType: modelDType,
      enableCompile: enableCompile,
      compileTalker: compileTalker,
      captureWeights: captureWeights,
      compactPrefix: compactPrefix,
      ropeView: ropeView
    )
  }

  // MARK: - Prefix KV Cache

  /// Prebuilds invariant `(speaker, language)` prefix KV state for instant per-request reuse.
  func buildPrefixCache(speaker: String, language: String, instruction: String?) throws -> Int {
    let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
    if let existing = prefixCache[key] { return existing.offset }

    let prefixEmbeds = try buildInvariantPrefixEmbeds(
      speaker: speaker, language: language, instruction: instruction)
    let length = prefixEmbeds.dim(1)
    guard length > 0, length < modelConfig.talkerConfig.maxPositionEmbeddings else {
      throw MLXBackendError.invalidConfiguration(
        "Fast prefix is empty or exhausts the Talker context")
    }
    ensureTalkerPositions(length)
    let cache = talker.makeCache()
    if compactPrefix {
      // state is a slice that retains the full initial allocation. Only this
      // one-shot cache uses smaller pages. restorePrefixCache creates fresh
      // caches with the normal step for autoregressive generation.
      for layer in cache {
        guard let kv = layer as? KVCacheSimple else {
          throw MLXBackendError.missingComponent("Fast compact prefix requires KVCacheSimple")
        }
        kv.step = min(kv.step, length)
      }
    }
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
    // innerState includes unused page capacity. state only exposes valid tokens.
    let bufferBytes = cache.reduce(0) { total, layer in
      total + layer.innerState().reduce(0) { $0 + $1.nbytes }
    }
    prefixCache[key] = PrefixCacheEntry(
      kvStates: snapshot, offset: offset, bufferBytes: bufferBytes)
    return offset
  }

  func restorePrefixCache(speaker: String, language: String, instruction: String?) throws
    -> [any KVCache]
  {
    let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
    let cache = talker.makeCache()
    guard let entry = prefixCache[key], entry.kvStates.count == cache.count else {
      throw MLXBackendError.missingComponent("incomplete Fast prefix cache")
    }
    for i in 0..<cache.count {
      guard let kv = cache[i] as? KVCacheSimple else {
        throw MLXBackendError.missingComponent("Fast prefix requires KVCacheSimple")
      }
      kv.state = [entry.kvStates[i].0, entry.kvStates[i].1]
    }
    return cache
  }

  func buildInvariantPrefixEmbeds(speaker: String, language: String, instruction: String?) throws
    -> MLXArray
  {
    let tc = modelConfig.talkerConfig
    let chatPrefix = "<|im_start|>assistant\n"
    let roleIds = tokenizer.encode(text: chatPrefix).prefix(3).map { Int32($0) }
    let roleEmbed = talker.textProjection(
      talker.model.textEmbedding(MLXArray(roleIds).reshaped(1, -1)))

    // The backend already resolved any CustomVoice dialect before caching.
    guard let langId = tc.codecLanguageId[language.lowercased()] else {
      throw MLXBackendError.missingComponent("missing Fast language ID for \(language)")
    }
    let spkEmbed: MLXArray
    if let reference {
      guard speaker == "reference", instruction == nil,
        let conditioning = reference.byLanguage[language], conditioning.codecLanguageID == langId,
        let embedding = conditioning.speakerEmbedding
      else {
        throw MLXBackendError.missingComponent("missing Fast Base conditioning for \(language)")
      }
      spkEmbed = embedding.reshaped(1, 1, -1)
    } else if let spkId = tc.spkId[speaker.lowercased()]?.intValue {
      spkEmbed = talker.model.codecEmbedding(MLXArray([Int32(spkId)]).reshaped(1, 1))
    } else {
      throw MLXBackendError.unsupportedVoice(speaker, supported: tc.spkId.keys.sorted())
    }
    let codecPrefill = [
      Int32(tc.codecThinkId), Int32(tc.codecThinkBosId), Int32(langId), Int32(tc.codecThinkEosId),
    ]
    let codec = talker.model.codecEmbedding(MLXArray(codecPrefill).reshaped(1, -1))
    // Codec BOS belongs after the target text, not in the cached prefix.
    let prefix = concatenated([codec, spkEmbed.asType(codec.dtype), codecPadEmbed], axis: 1)
    let padCount = prefix.dim(1) - 1
    let padEmbeds = broadcast(ttsPadEmbed, to: [1, padCount, ttsPadEmbed.dim(-1)])
    let combined = concatenated([padEmbeds, ttsBosEmbed], axis: 1) + prefix

    if let instruction, !instruction.isEmpty {
      let instText = "<|im_start|>user\n\(instruction)<|im_end|>\n"
      let instIds = tokenizer.encode(text: instText).map { Int32($0) }
      let instEmbed = talker.textProjection(
        talker.model.textEmbedding(MLXArray(instIds).reshaped(1, -1)))
      return concatenated([instEmbed, roleEmbed, combined], axis: 1)
    }
    return concatenated([roleEmbed, combined], axis: 1)
  }

  func buildVariableTextEmbeds(text: String) throws -> (MLXArray, Int) {
    let chatText = "<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n"
    let fullIds = tokenizer.encode(text: chatText).map { Int32($0) }
    let start = min(3, fullIds.count)
    let end = max(start, fullIds.count - 5)
    let textIds = Array(fullIds[start..<end])
    guard !textIds.isEmpty else {
      throw MLXBackendError.invalidConfiguration("Fast requires nonempty target tokens")
    }
    var ids = MLXArray(textIds).reshaped(1, -1)
    if let reference {
      ids = concatenated([reference.textTokenIDs, ids], axis: 1)
    }
    let textEmbed = talker.textProjection(talker.model.textEmbedding(ids))
    let textAll = concatenated([textEmbed, ttsEosEmbed], axis: 1)
    let textWithCodecPad = textAll + codecPadEmbed
    let variable = concatenated([textWithCodecPad, codecPromptEmbed], axis: 1)
    return (variable, textIds.count)
  }
}
