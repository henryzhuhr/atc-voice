import Foundation

/// The exported graphs use two 480-sample Mel frames per 25 Hz speech token.
struct CosyVoiceCoreAIConfig: Decodable {
  let version: Int
  let hiddenSize: Int
  let numLayers: Int
  let numKVHeads: Int
  let headDim: Int
  let maxSeqLen: Int
  let speechTokenSize: Int
  let vocabOutSize: Int
  let eosToken: Int32
  let tokenMelRatio: Int
  let sampleRate: Int
  let cfgRate: Float
  let flowChunkTokens: Int?
  let flowLookaheadTokens: Int?
  let flowTokenBuckets: [Int]?
  let hiftMelBuckets: [Int]?
  let flowEstPrecision: String?
  let llmPrefillBlock: Int?

  enum CodingKeys: String, CodingKey {
    case version
    case hiddenSize = "hidden_size"
    case numLayers = "num_layers"
    case numKVHeads = "num_kv_heads"
    case headDim = "head_dim"
    case maxSeqLen = "max_seq_len"
    case speechTokenSize = "speech_token_size"
    case vocabOutSize = "vocab_out_size"
    case eosToken = "eos_token"
    case tokenMelRatio = "token_mel_ratio"
    case sampleRate = "sample_rate"
    case cfgRate = "cfg_rate"
    case flowChunkTokens = "flow_chunk_tokens"
    case flowLookaheadTokens = "flow_lookahead_tokens"
    case flowTokenBuckets = "flow_token_buckets"
    case hiftMelBuckets = "hift_mel_buckets"
    case flowEstPrecision = "flow_est_precision"
    case llmPrefillBlock = "llm_prefill_block"
  }

  var flowBuckets: [Int] { (flowTokenBuckets ?? [256, 384]).sorted() }
  var hiftBuckets: [Int] { (hiftMelBuckets ?? [256, 512]).sorted() }
  var causal: Bool { (flowChunkTokens ?? 0) > 0 }
  var streamMode: String { causal ? "block-causal-flow-prefix-recompute" : "prefix-recompute" }
  // Baseline exports also have a three-token pre-lookahead layer, but global attention.
  var lookahead: Int { causal ? (flowLookaheadTokens ?? 0) : 3 }

  func validate(
    version requested: CosyVoiceVersion, flowSteps: Int, chunkTokens: Int, prefillBlock: Int = 1
  ) throws {
    // Static Qwen2.5-0.5B cache and special-token layout in export_cosyvoice.py.
    guard version == requested.rawValue, hiddenSize == 896, numLayers == 24,
      numKVHeads == 2, headDim == 64, maxSeqLen == 512, speechTokenSize == 6561,
      vocabOutSize == speechTokenSize + (requested == .v2 ? 3 : 200),
      eosToken == (requested == .v2 ? 6561 : 6562),
      sampleRate == 24_000, tokenMelRatio == 2, cfgRate.isFinite
    else {
      throw CoreAIBackendError.invalidOutput("Incompatible CosyVoice \(requested.rawValue) config")
    }
    guard !flowBuckets.isEmpty, flowBuckets.allSatisfy({ (1...512).contains($0) }),
      !hiftBuckets.isEmpty, hiftBuckets.allSatisfy({ (1...1024).contains($0) }),
      (flowChunkTokens ?? 0) >= 0, (flowChunkTokens ?? 0) <= 512,
      !causal || (flowLookaheadTokens ?? 0) == 3,
      flowSteps > 0, (1...512).contains(chunkTokens)
    else {
      throw CoreAIBackendError.invalidOutput("Invalid CosyVoice buckets, steps or chunk settings")
    }
    guard prefillBlock == 1 || ([16, 32].contains(prefillBlock) && llmPrefillBlock == prefillBlock)
    else {
      throw CoreAIBackendError.invalidOutput(
        "CosyVoice prefill_block=\(prefillBlock) requires the matching LLM export, or use 1")
    }
  }

  func buckets(prompt: Int, generated: Int, decoded: Int) throws -> CosyVoiceBuckets {
    guard decoded > 0, decoded <= generated,
      let enc = flowBuckets.first(where: { $0 >= prompt + generated }),
      let est = flowBuckets.first(where: { $0 >= prompt + decoded }),
      let hift = hiftBuckets.first(where: { $0 >= decoded * tokenMelRatio })
    else {
      throw CoreAIBackendError.invalidOutput(
        "No static bucket for prompt=\(prompt) generated=\(generated) decoded=\(decoded)")
    }
    return CosyVoiceBuckets(encoder: enc, estimator: est * tokenMelRatio, hift: hift)
  }
}

/// Keep prefix order independent of the graph width. Padding would write spurious KV positions.
struct CosyVoicePrefill {
  enum Input: Equatable {
    case sos, text(Int32), task, speech(Int32)
  }

  let inputs: [Input]
  let blocks: [Range<Int>]
  let remainder: Range<Int>

  init(promptText: [Int32], text: [Int32], promptSpeech: [Int32], block: Int) {
    var rows: [Input] = [.sos]
    rows.append(contentsOf: promptText.map(Input.text))
    rows.append(contentsOf: text.map(Input.text))
    rows.append(.task)
    rows.append(contentsOf: promptSpeech.map(Input.speech))
    inputs = rows
    let end = block > 1 ? rows.count / block * block : 0
    blocks = stride(from: 0, to: end, by: max(1, block)).map { $0..<($0 + block) }
    remainder = end..<rows.count
  }
}

/// Request-local RoPE and KV positions. Every row sees the previous blocks and itself.
struct CosyVoiceLLMCursor {
  private(set) var position = 0
  private var mask: [Float]

  init(capacity: Int) { mask = Array(repeating: -1e4, count: capacity) }

  mutating func take(_ width: Int) throws -> (positions: [Int32], attention: [Float]) {
    guard width > 0, width <= mask.count - position else {
      throw CoreAIBackendError.invalidOutput("CosyVoice KV capacity exhausted")
    }
    let start = position
    position += width
    if width == 1 {
      mask[start] = 0
      return ([Int32(start)], mask)
    }
    var rows: [Float] = []
    rows.reserveCapacity(width * mask.count)
    for i in start..<position {
      mask[i] = 0
      rows.append(contentsOf: mask)
    }
    return ((start..<position).map { Int32($0) }, rows)
  }
}

struct CosyVoiceBuckets: Codable, Equatable, Sendable {
  let encoder: Int
  let estimator: Int
  let hift: Int
}

struct CosyVoiceRefPack: Sendable {
  private struct Meta: Decodable {
    let id: String
    let promptText: String
    let tokenLen: Int
    let melLen: Int

    enum CodingKeys: String, CodingKey {
      case id
      case promptText = "prompt_text"
      case tokenLen = "token_len"
      case melLen = "mel_len"
    }
  }

  let id: String
  let promptText: String
  let transcriptKey: String
  let spkEmb: [Float]
  let tokens: [Int32]
  let mel: [Float]  // Row-major [T_mel, 80].
  let melLen: Int

  static func normalized(_ text: String) -> String {
    let plain = text.precomposedStringWithCompatibilityMapping.lowercased()
    return String(plain.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) })
  }

  static func transcript(_ prompt: String, version: Int) throws -> String {
    let parts = prompt.components(separatedBy: "<|endofprompt|>")
    guard parts.count == (version == 3 ? 2 : 1), let text = parts.last,
      !normalized(text).isEmpty
    else {
      throw CoreAIBackendError.invalidOutput("Invalid CosyVoice \(version) reference prompt")
    }
    return normalized(text)
  }

  func checkTarget(_ text: String, allowMatch: Bool) throws -> Bool {
    let key = Self.normalized(text)
    guard !key.isEmpty, !text.contains("<|") else {
      throw CoreAIBackendError.invalidOutput("Expected plain, nonempty CosyVoice text")
    }
    let matched = key == transcriptKey
    guard !matched || allowMatch else {
      throw CoreAIBackendError.invalidOutput("Target matches reference transcript for \(id)")
    }
    return matched
  }

  init(metadata: URL, config: CosyVoiceCoreAIConfig) throws {
    let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: metadata))
    let stem = metadata.deletingPathExtension()
    guard !meta.id.isEmpty, meta.id == stem.lastPathComponent, meta.tokenLen > 0,
      meta.tokenLen < (config.flowBuckets.last ?? 0),
      meta.melLen == config.tokenMelRatio * meta.tokenLen
    else {
      throw CoreAIBackendError.invalidOutput("Invalid reference metadata in \(metadata.path)")
    }
    id = meta.id
    promptText = meta.promptText
    transcriptKey = try Self.transcript(meta.promptText, version: config.version)
    melLen = meta.melLen
    spkEmb = try cosyReadBinary(stem.appendingPathExtension("spk.bin"), count: 192)
    tokens = try cosyReadBinary(stem.appendingPathExtension("tok.bin"), count: meta.tokenLen)
    mel = try cosyReadBinary(stem.appendingPathExtension("mel.bin"), count: meta.melLen * 80)
    guard spkEmb.allSatisfy(\.isFinite), spkEmb.contains(where: { $0 != 0 }),
      tokens.allSatisfy({ $0 >= 0 && $0 < config.speechTokenSize }),
      mel.allSatisfy(\.isFinite)
    else {
      throw CoreAIBackendError.invalidOutput("Invalid speaker, tokens or Mel for \(meta.id)")
    }
  }
}

func cosyReadBinary<T: BitwiseCopyable>(_ url: URL, count: Int) throws -> [T] {
  let data = try Data(contentsOf: url)
  guard data.count == count * MemoryLayout<T>.stride else {
    throw CoreAIBackendError.invalidOutput("Incorrect byte count for \(url.lastPathComponent)")
  }
  return data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
}

enum CosyVoiceSampler: String, Sendable {
  case sort, top25

  static let topK = 25

  init(_ name: String) throws {
    guard let mode = Self(rawValue: name) else {
      throw CoreAIBackendError.invalidOutput("CosyVoice sampler must be sort or top25")
    }
    self = mode
  }

  /// Rank normalized probabilities so Float rounding and ties match the stable full sort.
  func ranked(_ probabilities: [Float]) -> [(offset: Int, element: Float)] {
    if self == .sort {
      return probabilities.enumerated().sorted { $0.element > $1.element }
    }
    var best: [(offset: Int, element: Float)] = []
    best.reserveCapacity(Self.topK)
    for i in probabilities.indices {
      let p = probabilities[i]
      if best.count == Self.topK {
        // IDs arrive in ascending order. An equal probability keeps the earlier ID.
        if p <= best[Self.topK - 1].element { continue }
        best.removeLast()
      }
      var position = best.count
      while position > 0 && p > best[position - 1].element { position -= 1 }
      best.insert((i, p), at: position)
    }
    return best
  }
}

/// A full final token may occupy the last KV slot. Its logits still have to produce a stop ID.
struct CosyVoiceTokenBudget {
  let prefill: Int
  let minimum: Int
  let maximum: Int

  init(config: CosyVoiceCoreAIConfig, promptText: Int, promptSpeech: Int, text: Int) throws {
    prefill = 2 + promptText + promptSpeech + text
    guard text > 0, prefill < config.maxSeqLen else {
      throw CoreAIBackendError.invalidOutput("Empty text or KV prefill overflow (\(prefill))")
    }
    minimum = text * 2
    maximum = min(
      text * 20, config.maxSeqLen - prefill, (config.flowBuckets.last ?? 0) - promptSpeech,
      (config.hiftBuckets.last ?? 0) / config.tokenMelRatio)
    guard minimum <= maximum else {
      throw CoreAIBackendError.invalidOutput(
        "CosyVoice needs at least \(minimum) tokens, capacity is \(maximum)")
    }
  }

  func isStop(_ token: Int32, generated: Int, config: CosyVoiceCoreAIConfig) throws -> Bool {
    guard token >= 0, token < config.vocabOutSize else {
      throw CoreAIBackendError.invalidOutput("Invalid CosyVoice token \(token)")
    }
    // Qwen2LM and CosyVoice3LM declare all 3 and 200 special IDs as stop_token_ids.
    if token >= config.speechTokenSize {
      guard generated >= minimum else {
        throw CoreAIBackendError.invalidOutput("Early CosyVoice stop after \(generated) tokens")
      }
      return true
    }
    guard generated < maximum else {
      throw CoreAIBackendError.invalidOutput(
        "CosyVoice truncated at \(maximum) tokens without a stop ID (prefill=\(prefill))")
    }
    return false
  }
}

enum CosyVoiceChunkPolicy: String, Sendable {
  case fixed, growing

  init(_ name: String, version: CosyVoiceVersion, chunkTokens: Int) throws {
    guard let policy = Self(rawValue: name) else {
      throw CoreAIBackendError.invalidOutput("CosyVoice chunk_policy must be fixed or growing")
    }
    guard policy != .growing || (version == .v2 && chunkTokens == 25) else {
      throw CoreAIBackendError.invalidOutput(
        "CosyVoice chunk_policy=growing requires v2 and chunk_tokens=25")
    }
    self = policy
  }
}

/// Request-local prefix boundaries. The encoder sees the lookahead, the estimator does not.
struct CosyVoicePrefixSchedule {
  private(set) var next: Int
  private(set) var hop: Int
  let lookahead: Int
  private let policy: CosyVoiceChunkPolicy

  init(
    config: CosyVoiceCoreAIConfig, prompt: Int, hop: Int, policy: CosyVoiceChunkPolicy = .fixed
  ) throws {
    let width = config.flowChunkTokens ?? 0
    guard hop > 0, width == 0 || hop.isMultiple(of: width) else {
      throw CoreAIBackendError.invalidOutput("CosyVoice hop must be a multiple of \(width)")
    }
    // Apply CosyVoice2Model's initial-hop alignment even when the export has no causal blocks.
    // Prompt padding and lookahead never contribute to the next hop's growth.
    let block = policy == .growing ? hop : width
    let alignment = block == 0 ? 0 : (block - prompt % block) % block
    self.policy = policy
    self.hop = hop
    lookahead = config.lookahead
    next = hop + alignment + lookahead
  }

  mutating func advance() {
    if policy == .growing { hop = min(hop * 2, 100) }
    next += hop
  }
}

/// Only the previous uncommitted tail is blended. No replay or overlap is added to the duration.
struct CosyVoicePCMTail {
  let overlap: Int
  private(set) var emitted = 0
  private(set) var peak: Float = 0
  private(set) var overlapRMSE: Double?
  private var tail: [Float] = []

  init(overlap: Int) { self.overlap = overlap }

  mutating func consume(_ prefix: [Float], final: Bool) throws -> [Float] {
    let end = prefix.count - (final ? 0 : overlap)
    guard end > emitted, end - emitted >= tail.count, prefix.allSatisfy(\.isFinite) else {
      throw CoreAIBackendError.invalidOutput("Empty, short or non-finite CosyVoice PCM prefix")
    }
    var chunk = Array(prefix[emitted..<end])
    if !tail.isEmpty {
      var error = 0.0
      for i in tail.indices {
        let delta = Double(chunk[i]) - Double(tail[i])
        error += delta * delta
        let weight = 0.5 - 0.5 * cos(.pi * Double(i) / Double(max(1, tail.count - 1)))
        chunk[i] = Float(Double(tail[i]) + weight * delta)
      }
      overlapRMSE = sqrt(error / Double(tail.count))
    }
    tail = final ? [] : Array(prefix[end...])
    emitted = end
    peak = chunk.reduce(peak) { max($0, abs($1)) }
    guard !final || peak > 0 else {
      throw CoreAIBackendError.invalidOutput("Silent CosyVoice output")
    }
    return chunk
  }
}
