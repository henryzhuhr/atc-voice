/// TTSKit 65e902c, Qwen3GenerateTask.runGenerationLoop, with chunking disabled:
/// one initial codec-0 draw and one lookahead per RVQ frame. The final draw is
/// the loop's stop test, even if a generation limit is reached on that frame.
struct CoreMLCodecTrace: Encodable, Sendable {
  enum EOS: String, Encodable, Sendable {
    case unconfirmed
    case observed
    case missing
  }

  let sampleID: String
  private(set) var codec0Draws = 0
  private(set) var lastCodec0: Int32?
  private(set) var codecFrames: Int?
  private(set) var eos = EOS.unconfirmed

  init(sampleID: String) {
    self.sampleID = sampleID
  }

  mutating func record(_ code: Int32) {
    codec0Draws += 1
    lastCodec0 = code
  }

  mutating func finish(loops: Double, eosToken: Int32) {
    eos = .unconfirmed
    codecFrames = Int(exactly: loops)
    guard let lastCodec0, codecFrames == codec0Draws - 1 else { return }
    eos = lastCodec0 == eosToken ? .observed : .missing
  }
}
