/// Fast counts the target IDs inside its chat template. The prefix and variable
/// embeddings already occupy Talker positions before the first codec prediction.
struct FastFrameBudget {
  static let defaultMultiplier = 6

  let targetTokenCount: Int
  let prefillTokens: Int
  let decoderReferenceFrames: Int
  let frameLimit: Int

  init?(
    targetTokenCount: Int, prefillTokens: Int, maxTokens: Int, multiplier: Int,
    talkerContext: Int, decoderContext: Int, referenceFrames: Int = 0, stream: Bool = false
  ) {
    // The Talker sees the full reference in both modes. The upstream streaming
    // decoder primes only the last 25 frames, while whole decode sees them all.
    let decoderFrames = stream ? min(25, referenceFrames) : referenceFrames
    guard targetTokenCount > 0, prefillTokens >= targetTokenCount,
      referenceFrames >= 0, referenceFrames <= prefillTokens - targetTokenCount,
      talkerContext > prefillTokens, decoderContext > decoderFrames, maxTokens > 0, multiplier > 0
    else { return nil }
    self.targetTokenCount = targetTokenCount
    self.prefillTokens = prefillTokens
    self.decoderReferenceFrames = decoderFrames
    let ceiling = min(maxTokens, talkerContext - prefillTokens, decoderContext - decoderFrames)
    // Clamp before multiplication so even an Int.max override cannot overflow.
    let scaled = multiplier > ceiling / targetTokenCount ? ceiling : multiplier * targetTokenCount
    frameLimit = min(ceiling, max(75, scaled))
  }
}
