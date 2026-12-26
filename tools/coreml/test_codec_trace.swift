// Run from the repository root, without TTSKit or model weights:
// cat Backends/CoreML/CoreMLCodecTrace.swift tools/coreml/test_codec_trace.swift | swift -
let eosToken: Int32 = 2150

func trace(_ codes: [Int32], loops: Double) -> CoreMLCodecTrace {
  var trace = CoreMLCodecTrace(sampleID: "test")
  for code in codes { trace.record(code) }
  trace.finish(loops: loops, eosToken: eosToken)
  return trace
}

// The lookahead decides even at a limit. Immediate EOS still leaves zero
// frames for VoiceBench's independent empty-audio check.
for frames in [0, 1, 32, 244, 245] {
  let codes = [Int32](repeating: 7, count: frames)
  let ended = trace(codes + [eosToken], loops: Double(frames))
  precondition(ended.eos == .observed && ended.codecFrames == frames)
  precondition(ended.lastCodec0 == eosToken && ended.codec0Draws == frames + 1)
  precondition(trace(codes + [8], loops: Double(frames)).eos == .missing)
}

// Missing instrumentation, stale observations and a changed loop contract must fail closed.
precondition(trace([], loops: 0).eos == .unconfirmed)
precondition(trace([eosToken, 7], loops: 1).eos == .missing)
for loops in [0, 2, -1, 1.5, Double.nan, Double.infinity] {
  precondition(trace([7, eosToken], loops: loops).eos == .unconfirmed)
}
let next = CoreMLCodecTrace(sampleID: "next")
precondition(next.codec0Draws == 0 && next.lastCodec0 == nil && next.eos == .unconfirmed)

print("Core ML codec-0 trace tests passed")
