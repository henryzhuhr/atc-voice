// From the repository root, run without loading MLX or a model:
// cat Backends/MLX/FastFrameBudget.swift tools/mlx-swift/test_frame_budget.swift | swift -
func limit(
  _ target: Int, _ multiplier: Int = FastFrameBudget.defaultMultiplier,
  maxTokens: Int = 8192, prefill: Int? = nil, talker: Int = 32768, decoder: Int = 8000
) -> Int? {
  FastFrameBudget(
    targetTokenCount: target, prefillTokens: prefill ?? (target + 11),
    maxTokens: maxTokens, multiplier: multiplier, talkerContext: talker, decoderContext: decoder
  )?.frameLimit
}

// Default and explicit budgets for Z1, C1 and short targets.
precondition(limit(14) == 84)
precondition(limit(14, 8) == 112)
precondition(limit(14, 10) == 140)
precondition(limit(25, 10) == 250)
precondition(limit(1) == 75)
precondition(limit(1, 10, maxTokens: 2) == 2)
// 256 is only the static KV optimization boundary.
precondition(limit(40, 8) == 320)
precondition(limit(40, 8, maxTokens: 260) == 260)
precondition(limit(40, 8, prefill: 32512) == 256)
precondition(limit(40, 8, prefill: 32767) == 1)
precondition(limit(1000, 10) == 8000)
precondition(limit(14, Int.max, maxTokens: Int.max) == 8000)
precondition(limit(14, Int.max, maxTokens: 53) == 53)
// Base ICL: role + language/speaker + transcript + target + EOS + BOS + reference audio.
func baseBudget(
  reference: Int = 61, stream: Bool, talker: Int = 32768, decoder: Int = 8000
) -> FastFrameBudget? {
  FastFrameBudget(
    targetTokenCount: 16, prefillTokens: 3 + 6 + 9 + 16 + 1 + 1 + reference, maxTokens: 8192,
    multiplier: 6, talkerContext: talker, decoderContext: decoder,
    referenceFrames: reference, stream: stream)
}
precondition(baseBudget(stream: true)?.prefillTokens == 97)
precondition(baseBudget(stream: true)?.frameLimit == 96)
precondition(baseBudget(stream: false)?.frameLimit == 96)
precondition(baseBudget(stream: true, talker: 98)?.frameLimit == 1)
precondition(baseBudget(stream: true, talker: 97) == nil)
precondition(baseBudget(stream: true, decoder: 100)?.frameLimit == 75)
precondition(baseBudget(stream: false, decoder: 100)?.frameLimit == 39)
precondition(baseBudget(stream: true, decoder: 25) == nil)
precondition(baseBudget(stream: false, decoder: 61) == nil)
precondition(baseBudget(reference: 6, stream: true, decoder: 7)?.frameLimit == 1)
precondition(baseBudget(reference: -1, stream: true) == nil)
// Invalid dimensions, settings and exhausted context.
precondition(limit(0) == nil)
precondition(limit(14, 0) == nil)
precondition(limit(14, -1) == nil)
precondition(limit(14, 8, prefill: 13) == nil)
precondition(limit(14, 8, maxTokens: 0) == nil)
precondition(limit(14, 8, prefill: 32768) == nil)
precondition(limit(14, 8, talker: 24) == nil)
precondition(limit(14, 8, decoder: 0) == nil)

print("Fast frame budget tests passed")
