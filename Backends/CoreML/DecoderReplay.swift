import CoreML
import CryptoKit
import Foundation
import TTSKit
import VoiceBench

/// Isolated SpeechDecoder diagnostic. The input is a fixed RVQ prefix, never a sentence run.
package enum DecoderReplay {
  private static let frames = 60

  package struct Report: Encodable, Sendable {
    let component = "speech_decoder"
    let compute, mode, bundle, startup: String
    let rounds, frames, codesPerStep, sampleRate, samplesPerFrame: Int
    let rows: [Row]
  }

  struct Row: Encodable, Sendable {
    let sampleID, source, codesSHA256: String
    let sourceFrames, round: Int
    let startUptimeNs, firstPCMUptimeNs, endUptimeNs: UInt64
    let firstPCMSeconds, totalSeconds, predictionSeconds: Double
    let samples: Int
    let finite, nonSilent: Bool
    let rms, peak: Double
    let pcmFile: String?
  }

  private struct Trace: Decodable {
    let sampleID, eos: String
    let eosTokenID: Int32
    let codecFrames: Int
    let codecCodes: [[Int32]]
    let firstCodebookIDs: [Int32]
    let frameLimit, decoderReferenceFrames: Int?

    func validate() throws {
      guard eos == "observed", eosTokenID == Qwen3TTSConstants.codecEOS,
        frameLimit.map({ codecFrames < $0 }) ?? true, (decoderReferenceFrames ?? 0) == 0
      else {
        throw CoreMLBackendError.invalidConfiguration("\(sampleID): expected EOS without reference frames")
      }
      guard codecFrames == codecCodes.count, codecFrames >= DecoderReplay.frames,
        firstCodebookIDs.count == codecFrames,
        codecCodes.indices.allSatisfy({ i in
          let frame = codecCodes[i]
          return frame.count == 1 + Qwen3TTSConstants.mcdHeads && frame[0] == firstCodebookIDs[i]
            && frame.allSatisfy { $0 >= 0 && Int($0) < Qwen3TTSConstants.codecVocabSize }
        })
      else {
        throw CoreMLBackendError.invalidConfiguration(
          "\(sampleID): expected at least \(DecoderReplay.frames) complete 16-code frames matching the trace")
      }
    }
  }

  private static func decoderBundle(_ startup: URL) throws -> URL {
    struct Startup: Decodable { let backend_metadata: [String: String] }
    let meta = try JSONDecoder().decode(Startup.self, from: Data(contentsOf: startup)).backend_metadata
    let prefix = "speech_decoder="
    let variants = meta["component_variants"]?.split(separator: ",").filter { $0.hasPrefix(prefix) }
    guard meta["backend"] == CoreMLBackendConstants.backendIdentifier,
      let root = meta["model_folder"], !root.isEmpty,
      let version = meta["model_version_dir"], !version.isEmpty,
      let variants, variants.count == 1, variants[0].count > prefix.count
    else {
      throw CoreMLBackendError.invalidConfiguration("Missing TTSKit speech decoder metadata in \(startup.path)")
    }
    let variant = variants[0].dropFirst(prefix.count)
    let folder = URL(fileURLWithPath: root).appending(
      path: "\(Qwen3TTSConstants.modelFamilyDir)/speech_decoder/\(version)/\(variant)")
    let bundles = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension == "mlmodelc" }
    guard bundles.count == 1 else {
      throw CoreMLBackendError.modelNotPrepared("Expected one .mlmodelc in \(folder.path)")
    }
    return bundles[0]
  }

  package static func run(
    startup: URL, compute: CoreMLComputeSetting, mode: CoreMLSpeechDecoderModeSetting,
    rounds: Int, out: URL, sources: [URL]
  ) async throws -> Report {
    var ids = Set<String>()
    let inputs = try sources.map { source in
      let trace = try JSONDecoder().decode(Trace.self, from: Data(contentsOf: source))
      try trace.validate()
      let id = trace.sampleID
      guard !id.isEmpty, id.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }),
        ids.insert(id.lowercased()).inserted
      else {
        throw CoreMLBackendError.invalidConfiguration("Unsafe or duplicate sampleID in \(source.path)")
      }
      let codes = Array(trace.codecCodes.prefix(frames))
      let hash = SHA256.hash(data: try JSONEncoder().encode(codes)).map { String(format: "%02x", $0) }.joined()
      return (id, source.path, trace.codecFrames, codes, hash)
    }
    let bundle = try decoderBundle(startup)
    let fm = FileManager.default
    try fm.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.createDirectory(at: out, withIntermediateDirectories: false)

    let decoder = Qwen3SpeechDecoder()
    decoder.mode = mode.ttsKitMode
    try await decoder.loadModel(at: bundle, computeUnits: compute.mlComputeUnits)
    defer { decoder.unloadModel() }
    let step = decoder.codesPerStep
    guard decoder.isMultifunction, step == (mode == .latency ? 1 : 4), frames % step == 0,
      decoder.kvCacheMaxSequenceLength >= frames
    else {
      throw CoreMLBackendError.invalidConfiguration("Unexpected SpeechDecoder geometry for \(mode.rawValue)")
    }

    var rows: [Row] = []
    var audio: [(String, [Float])] = []
    // One complete discarded pass. Each sample, including warmup, starts with fresh state.
    for round in -1..<rounds {
      for (id, source, sourceFrames, codes, hash) in inputs {
        let cache = try SpeechDecoderCache(
          cacheDim: decoder.kvCacheEmbedDim, maxSeqLength: decoder.kvCacheMaxSequenceLength,
          hiddenDim: decoder.hiddenDim, hiddenContextLen: decoder.hiddenContextLen,
          codesPerStep: step, useRank3UpdateMask: decoder.usesRank3UpdateMask)
        let batches = stride(from: 0, to: frames, by: step).map { Array(codes[$0..<($0 + step)]) }
        var pcm: [Float] = []
        pcm.reserveCapacity(frames * decoder.samplesPerFrame)
        var first: UInt64?
        var predictionSeconds = 0.0
        let start = DispatchTime.now().uptimeNanoseconds
        for batch in batches {
          let result = try await decoder.decodeFrameAsync(codes: batch, cache: cache)
          if first == nil { first = DispatchTime.now().uptimeNanoseconds }
          guard result.samples.count == step * decoder.samplesPerFrame else {
            throw CoreMLBackendError.protocolViolation("\(id): unexpected PCM step length")
          }
          predictionSeconds += result.timings.speechDecoderPredictions
          pcm.append(contentsOf: result.samples)
        }
        let end = DispatchTime.now().uptimeNanoseconds

        let finite = pcm.allSatisfy(\.isFinite)
        let nonSilent = SpeechMeasurement.onsetSampleIndex(samples: pcm, sampleRate: decoder.sampleRate) != nil
        guard let first, Int(cache.cacheLength) == frames, pcm.count == frames * decoder.samplesPerFrame,
          finite, nonSilent
        else {
          throw CoreMLBackendError.protocolViolation(
            "\(id) round \(round): cache=\(cache.cacheLength) samples=\(pcm.count) finite=\(finite) nonSilent=\(nonSilent)")
        }
        guard round >= 0 else { continue }
        let pcmFile = round == 0 ? "\(id).f32le" : nil
        if let pcmFile { audio.append((pcmFile, pcm)) }
        let energy = pcm.reduce(0.0) { $0 + Double($1) * Double($1) }
        rows.append(Row(
          sampleID: id, source: source, codesSHA256: hash, sourceFrames: sourceFrames, round: round,
          startUptimeNs: start, firstPCMUptimeNs: first, endUptimeNs: end,
          firstPCMSeconds: Double(first - start) / 1e9, totalSeconds: Double(end - start) / 1e9,
          predictionSeconds: predictionSeconds, samples: pcm.count, finite: finite, nonSilent: nonSilent,
          rms: sqrt(energy / Double(pcm.count)), peak: pcm.reduce(0.0) { max($0, abs(Double($1))) },
          pcmFile: pcmFile))
      }
    }
    for (name, pcm) in audio {
      let data = pcm.map { $0.bitPattern.littleEndian }.withUnsafeBytes { Data($0) }
      try data.write(to: out.appending(path: name), options: .withoutOverwriting)
    }
    return Report(
      compute: compute.rawValue, mode: mode.rawValue, bundle: bundle.path, startup: startup.path,
      rounds: rounds, frames: frames, codesPerStep: step, sampleRate: decoder.sampleRate,
      samplesPerFrame: decoder.samplesPerFrame, rows: rows)
  }
}
