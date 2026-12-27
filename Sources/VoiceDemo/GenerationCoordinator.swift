import BackendCoreAI
import BackendMLX
import Darwin
import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

// MARK: - Helpers

func detectLanguage(_ text: String, requested: String?) -> String {
  if let requested {
    let trimmed = requested.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed == "zh-CN" || trimmed == "en-US" {
      return trimmed
    }
  }
  for scalar in text.unicodeScalars {
    let v = scalar.value
    if (0x4E00...0x9FFF).contains(v) || (0x3400...0x4DBF).contains(v)
      || (0x3000...0x303F).contains(v)
    {
      return "zh-CN"
    }
  }
  return "en-US"
}

func extractMonoSamples(_ array: MaterializedArray) -> [Float] {
  let f = array.asType(.float32)
  if f.ndim == 1 {
    return f.asArray(Float.self)
  }
  if f.ndim == 2 && f.dim(0) == 1 {
    return f[0].asArray(Float.self)
  }
  return f.reshaped(-1).asArray(Float.self)
}

final class StreamState: @unchecked Sendable {
  private let lock = NSLock()
  private var _aborted = false
  private var _firstChunkMs: Double? = nil
  private var _totalSamples = 0
  private var _chunkCount = 0

  func markAborted() { lock.withLock { _aborted = true } }
  var isAborted: Bool { lock.withLock { _aborted } }

  func recordChunk(samples: Int, elapsedMs: Double) {
    lock.withLock {
      if _firstChunkMs == nil { _firstChunkMs = elapsedMs }
      _totalSamples += samples
      _chunkCount += 1
    }
  }

  var snapshot: (firstChunkMs: Double?, totalSamples: Int, chunkCount: Int) {
    lock.withLock { (_firstChunkMs, _totalSamples, _chunkCount) }
  }
}

// MARK: - Multi-Model Coordinator

enum LoadedModel: @unchecked Sendable {
  case mlxFast(MLXSpeechBackend)
  case kokoroMLX(MLXKokoroBackend)
  case generic(any SpeechGenerationModel, sampleRate: Int)
  case kokoroONNX(KokoroONNXWorker)
  case kokoroCoreAI(CoreAIKokoroBackend)
  case cosyVoiceCoreAI(CoreAICosyVoiceBackend)

  var sampleRate: Int {
    switch self {
    case .mlxFast(let backend):
      return Int(backend.metadata["sample_rate"] ?? "24000") ?? 24000
    case .kokoroMLX:
      return 24000
    case .generic(_, let sr):
      return sr
    case .kokoroONNX(let worker):
      return worker.sampleRate
    case .kokoroCoreAI(let backend):
      return backend.sampleRate
    case .cosyVoiceCoreAI(let backend):
      return backend.sampleRate
    }
  }
}

actor GenerationCoordinator {
  private let streamingInterval: Double
  private var activeModelID: String = ""
  private var activeModel: LoadedModel?
  private var activeTask: Task<Void, Never>?
  private var seq: UInt64 = 0

  init(streamingInterval: Double) {
    self.streamingInterval = streamingInterval
  }

  var currentModelID: String { activeModelID }
  var currentSampleRate: Int { activeModel?.sampleRate ?? 24000 }

  func loadModel(id: String, preferredVoice: String? = nil, warmup: Bool = false) async throws -> (
    sampleRate: Int, loadMs: Double
  ) {
    guard let spec = findModel(id) else {
      throw NSError(
        domain: "VoiceDemo", code: 404,
        userInfo: [NSLocalizedDescriptionKey: "Unknown model id: \(id)"])
    }
    if activeModelID == id, let loaded = activeModel {
      return (loaded.sampleRate, 0)
    }
    guard spec.isDownloaded, let localPath = spec.localDir else {
      throw NSError(domain: "VoiceDemo", code: 404, userInfo: [
        NSLocalizedDescriptionKey: "本机未安装 \(spec.id)，工作台只使用已有权重。"
      ])
    }

    // Cancel any in-flight generation before releasing the active model.
    if let prev = activeTask {
      prev.cancel()
      await prev.value
      activeTask = nil
    }

    activeModel = nil
    activeModelID = ""
    Memory.clearCache()

    let t0 = DispatchTime.now().uptimeNanoseconds
    let voice =
      preferredVoice.flatMap { v in spec.voices.contains(where: { $0.id == v }) ? v : nil }
      ?? spec.defaultVoice
    log("loading model '\(spec.id)' (voice=\(voice))...")

    let loaded: LoadedModel
    switch spec.id {
    case "kokoro-v11-zh":
      guard let backend = try await MLXBackendFactory.make([
        "model": "kokoro", "model_path": localPath, "voice": voice, "style_row": "official",
        "pronunciation": "sandhi", "cache_limit_mb": "64",
      ]) as? MLXKokoroBackend else {
        throw NSError(domain: "VoiceDemo", code: 500)
      }
      loaded = .kokoroMLX(backend)
    case "kokoro-coreai":
      let backend = try await CoreAIKokoroBackend(preference: .cpu, pronunciation: .atc)
      loaded = .kokoroCoreAI(backend)

    case "cosyvoice2-coreai":
      let backend = try await CoreAICosyVoiceBackend(version: .v2, preference: .auto)
      loaded = .cosyVoiceCoreAI(backend)

    case "cosyvoice3-coreai":
      let backend = try await CoreAICosyVoiceBackend(version: .v3, preference: .auto)
      loaded = .cosyVoiceCoreAI(backend)

    case "kokoro-onnx":
      let worker = try KokoroONNXWorker()
      loaded = .kokoroONNX(worker)

    case "qwen3-0.6b":
      let backend = try await MLXBackendFactory.make([
        "voice": voice, "model_path": localPath, "engine": "fast", "cache_limit_mb": "64",
        "streaming_interval": String(streamingInterval),
      ])
      guard let mlx = backend as? MLXSpeechBackend else {
        throw NSError(
          domain: "VoiceDemo", code: 500,
          userInfo: [NSLocalizedDescriptionKey: "Expected MLXSpeechBackend"])
      }
      loaded = .mlxFast(mlx)

    case "qwen3-1.7b":
      let repoOrPath = spec.isDownloaded ? (spec.localDir ?? spec.repo) : spec.repo
      do {
        let backend = try await MLXBackendFactory.make([
          "model_path": repoOrPath,
          "model_id": spec.repo,
          "engine": "fast",
          "voice": voice,
          "streaming_interval": String(streamingInterval),
        ])
        guard let mlx = backend as? MLXSpeechBackend else {
          throw NSError(
            domain: "VoiceDemo", code: 500,
            userInfo: [NSLocalizedDescriptionKey: "Expected MLXSpeechBackend"])
        }
        loaded = .mlxFast(mlx)
      } catch {
        log("FastQwen3 rejected qwen3-1.7b (\(error)); falling back to TTS.loadModel")
        let m = try await TTS.loadModel(modelRepo: repoOrPath)
        loaded = .generic(m, sampleRate: m.sampleRate)
      }

    default:
      let tp: TextProcessor? = (spec.id == "kokoro-82m") ? KokoroLexiconTextProcessor.shared : nil
      let m: any SpeechGenerationModel
      if spec.id == "omnivoice" {
        try Self.stageLocalRepoForHubCache(localDir: localPath, repoID: spec.repo)
        m = try await OmniVoiceModel.fromPretrained(spec.repo)
      } else {
        m = try await TTS.loadModel(modelRepo: localPath, textProcessor: tp)
      }
      loaded = .generic(m, sampleRate: m.sampleRate)
    }

    activeModel = loaded
    activeModelID = spec.id
    let loadMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
    log(String(format: "model '%@' ready (sr=%dHz) in %.0fms", spec.id, loaded.sampleRate, loadMs))

    if warmup {
      await performWarmup(loaded: loaded, spec: spec, voice: voice)
    }
    return (loaded.sampleRate, loadMs)
  }

  private static func stageLocalRepoForHubCache(localDir: String, repoID: String) throws {
    let fm = FileManager.default
    let srcRoot = URL(fileURLWithPath: localDir).standardizedFileURL
    let cacheDir = fm.homeDirectoryForCurrentUser
      .appendingPathComponent(".cache/huggingface/hub/mlx-audio")
      .appendingPathComponent(repoID.replacingOccurrences(of: "/", with: "_"))
    try fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)

    guard
      let enumerator = fm.enumerator(
        at: srcRoot,
        includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
        options: [.skipsHiddenFiles]
      )
    else {
      return
    }

    var manifestFiles: [[String: Any]] = []
    let rootPath = srcRoot.path.hasSuffix("/") ? srcRoot.path : srcRoot.path + "/"
    for case let fileURL as URL in enumerator {
      let vals = try fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      guard vals.isRegularFile == true, let size = vals.fileSize else { continue }
      let filePath = fileURL.standardizedFileURL.path
      guard filePath.hasPrefix(rootPath) else { continue }
      let relPath = String(filePath.dropFirst(rootPath.count))
      let dstURL = cacheDir.appendingPathComponent(relPath)
      try fm.createDirectory(
        at: dstURL.deletingLastPathComponent(), withIntermediateDirectories: true)

      let dstSize = (try? dstURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize
      if dstSize != size {
        try? fm.removeItem(at: dstURL)
        do {
          try fm.linkItem(at: fileURL, to: dstURL)
        } catch {
          try fm.copyItem(at: fileURL, to: dstURL)
        }
      }
      manifestFiles.append(["rfilename": relPath, "size": size])
    }

    let manifest: [String: Any] = ["revision": "local", "files": manifestFiles]
    let data = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
    try data.write(to: cacheDir.appendingPathComponent(".mlx-audio-snapshot.json"), options: .atomic)
  }

  private func performWarmup(loaded: LoadedModel, spec: ModelSpec, voice: String) async {
    log("warming up '\(spec.id)'...")
    switch loaded {
    case .mlxFast(let backend):
      let req = Request(id: "warmup", lang: "zh-CN", text: "国航幺两三四，可以起飞。", seed: 42, stream: true)
      try? await backend.generate(req, speakerOverride: voice, instructionOverride: nil) { _, _ in }
    case .kokoroCoreAI(let backend):
      _ = try? await backend.synthesize(text: "收到。", voice: "zm_yunxi")
    case .kokoroMLX(let backend):
      let req = Request(id: "warmup", lang: "zh-CN", text: "收到。", seed: 42, stream: false)
      try? await backend.generate(req, voice: voice) { _, _ in }
    case .kokoroONNX, .cosyVoiceCoreAI, .generic:
      break
    }
    log("warmup complete")
  }

  func run(
    fd: Int32,
    modelID: String?,
    voice requestedVoice: String?,
    style requestedStyle: String?,
    text: String,
    lang: String,
    stream: Bool,
    seed: UInt64
  ) async {
    let targetID = (modelID?.isEmpty == false ? modelID! : activeModelID)
    guard let spec = findModel(targetID), spec.isDownloaded else {
      sendJSON(fd: fd, status: "404 Not Found", ["error": "model unavailable: \(targetID)"])
      return
    }

    // Preempt any previous in-flight generation cleanly.
    if let prev = activeTask {
      prev.cancel()
      await prev.value
      activeTask = nil
    }

    if activeModelID != targetID || activeModel == nil {
      do {
        _ = try await loadModel(id: targetID, preferredVoice: requestedVoice, warmup: false)
      } catch {
        log("failed to switch to model '\(targetID)': \(error)")
        sendJSON(
          fd: fd, status: "500 Internal Server Error",
          ["error": "failed to load model \(targetID): \(error)"])
        return
      }
    }

    guard let loaded = activeModel else {
      sendJSON(fd: fd, status: "500 Internal Server Error", ["error": "no model loaded"])
      return
    }

    let effectiveVoice =
      requestedVoice.flatMap { v in
        spec.voices.contains(where: { $0.id == v }) ? v : nil
      } ?? spec.defaultVoice
    let trimmedStyle = requestedStyle?.trimmingCharacters(in: .whitespacesAndNewlines)
    let effectiveStyle = (trimmedStyle?.isEmpty == false) ? trimmedStyle : nil
    let sr = loaded.sampleRate

    seq &+= 1
    let reqID = "demo-\(seq)"
    let state = StreamState()
    let si = streamingInterval

    let task = Task {
      let header = [
        "HTTP/1.1 200 OK",
        "Content-Type: application/octet-stream",
        "Transfer-Encoding: chunked",
        "Cache-Control: no-store",
        "X-Sample-Rate: \(sr)",
        "X-Model: \(spec.id)",
        "X-Lang: \(lang)",
        "X-Voice: \(effectiveVoice)",
        "X-Stream: \(stream && spec.id != "kokoro-v11-zh" ? "true" : "false")",
        "Connection: close",
        "",
        "",
      ].joined(separator: "\r\n")

      guard writeData(fd: fd, Data(header.utf8)) else {
        state.markAborted()
        return
      }

      let start = DispatchTime.now().uptimeNanoseconds

      do {
        switch loaded {
        case .kokoroMLX(let backend):
          let req = Request(id: reqID, lang: lang, text: text, seed: seed, stream: false)
          try await backend.generate(req, voice: effectiveVoice) { samples, _ in
            guard !state.isAborted, !samples.isEmpty else { return }
            let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
            guard writeChunk(fd: fd, samples: samples) else {
              state.markAborted()
              return
            }
            state.recordChunk(samples: samples.count, elapsedMs: ms)
          }
        case .mlxFast(let backend):
          let req = Request(id: reqID, lang: lang, text: text, seed: seed, stream: stream)
          try await backend.generate(
            req,
            speakerOverride: effectiveVoice,
            instructionOverride: effectiveStyle
          ) { samples, _ in
            guard !state.isAborted, !samples.isEmpty else { return }
            let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
            if !writeChunk(fd: fd, samples: samples) {
              state.markAborted()
              return
            }
            state.recordChunk(samples: samples.count, elapsedMs: ms)
          }

        case .kokoroCoreAI(let backend):
          if stream {
            _ = try await backend.synthesizeStream(text: text, voice: effectiveVoice) { chunk, _ in
              guard !state.isAborted, !chunk.isEmpty else { return false }
              let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
              if !writeChunk(fd: fd, samples: chunk) {
                state.markAborted()
                return false
              }
              state.recordChunk(samples: chunk.count, elapsedMs: ms)
              return true
            }
          } else {
            var stitched: [Float] = []
            _ = try await backend.synthesizeStream(text: text, voice: effectiveVoice) { chunk, _ in
              stitched.append(contentsOf: chunk)
              return !state.isAborted
            }
            if !stitched.isEmpty && !state.isAborted {
              let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
              if writeChunk(fd: fd, samples: stitched) {
                state.recordChunk(samples: stitched.count, elapsedMs: ms)
              } else {
                state.markAborted()
              }
            }
          }

        case .cosyVoiceCoreAI(let backend):
          let (samples, _) = try await backend.synthesize(text: text, voice: effectiveVoice, seed: seed)
          if !samples.isEmpty && !state.isAborted {
            let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
            if writeChunk(fd: fd, samples: samples) {
              state.recordChunk(samples: samples.count, elapsedMs: ms)
            } else {
              state.markAborted()
            }
          }

        case .kokoroONNX(let worker):
          let samples = try worker.synthesize(text: text, voice: effectiveVoice)
          if !samples.isEmpty && !state.isAborted {
            let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
            if writeChunk(fd: fd, samples: samples) {
              state.recordChunk(samples: samples.count, elapsedMs: ms)
            } else {
              state.markAborted()
            }
          }

        case .generic(let model, _):
          MLXRandom.seed(seed)
          var genText = text
          var genVoice: String? = effectiveVoice
          var genLang: String? = nil
          var genRefAudio: MaterializedArray? = nil
          var params = model.defaultGenerationParameters
          params.seed = seed
          var effectiveSI = si

          if let ming = model as? MingDenseModel {
            genLang = (lang == "zh-CN") ? "zh" : "en"
            var opts = ming.options
            if effectiveVoice == "style_design" || effectiveStyle != nil {
              let desc = effectiveStyle ?? "成熟沉稳的男性塔台管制员，语速干练清晰"
              opts.instruction = MingText.instruction(style: desc)
              opts.zeroSpeakerEmbedding = true
              genVoice = nil
            } else {
              opts.instruction = nil
              opts.zeroSpeakerEmbedding = false
            }
            ming.options = opts
          } else if spec.id == "omnivoice" {
            genVoice = effectiveStyle ?? (effectiveVoice == "auto" ? nil : effectiveVoice)
          } else if spec.id == "fish-s2-pro" {
            genVoice = nil
            effectiveSI = 2.0
            if let effectiveStyle {
              genText = "\(effectiveStyle) \(text)"
            } else if effectiveVoice != "default" {
              genText = "\(effectiveVoice) \(text)"
            }
          } else if spec.id == "voxcpm2" {
            genVoice = nil
            params.maxTokens = 250
          } else if spec.id == "chatterbox" {
            let refURL = URL(
              fileURLWithPath: ".local/demo-models/chatterbox-refs/\(effectiveVoice).wav")
            let (_, refArr) = try loadAudioArray(from: refURL, sampleRate: model.sampleRate)
            genRefAudio = refArr
            genVoice = nil
            genLang = "en"
          } else if spec.id == "orpheus" {
            genVoice = effectiveVoice
            genLang = nil
          }

          if stream {
            let audioStream = model.generateStream(
              text: genText,
              voice: genVoice,
              refAudio: genRefAudio,
              refText: nil,
              language: genLang,
              generationParameters: params,
              streamingInterval: effectiveSI
            )
            for try await event in audioStream {
              try Task.checkCancellation()
              if state.isAborted { break }
              if case .audio(let arr) = event {
                let samples = extractMonoSamples(arr)
                guard !samples.isEmpty else { continue }
                let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
                if !writeChunk(fd: fd, samples: samples) {
                  state.markAborted()
                  break
                }
                state.recordChunk(samples: samples.count, elapsedMs: ms)
              }
            }
          } else {
            let arr = try await model.generate(
              text: genText,
              voice: genVoice,
              refAudio: genRefAudio,
              refText: nil,
              language: genLang,
              generationParameters: params
            )
            let samples = extractMonoSamples(arr)
            if !samples.isEmpty && !state.isAborted {
              let ms = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
              if writeChunk(fd: fd, samples: samples) {
                state.recordChunk(samples: samples.count, elapsedMs: ms)
              } else {
                state.markAborted()
              }
            }
          }
        }

        if !state.isAborted {
          _ = writeData(fd: fd, Data("0\r\n\r\n".utf8))
        }
        let snap = state.snapshot
        let totalMs = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
        let durS = Double(snap.totalSamples) / Double(sr)
        log(
          String(
            format:
              "%@ model=%@ voice=%@ lang=%@ stream=%@ chunks=%d dur=%.2fs ttfa=%.1fms total=%.1fms",
            reqID, spec.id, effectiveVoice, lang, stream ? "true" : "false",
            snap.chunkCount, durS, snap.firstChunkMs ?? -1, totalMs))
      } catch is CancellationError {
        log("\(reqID) cancelled")
      } catch {
        log("\(reqID) error: \(error)")
      }
    }

    activeTask = task
    await task.value
    if activeTask == task {
      activeTask = nil
    }
  }
}
