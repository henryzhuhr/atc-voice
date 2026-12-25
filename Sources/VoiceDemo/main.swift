import BackendMLX
import Darwin
import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

// MARK: - Model Catalog

private struct VoiceOption {
    let id: String
    let label: String
    let lang: String // "zh-CN", "en-US", or "auto"
}

private struct ModelSpec {
    let id: String
    let name: String
    let badge: String
    let repo: String
    let localDir: String?
    let sampleRate: Int
    let supportsStyle: Bool
    let stylePlaceholder: String
    let defaultVoice: String
    let voices: [VoiceOption]

    var isDownloaded: Bool {
        if let localDir {
            return FileManager.default.fileExists(atPath: localDir)
        }
        return true // Default qwen3-0.6b uses the pinned HF cache snapshot.
    }

    func toJSON() -> [String: Any] {
        [
            "id": id,
            "name": name,
            "badge": badge,
            "sampleRate": sampleRate,
            "supportsStyle": supportsStyle,
            "stylePlaceholder": stylePlaceholder,
            "defaultVoice": defaultVoice,
            "downloaded": isDownloaded,
            "voices": voices.map { ["id": $0.id, "label": $0.label, "lang": $0.lang] },
        ]
    }
}

private let qwen3Voices: [VoiceOption] = [
    VoiceOption(id: "Dylan", label: "Dylan · 中文自然男声", lang: "zh-CN"),
    VoiceOption(id: "Uncle_Fu", label: "Uncle_Fu · 沉稳男声 (塔台感)", lang: "zh-CN"),
    VoiceOption(id: "Ryan", label: "Ryan · 英文男声", lang: "en-US"),
    VoiceOption(id: "Aiden", label: "Aiden · 英文青年男声", lang: "en-US"),
    VoiceOption(id: "Vivian", label: "Vivian · 中文女声 (偏播音)", lang: "zh-CN"),
    VoiceOption(id: "Serena", label: "Serena · 温柔女声", lang: "zh-CN"),
    VoiceOption(id: "Eric", label: "Eric · 四川男声", lang: "zh-CN"),
    VoiceOption(id: "Ono_Anna", label: "Ono_Anna · 日语女声", lang: "auto"),
    VoiceOption(id: "Sohee", label: "Sohee · 韩语女声", lang: "auto"),
]

private let modelCatalog: [ModelSpec] = [
    ModelSpec(
        id: "kokoro-onnx",
        name: "Kokoro 82M (ONNX · 中文声调完整 · 极速)",
        badge: "24kHz · 本地立即可用",
        repo: "sherpa-onnx/kokoro-int8-multi-lang-v1_0",
        localDir: ".local/cpu/models/kokoro-int8-multi-lang-v1_0/model.int8.onnx",
        sampleRate: 24000,
        supportsStyle: false,
        stylePlaceholder: "",
        defaultVoice: "zm_yunxi",
        voices: [
            VoiceOption(id: "zm_yunxi", label: "zm_yunxi · 中文男声 云希", lang: "zh-CN"),
            VoiceOption(id: "zm_yunjian", label: "zm_yunjian · 中文男声 云健", lang: "zh-CN"),
            VoiceOption(id: "zm_yunyang", label: "zm_yunyang · 中文男声 云扬", lang: "zh-CN"),
            VoiceOption(id: "zm_yunxia", label: "zm_yunxia · 中文男声 云夏", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaoxiao", label: "zf_xiaoxiao · 中文女声 晓晓", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaobei", label: "zf_xiaobei · 中文女声 晓北", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaoni", label: "zf_xiaoni · 中文女声 晓妮", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaoyi", label: "zf_xiaoyi · 中文女声 晓伊", lang: "zh-CN"),
            VoiceOption(id: "am_michael", label: "am_michael · 美式男声 Michael", lang: "en-US"),
            VoiceOption(id: "am_adam", label: "am_adam · 美式男声 Adam", lang: "en-US"),
            VoiceOption(id: "am_onyx", label: "am_onyx · 美式男声 Onyx", lang: "en-US"),
            VoiceOption(id: "am_puck", label: "am_puck · 美式男声 Puck", lang: "en-US"),
            VoiceOption(id: "af_heart", label: "af_heart · 美式女声 Heart", lang: "en-US"),
            VoiceOption(id: "af_bella", label: "af_bella · 美式女声 Bella", lang: "en-US"),
            VoiceOption(id: "bm_george", label: "bm_george · 英式男声 George", lang: "en-US"),
            VoiceOption(id: "bf_emma", label: "bf_emma · 英式女声 Emma", lang: "en-US"),
        ]
    ),
    ModelSpec(
        id: "kokoro-82m",
        name: "Kokoro 82M (bf16 · 中文声调已修复 · 极速)",
        badge: "24kHz · 本地词典修复声调",
        repo: "mlx-community/Kokoro-82M-bf16",
        localDir: ".local/demo-models/kokoro-82m-bf16",
        sampleRate: 24000,
        supportsStyle: false,
        stylePlaceholder: "",
        defaultVoice: "zm_yunxi",
        voices: [
            VoiceOption(id: "zm_yunxi", label: "zm_yunxi · 中文男声 云希", lang: "zh-CN"),
            VoiceOption(id: "zm_yunjian", label: "zm_yunjian · 中文男声 云健", lang: "zh-CN"),
            VoiceOption(id: "zm_yunyang", label: "zm_yunyang · 中文男声 云扬", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaoxiao", label: "zf_xiaoxiao · 中文女声 晓晓", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaobei", label: "zf_xiaobei · 中文女声 晓北", lang: "zh-CN"),
            VoiceOption(id: "zf_xiaoni", label: "zf_xiaoni · 中文女声 晓妮", lang: "zh-CN"),
            VoiceOption(id: "am_michael", label: "am_michael · 美式男声 Michael", lang: "en-US"),
            VoiceOption(id: "am_adam", label: "am_adam · 美式男声 Adam", lang: "en-US"),
            VoiceOption(id: "am_onyx", label: "am_onyx · 美式男声 Onyx", lang: "en-US"),
            VoiceOption(id: "af_heart", label: "af_heart · 美式女声 Heart", lang: "en-US"),
            VoiceOption(id: "af_bella", label: "af_bella · 美式女声 Bella", lang: "en-US"),
            VoiceOption(id: "bm_george", label: "bm_george · 英式男声 George", lang: "en-US"),
            VoiceOption(id: "bf_emma", label: "bf_emma · 英式女声 Emma", lang: "en-US"),
        ]
    ),
    ModelSpec(
        id: "omnivoice",
        name: "OmniVoice (bf16 · 扩散模型 · 自由音色设计)",
        badge: "24kHz · 零样本/自然度高",
        repo: "mlx-community/OmniVoice-bf16",
        localDir: ".local/demo-models/omnivoice-bf16",
        sampleRate: 24000,
        supportsStyle: true,
        stylePlaceholder: "自由描述音色与语气，如：male, calm, authoritative, clear, brisk pace",
        defaultVoice: "male, calm, authoritative, clear, brisk pace",
        voices: [
            VoiceOption(id: "male, calm, authoritative, clear, brisk pace", label: "沉稳干练男声 · 塔台感", lang: "auto"),
            VoiceOption(id: "male, low pitch, steady, crisp voice", label: "低沉果断男声", lang: "auto"),
            VoiceOption(id: "female, clear, natural, confident, brisk pace", label: "自然清晰女声", lang: "auto"),
            VoiceOption(id: "male, british accent, calm, professional", label: "英式专业男声", lang: "en-US"),
            VoiceOption(id: "auto", label: "自动随机自然音色", lang: "auto"),
        ]
    ),
    ModelSpec(
        id: "fish-s2-pro",
        name: "Fish Audio S2 Pro (8-bit · 拟人度第一梯队)",
        badge: "44.1kHz · 真人感/中英混读",
        repo: "mlx-community/fish-audio-s2-pro-8bit",
        localDir: ".local/demo-models/fish-audio-s2-pro-8bit",
        sampleRate: 44100,
        supportsStyle: true,
        stylePlaceholder: "可用行内标签，如 [calm] [short pause] [emphasis]",
        defaultVoice: "default",
        voices: [
            VoiceOption(id: "default", label: "默认自然真人声", lang: "auto"),
            VoiceOption(id: "[calm]", label: "冷静沉稳 ([calm])", lang: "auto"),
            VoiceOption(id: "[serious]", label: "严肃果断 ([serious])", lang: "auto"),
            VoiceOption(id: "[low voice]", label: "低沉男声 ([low voice])", lang: "auto"),
        ]
    ),
    ModelSpec(
        id: "voxcpm2",
        name: "VoxCPM2 (8-bit · 48kHz 自然口语)",
        badge: "48kHz · 高音质自然口语",
        repo: "mlx-community/VoxCPM2-8bit",
        localDir: ".local/demo-models/voxcpm2-8bit",
        sampleRate: 48000,
        supportsStyle: false,
        stylePlaceholder: "",
        defaultVoice: "default",
        voices: [
            VoiceOption(id: "default", label: "默认自然口语 (48 kHz)", lang: "auto"),
        ]
    ),
    ModelSpec(
        id: "spark-tts",
        name: "Spark-TTS 0.5B (bf16 · BiCodec 自然男/女声)",
        badge: "16kHz · 轻量自然",
        repo: "mlx-community/Spark-TTS-0.5B-bf16",
        localDir: ".local/demo-models/spark-tts-0.5b-bf16",
        sampleRate: 16000,
        supportsStyle: false,
        stylePlaceholder: "",
        defaultVoice: "male",
        voices: [
            VoiceOption(id: "male", label: "自然男声 (male)", lang: "auto"),
            VoiceOption(id: "female", label: "自然女声 (female)", lang: "auto"),
        ]
    ),
    ModelSpec(
        id: "ming-3.0-0.5b",
        name: "Ming-3.0 TTS 0.5B (8-bit · 44.1kHz 对照)",
        badge: "44.1kHz · 高音质对照",
        repo: "mlx-community/Ming-3.0-tts-0.5B-8bit",
        localDir: ".local/demo-models/ming-3.0-0.5b-8bit",
        sampleRate: 44100,
        supportsStyle: true,
        stylePlaceholder: "成熟沉稳的男性塔台管制员，语速偏快、吐字清晰",
        defaultVoice: "灵楷",
        voices: [
            VoiceOption(id: "灵楷", label: "灵楷 · 中文男声", lang: "zh-CN"),
            VoiceOption(id: "灵小柔", label: "灵小柔 · 中文女声", lang: "zh-CN"),
            VoiceOption(id: "US_James", label: "US_James · 美式男声", lang: "en-US"),
            VoiceOption(id: "UK_Charlotte", label: "UK_Charlotte · 英式女声", lang: "en-US"),
            VoiceOption(id: "style_design", label: "自由设计 (按风格描述生成)", lang: "auto"),
        ]
    ),
    ModelSpec(
        id: "qwen3-0.6b",
        name: "Qwen3-TTS 0.6B (8-bit · Fast 流式对照)",
        badge: "24kHz · 极速流式对照",
        repo: "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        localDir: nil,
        sampleRate: 24000,
        supportsStyle: true,
        stylePlaceholder: "0.6B 对风格指令响应较弱，例如：语速快、干练沉稳",
        defaultVoice: "Dylan",
        voices: qwen3Voices
    ),
]

private func findModel(_ id: String) -> ModelSpec? {
    modelCatalog.first { $0.id == id }
}

// MARK: - CLI Options

private struct ServerOptions {
    var host: String = "127.0.0.1"
    var port: UInt16 = 8765
    var model: String = "kokoro-onnx"
    var voice: String = "zm_yunxi"
    var streamingInterval: Double = 0.16
    var webRoot: String = "tools/web-demo"
    var warmup: Bool = false
}

private func parseOptions(_ args: [String]) -> ServerOptions {
    var opts = ServerOptions()
    var i = 1
    while i < args.count {
        let arg = args[i]
        switch arg {
        case "--host":
            if i + 1 < args.count { opts.host = args[i + 1]; i += 1 }
        case "--port":
            if i + 1 < args.count, let p = UInt16(args[i + 1]) { opts.port = p; i += 1 }
        case "--model":
            if i + 1 < args.count { opts.model = args[i + 1]; i += 1 }
        case "--voice":
            if i + 1 < args.count { opts.voice = args[i + 1]; i += 1 }
        case "--streaming-interval":
            if i + 1 < args.count, let v = Double(args[i + 1]), v > 0 { opts.streamingInterval = v; i += 1 }
        case "--web-root":
            if i + 1 < args.count { opts.webRoot = args[i + 1]; i += 1 }
        case "--no-warmup":
            opts.warmup = false
        case "--help", "-h":
            print("""
            voice-demo — Local multi-model streaming TTS HTTP server (MLX Swift)

            USAGE
              voice-demo [--host 127.0.0.1] [--port 8765] [--model qwen3-0.6b]
                         [--voice Dylan] [--streaming-interval 0.16]
                         [--web-root tools/web-demo] [--no-warmup]
            """)
            exit(0)
        default:
            break
        }
        i += 1
    }
    return opts
}

private func log(_ msg: String) {
    let data = Data("[voice-demo] \(msg)\n".utf8)
    FileHandle.standardError.write(data)
}

// MARK: - Socket I/O Helpers

private func writeAll(fd: Int32, bytes: UnsafeRawPointer, count: Int) -> Bool {
    var written = 0
    while written < count {
        let n = Darwin.write(fd, bytes.advanced(by: written), count - written)
        if n > 0 {
            written += n
        } else if n < 0 && errno == EINTR {
            continue
        } else {
            return false
        }
    }
    return true
}

private func writeData(fd: Int32, _ data: Data) -> Bool {
    data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return true }
        return writeAll(fd: fd, bytes: base, count: raw.count)
    }
}

private func writeChunk(fd: Int32, samples: [Float]) -> Bool {
    let byteCount = samples.count * MemoryLayout<Float>.stride
    guard byteCount > 0 else { return true }
    let header = Data(String(format: "%x\r\n", byteCount).utf8)
    guard writeData(fd: fd, header) else { return false }
    let ok = samples.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return true }
        return writeAll(fd: fd, bytes: base, count: raw.count)
    }
    guard ok else { return false }
    return writeData(fd: fd, Data("\r\n".utf8))
}

private func sendResponse(fd: Int32, status: String, contentType: String, body: Data) {
    let header = [
        "HTTP/1.1 \(status)",
        "Content-Type: \(contentType)",
        "Content-Length: \(body.count)",
        "Cache-Control: no-store",
        "Connection: close",
        "",
        "",
    ].joined(separator: "\r\n")
    _ = writeData(fd: fd, Data(header.utf8))
    if !body.isEmpty {
        _ = writeData(fd: fd, body)
    }
}

private func sendJSON(fd: Int32, status: String = "200 OK", _ obj: [String: Any]) {
    let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
    sendResponse(fd: fd, status: status, contentType: "application/json; charset=utf-8", body: data)
}

private struct HTTPRequest {
    let method: String
    let path: String
    let body: Data
}

private func readHTTPRequest(fd: Int32) -> HTTPRequest? {
    var buffer = Data()
    var temp = [UInt8](repeating: 0, count: 4096)
    let delimiter = Data("\r\n\r\n".utf8)
    var headerEnd: Range<Data.Index>? = nil

    while headerEnd == nil {
        let n = Darwin.read(fd, &temp, temp.count)
        if n <= 0 { return nil }
        buffer.append(temp, count: n)
        if buffer.count > 65536 { return nil }
        headerEnd = buffer.range(of: delimiter)
    }

    guard let sep = headerEnd,
          let headerText = String(data: buffer[..<sep.lowerBound], encoding: .utf8) else {
        return nil
    }
    let lines = headerText.components(separatedBy: "\r\n")
    guard let requestLine = lines.first else { return nil }
    let parts = requestLine.split(separator: " ")
    guard parts.count >= 2 else { return nil }
    let method = String(parts[0]).uppercased()
    let rawPath = String(parts[1])
    let path = rawPath.split(separator: "?", maxSplits: 1).first.map(String.init) ?? rawPath

    var contentLength = 0
    for line in lines.dropFirst() {
        let lower = line.lowercased()
        if lower.hasPrefix("content-length:") {
            let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
            contentLength = Int(val) ?? 0
        }
    }
    if contentLength > 1_048_576 { return nil }

    var body = Data(buffer[sep.upperBound...])
    while body.count < contentLength {
        let n = Darwin.read(fd, &temp, min(temp.count, contentLength - body.count))
        if n <= 0 { break }
        body.append(temp, count: n)
    }
    if body.count > contentLength {
        body = body.prefix(contentLength)
    }
    return HTTPRequest(method: method, path: path, body: body)
}

// MARK: - Kokoro Native Lexicon TextProcessor (Fixes Chinese Tones!)

private final class KokoroLexiconTextProcessor: TextProcessor, @unchecked Sendable {
    static let shared = KokoroLexiconTextProcessor()

    private let zhLexicon: [String: String]
    private let enLexicon: [String: String]
    private let maxZhLen: Int

    private init() {
        var zh: [String: String] = [:]
        var en: [String: String] = [:]
        var maxLen = 1

        func loadLexicon(path: String, into dict: inout [String: String], trackMaxLen: Bool) {
            guard let content = try? String(contentsOfFile: path, encoding: .utf8) else { return }
            for rawLine in content.split(separator: "\n", omittingEmptySubsequences: true) {
                guard let spaceIdx = rawLine.firstIndex(of: " ") else { continue }
                let key = String(rawLine[..<spaceIdx]).lowercased()
                let rest = rawLine[rawLine.index(after: spaceIdx)...]
                let ipa = rest.filter { $0 != " " && $0 != "\r" }
                if !key.isEmpty && !ipa.isEmpty {
                    dict[key] = ipa
                    if trackMaxLen { maxLen = max(maxLen, key.count) }
                }
            }
        }

        let base = ".local/cpu/models/kokoro-int8-multi-lang-v1_0"
        loadLexicon(path: "\(base)/lexicon-zh.txt", into: &zh, trackMaxLen: true)
        loadLexicon(path: "\(base)/lexicon-us-en.txt", into: &en, trackMaxLen: false)
        loadLexicon(path: "tools/cpu/lexicon-supplement.txt", into: &en, trackMaxLen: false)
        self.zhLexicon = zh
        self.enLexicon = en
        self.maxZhLen = min(maxLen, 8)
        log("KokoroLexiconTextProcessor loaded: zh=\(zh.count) en=\(en.count) maxZhLen=\(self.maxZhLen)")
    }

    func process(text: String, language: String?) throws -> String {
        let punctMap: [Character: String] = [
            "，": ",", "。": ".", "！": "!", "？": "?",
            "、": ",", "：": ":", "；": ";", "“": "\"", "”": "\"",
        ]
        var normalized = ""
        normalized.reserveCapacity(text.count)
        for ch in text {
            if let mapped = punctMap[ch] {
                normalized.append(mapped)
            } else {
                normalized.append(ch)
            }
        }

        let chars = Array(normalized)
        var tokens: [String] = []
        var i = 0
        while i < chars.count {
            let ch = chars[i]
            if ch.isWhitespace {
                i += 1
                continue
            }
            if ",.!?:;\"".contains(ch) {
                tokens.append(String(ch))
                i += 1
                continue
            }
            // CJK greedy longest-match against zhLexicon
            if let scalar = ch.unicodeScalars.first,
               (0x4E00 ... 0x9FFF).contains(scalar.value) || (0x3400 ... 0x4DBF).contains(scalar.value) {
                var matched: String? = nil
                var matchedLen = 1
                let upper = min(maxZhLen, chars.count - i)
                if upper >= 1 {
                    for len in stride(from: upper, through: 1, by: -1) {
                        let sub = String(chars[i ..< (i + len)])
                        if let ipa = zhLexicon[sub] {
                            matched = ipa
                            matchedLen = len
                            break
                        }
                    }
                }
                if let matched {
                    tokens.append(matched)
                }
                i += matchedLen
                continue
            }
            // ASCII / English word
            if ch.isLetter || ch.isNumber || ch == "'" || ch == "-" {
                var j = i
                while j < chars.count && (chars[j].isLetter || chars[j].isNumber || chars[j] == "'" || chars[j] == "-") {
                    j += 1
                }
                let word = String(chars[i ..< j]).lowercased()
                if let ipa = enLexicon[word] {
                    tokens.append(ipa)
                } else {
                    tokens.append(word)
                }
                i = j
                continue
            }
            i += 1
        }
        return tokens.joined(separator: " ")
    }
}

// MARK: - Helpers

private func detectLanguage(_ text: String, requested: String?) -> String {
    if let requested {
        let trimmed = requested.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "zh-CN" || trimmed == "en-US" {
            return trimmed
        }
    }
    for scalar in text.unicodeScalars {
        let v = scalar.value
        if (0x4E00 ... 0x9FFF).contains(v) || (0x3400 ... 0x4DBF).contains(v) || (0x3000 ... 0x303F).contains(v) {
            return "zh-CN"
        }
    }
    return "en-US"
}

private func extractMonoSamples(_ array: MaterializedArray) -> [Float] {
    let f = array.asType(.float32)
    if f.ndim == 1 {
        return f.asArray(Float.self)
    }
    if f.ndim == 2 && f.dim(0) == 1 {
        return f[0].asArray(Float.self)
    }
    return f.reshaped(-1).asArray(Float.self)
}

private final class StreamState: @unchecked Sendable {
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

// MARK: - Persistent Kokoro ONNX Worker

private let kokoroSpeakerIDs: [String: Int] = [
    "af_bella": 2, "af_heart": 3,
    "am_adam": 11, "am_michael": 16, "am_onyx": 17, "am_puck": 18,
    "bf_emma": 21, "bm_george": 26,
    "zf_xiaobei": 45, "zf_xiaoni": 46, "zf_xiaoxiao": 47, "zf_xiaoyi": 48,
    "zm_yunjian": 49, "zm_yunxi": 50, "zm_yunxia": 51, "zm_yunyang": 52,
]

private final class KokoroONNXWorker: @unchecked Sendable {
    private let process: Process
    private let stdinHandle: FileHandle
    private let stdoutHandle: FileHandle
    private let lock = NSLock()
    let sampleRate: Int

    init() throws {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: ".local/cpu/.venv/bin/python")
        proc.arguments = ["-u", "tools/web-demo/kokoro_onnx_worker.py"]
        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.standardError
        try proc.run()

        self.process = proc
        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutHandle = outPipe.fileHandleForReading

        var lineData = Data()
        while true {
            let chunk = self.stdoutHandle.readData(ofLength: 1)
            if chunk.isEmpty {
                throw NSError(domain: "VoiceDemo", code: 500, userInfo: [NSLocalizedDescriptionKey: "kokoro_onnx_worker exited before READY"])
            }
            if chunk[0] == 0x0A { break }
            lineData.append(chunk)
        }
        let line = String(data: lineData, encoding: .utf8) ?? ""
        let parts = line.split(separator: " ")
        guard parts.count == 2, parts[0] == "READY", let sr = Int(parts[1]) else {
            throw NSError(domain: "VoiceDemo", code: 500, userInfo: [NSLocalizedDescriptionKey: "Unexpected worker handshake: \(line)"])
        }
        self.sampleRate = sr
    }

    deinit {
        if process.isRunning {
            process.terminate()
        }
    }

    func synthesize(text: String, voice: String) throws -> [Float] {
        let sid = kokoroSpeakerIDs[voice] ?? 50
        let payload = try JSONSerialization.data(withJSONObject: ["text": text, "sid": sid, "speed": 1.0])
        var line = payload
        line.append(0x0A)

        return try lock.withLock {
            try stdinHandle.write(contentsOf: line)
            let lenData = try stdoutHandle.read(upToCount: 4) ?? Data()
            guard lenData.count == 4 else {
                throw NSError(domain: "VoiceDemo", code: 500, userInfo: [NSLocalizedDescriptionKey: "kokoro_onnx_worker EOF"])
            }
            let byteCount = Int(lenData.withUnsafeBytes { $0.load(as: UInt32.self).littleEndian })
            guard byteCount > 0, byteCount % 4 == 0 else { return [] }
            var pcmData = Data()
            pcmData.reserveCapacity(byteCount)
            while pcmData.count < byteCount {
                let part = try stdoutHandle.read(upToCount: byteCount - pcmData.count) ?? Data()
                if part.isEmpty { break }
                pcmData.append(part)
            }
            guard pcmData.count == byteCount else { return [] }
            return pcmData.withUnsafeBytes { raw in
                Array(raw.bindMemory(to: Float.self))
            }
        }
    }
}

// MARK: - Multi-Model Coordinator

private enum LoadedModel: @unchecked Sendable {
    case mlxFast(MLXSpeechBackend)
    case generic(any SpeechGenerationModel, sampleRate: Int)
    case kokoroONNX(KokoroONNXWorker)

    var sampleRate: Int {
        switch self {
        case .mlxFast(let backend):
            return Int(backend.metadata["sample_rate"] ?? "24000") ?? 24000
        case .generic(_, let sr):
            return sr
        case .kokoroONNX(let worker):
            return worker.sampleRate
        }
    }
}

private actor GenerationCoordinator {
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

    func loadModel(id: String, preferredVoice: String? = nil, warmup: Bool = false) async throws -> (sampleRate: Int, loadMs: Double) {
        guard let spec = findModel(id) else {
            throw NSError(domain: "VoiceDemo", code: 404, userInfo: [NSLocalizedDescriptionKey: "Unknown model id: \(id)"])
        }
        if activeModelID == id, let loaded = activeModel {
            return (loaded.sampleRate, 0)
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
        let voice = preferredVoice.flatMap { v in spec.voices.contains(where: { $0.id == v }) ? v : nil } ?? spec.defaultVoice
        log("loading model '\(spec.id)' (voice=\(voice))...")

        let loaded: LoadedModel
        switch spec.id {
        case "kokoro-onnx":
            let worker = try KokoroONNXWorker()
            loaded = .kokoroONNX(worker)

        case "qwen3-0.6b":
            let backend = try await MLXBackendFactory.make([
                "voice": voice,
                "streaming_interval": String(streamingInterval),
            ])
            guard let mlx = backend as? MLXSpeechBackend else {
                throw NSError(domain: "VoiceDemo", code: 500, userInfo: [NSLocalizedDescriptionKey: "Expected MLXSpeechBackend"])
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
                    throw NSError(domain: "VoiceDemo", code: 500, userInfo: [NSLocalizedDescriptionKey: "Expected MLXSpeechBackend"])
                }
                loaded = .mlxFast(mlx)
            } catch {
                log("FastQwen3 rejected qwen3-1.7b (\(error)); falling back to TTS.loadModel")
                let m = try await TTS.loadModel(modelRepo: repoOrPath)
                loaded = .generic(m, sampleRate: m.sampleRate)
            }

        default:
            let repoOrPath = spec.isDownloaded ? (spec.localDir ?? spec.repo) : spec.repo
            let tp: TextProcessor? = (spec.id == "kokoro-82m") ? KokoroLexiconTextProcessor.shared : nil
            let m = try await TTS.loadModel(modelRepo: repoOrPath, textProcessor: tp)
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

    private func performWarmup(loaded: LoadedModel, spec: ModelSpec, voice: String) async {
        log("warming up '\(spec.id)'...")
        switch loaded {
        case .mlxFast(let backend):
            let req = Request(id: "warmup", lang: "zh-CN", text: "国航幺两三四，可以起飞。", seed: 42, stream: true)
            try? await backend.generate(req, speakerOverride: voice, instructionOverride: nil) { _, _ in }
        case .kokoroONNX, .generic:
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
        // Preempt any previous in-flight generation cleanly.
        if let prev = activeTask {
            prev.cancel()
            await prev.value
            activeTask = nil
        }

        let targetID = (modelID?.isEmpty == false ? modelID! : activeModelID)
        guard let spec = findModel(targetID) else {
            sendJSON(fd: fd, status: "400 Bad Request", ["error": "unknown model: \(targetID)"])
            return
        }

        if activeModelID != targetID || activeModel == nil {
            do {
                _ = try await loadModel(id: targetID, preferredVoice: requestedVoice, warmup: false)
            } catch {
                log("failed to switch to model '\(targetID)': \(error)")
                sendJSON(fd: fd, status: "500 Internal Server Error", ["error": "failed to load model \(targetID): \(error)"])
                return
            }
        }

        guard let loaded = activeModel else {
            sendJSON(fd: fd, status: "500 Internal Server Error", ["error": "no model loaded"])
            return
        }

        let effectiveVoice = requestedVoice.flatMap { v in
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
                "X-Stream: \(stream ? "true" : "false")",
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
                    } else if spec.id == "spark-tts" {
                        genVoice = effectiveVoice
                    }

                    if stream {
                        let audioStream = model.generateStream(
                            text: genText,
                            voice: genVoice,
                            refAudio: nil,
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
                            refAudio: nil,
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
                log(String(format: "%@ model=%@ voice=%@ lang=%@ stream=%@ chunks=%d dur=%.2fs ttfa=%.1fms total=%.1fms",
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

// MARK: - Server Entry

private func createListenSocket(host: String, port: UInt16) -> Int32 {
    let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else {
        log("socket() failed: \(errno)")
        exit(1)
    }
    var reuse: Int32 = 1
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = port.bigEndian
    if inet_pton(AF_INET, host, &addr.sin_addr) != 1 {
        log("invalid host IPv4 address: \(host)")
        exit(1)
    }

    let bindResult = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    guard bindResult == 0 else {
        log("bind(\(host):\(port)) failed: \(String(cString: strerror(errno)))")
        exit(1)
    }
    guard Darwin.listen(fd, 16) == 0 else {
        log("listen() failed: \(String(cString: strerror(errno)))")
        exit(1)
    }
    return fd
}

@main
struct VoiceDemoApp {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        let opts = parseOptions(CommandLine.arguments)
        let webRootURL = URL(fileURLWithPath: opts.webRoot, isDirectory: true)
        let indexURL = webRootURL.appendingPathComponent("index.html")

        let coordinator = GenerationCoordinator(streamingInterval: opts.streamingInterval)
        do {
            _ = try await coordinator.loadModel(id: opts.model, preferredVoice: opts.voice, warmup: opts.warmup)
        } catch {
            log("failed to load initial model '\(opts.model)': \(error)")
            exit(1)
        }

        let listenFD = createListenSocket(host: opts.host, port: opts.port)
        let urlString = "http://\(opts.host):\(opts.port)"
        log("READY \(urlString)")
        print("READY \(urlString)")
        fflush(stdout)

        let acceptQueue = DispatchQueue(label: "voice-demo.accept")
        while true {
            let clientFD = await withCheckedContinuation { (cont: CheckedContinuation<Int32, Never>) in
                acceptQueue.async {
                    var clientAddr = sockaddr()
                    var len = socklen_t(MemoryLayout<sockaddr>.size)
                    let fd = Darwin.accept(listenFD, &clientAddr, &len)
                    cont.resume(returning: fd)
                }
            }
            if clientFD < 0 { continue }

            var noSigPipe: Int32 = 1
            setsockopt(clientFD, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

            Task.detached {
                defer { Darwin.close(clientFD) }
                guard let req = readHTTPRequest(fd: clientFD) else { return }

                switch (req.method, req.path) {
                case ("OPTIONS", _):
                    let header = [
                        "HTTP/1.1 204 No Content",
                        "Access-Control-Allow-Origin: *",
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS",
                        "Access-Control-Allow-Headers: Content-Type",
                        "Connection: close",
                        "",
                        "",
                    ].joined(separator: "\r\n")
                    _ = writeData(fd: clientFD, Data(header.utf8))

                case ("GET", "/"), ("GET", "/index.html"):
                    do {
                        let html = try Data(contentsOf: indexURL)
                        sendResponse(fd: clientFD, status: "200 OK",
                                     contentType: "text/html; charset=utf-8", body: html)
                    } catch {
                        sendResponse(fd: clientFD, status: "500 Internal Server Error",
                                     contentType: "text/plain; charset=utf-8",
                                     body: Data("Missing index.html at \(indexURL.path)".utf8))
                    }

                case ("GET", "/api/info"):
                    let activeID = await coordinator.currentModelID
                    let sr = await coordinator.currentSampleRate
                    sendJSON(fd: clientFD, [
                        "status": "ready",
                        "backend": "mlx-swift",
                        "activeModel": activeID,
                        "sampleRate": sr,
                        "streamingInterval": opts.streamingInterval,
                    ])

                case ("GET", "/api/models"):
                    let activeID = await coordinator.currentModelID
                    let sr = await coordinator.currentSampleRate
                    sendJSON(fd: clientFD, [
                        "activeModel": activeID,
                        "sampleRate": sr,
                        "models": modelCatalog.map { $0.toJSON() },
                    ])

                case ("POST", "/api/model/load"):
                    guard let json = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any],
                          let modelID = json["model"] as? String else {
                        sendJSON(fd: clientFD, status: "400 Bad Request", ["error": "missing JSON field 'model'"])
                        return
                    }
                    let voice = json["voice"] as? String
                    do {
                        let res = try await coordinator.loadModel(id: modelID, preferredVoice: voice, warmup: false)
                        sendJSON(fd: clientFD, [
                            "status": "ready",
                            "activeModel": modelID,
                            "sampleRate": res.sampleRate,
                            "loadMs": res.loadMs,
                        ])
                    } catch {
                        sendJSON(fd: clientFD, status: "500 Internal Server Error", ["error": "\(error)"])
                    }

                case ("POST", "/api/tts/stream"):
                    guard let json = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any],
                          let rawText = json["text"] as? String else {
                        sendJSON(fd: clientFD, status: "400 Bad Request", ["error": "missing JSON field 'text'"])
                        return
                    }
                    let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !text.isEmpty else {
                        sendJSON(fd: clientFD, status: "400 Bad Request", ["error": "text must not be empty"])
                        return
                    }
                    let lang = detectLanguage(text, requested: json["lang"] as? String)
                    let stream = (json["stream"] as? Bool) ?? true
                    let seed: UInt64 = (json["seed"] as? NSNumber)?.uint64Value ?? 42
                    let modelID = json["model"] as? String
                    let voice = json["voice"] as? String
                    let style = json["style"] as? String
                    await coordinator.run(
                        fd: clientFD,
                        modelID: modelID,
                        voice: voice,
                        style: style,
                        text: text,
                        lang: lang,
                        stream: stream,
                        seed: seed
                    )

                default:
                    sendJSON(fd: clientFD, status: "404 Not Found", ["error": "not found"])
                }
            }
        }
    }
}
