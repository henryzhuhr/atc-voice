import BackendMLX
import Foundation

// MARK: - Model Catalog

struct VoiceOption {
  let id: String
  let label: String
  let lang: String  // "zh-CN", "en-US", or "auto"
}

struct ModelSpec {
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
    guard let localDir else { return false }
    let fm = FileManager.default
    if id == "qwen3-0.6b" {
      return ["config.json", "model.safetensors", "speech_tokenizer/model.safetensors"]
        .allSatisfy { fm.fileExists(atPath: localDir + "/" + $0) }
    }
    if id == "kokoro-v11-zh" {
      return voices.contains { $0.id == defaultVoice }
        && ["config.json", "kokoro-v1_1-zh.safetensors", "lexicon-zh.txt", "lexicon-us-en.txt"]
          .allSatisfy { fm.fileExists(atPath: localDir + "/" + $0) }
    }
    if localDir.hasSuffix(".onnx") || localDir.hasSuffix(".aimodel") {
      return fm.fileExists(atPath: localDir)
    }
    guard let items = try? fm.contentsOfDirectory(atPath: localDir) else { return false }
    return items.contains { $0.hasSuffix(".safetensors") }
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

let qwen3Voices: [VoiceOption] = [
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

private let kokoroZHPath = ".local/kokoro-voices/v11"
private let kokoroZHVoices: [VoiceOption] = {
  let files = (try? FileManager.default.contentsOfDirectory(atPath: kokoroZHPath + "/voices")) ?? []
  return files.filter { $0.hasSuffix(".safetensors") }.sorted().map {
    let id = String($0.dropLast(".safetensors".count))
    return VoiceOption(id: id, label: id, lang: "auto")
  }
}()

let modelCatalog: [ModelSpec] = [
  ModelSpec(
    id: "kokoro-v11-zh", name: "Kokoro 82M v1.1-zh (MLX)",
    badge: "24 kHz · 整句合成 · \(kokoroZHVoices.count) 个预设",
    repo: "hexgrad/Kokoro-82M-v1.1-zh", localDir: kokoroZHPath, sampleRate: 24000,
    supportsStyle: false, stylePlaceholder: "", defaultVoice: "zf_001", voices: kokoroZHVoices
  ),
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
    id: "cosyvoice2-coreai",
    name: "CosyVoice 2 0.5B (Apple Core AI · 中英自然音色)",
    badge: "24kHz · Core AI 原生 (auto) · RTF 0.64",
    repo: "FunAudioLLM/CosyVoice2-0.5B",
    localDir: ".local/coreai/cosyvoice2/hift.aimodel",
    sampleRate: 24000,
    supportsStyle: false,
    stylePlaceholder: "",
    defaultVoice: "zh_male",
    voices: [
      VoiceOption(id: "zh_male", label: "zh_male · 中文参考男声 云希", lang: "zh-CN"),
      VoiceOption(id: "zh_female", label: "zh_female · 中文参考女声 晓晓", lang: "zh-CN"),
      VoiceOption(id: "en_male", label: "en_male · 美式参考男声 Michael", lang: "en-US"),
    ]
  ),
  ModelSpec(
    id: "cosyvoice3-coreai",
    name: "Fun-CosyVoice 3 0.5B (Apple Core AI · DiT)",
    badge: "24kHz · Core AI 原生 (auto) · RTF 1.62",
    repo: "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    localDir: ".local/coreai/cosyvoice3/hift.aimodel",
    sampleRate: 24000,
    supportsStyle: false,
    stylePlaceholder: "",
    defaultVoice: "zh_male",
    voices: [
      VoiceOption(id: "zh_male", label: "zh_male · 中文参考男声 云希", lang: "zh-CN"),
      VoiceOption(id: "zh_female", label: "zh_female · 中文参考女声 晓晓", lang: "zh-CN"),
      VoiceOption(id: "en_male", label: "en_male · 美式参考男声 Michael", lang: "en-US"),
    ]
  ),
  ModelSpec(
    id: "kokoro-coreai",
    name: "Kokoro 82M (Apple Core AI · CPU/AMX 极速)",
    badge: "24kHz · Core AI (CPU/AMX) · 按句准流式 · RTF 0.07",
    repo: "apple-coreai/kokoro-82m",
    localDir: ".local/coreai/kokoro_decoder.aimodel",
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
      VoiceOption(
        id: "male, calm, authoritative, clear, brisk pace", label: "沉稳干练男声 · 塔台感", lang: "auto"),
      VoiceOption(id: "male, low pitch, steady, crisp voice", label: "低沉果断男声", lang: "auto"),
      VoiceOption(
        id: "female, clear, natural, confident, brisk pace", label: "自然清晰女声", lang: "auto"),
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
      VoiceOption(id: "default", label: "默认自然口语 (48 kHz)", lang: "auto")
    ]
  ),
  ModelSpec(
    id: "chatterbox",
    name: "Chatterbox TTS (fp16 · MIT · 英文零样本克隆)",
    badge: "24kHz · 英文克隆 · 本地参考音",
    repo: "mlx-community/Chatterbox-TTS-fp16",
    localDir: ".local/demo-models/chatterbox-tts-fp16",
    sampleRate: 24000,
    supportsStyle: false,
    stylePlaceholder: "",
    defaultVoice: "en_male",
    voices: [
      VoiceOption(id: "en_male", label: "en_male · 美式参考男声 (Michael)", lang: "en-US"),
      VoiceOption(id: "en_british", label: "en_british · 英式参考男声 (George)", lang: "en-US"),
      VoiceOption(id: "en_female", label: "en_female · 美式参考女声 (Heart)", lang: "en-US"),
    ]
  ),
  ModelSpec(
    id: "orpheus",
    name: "Orpheus 3B (4-bit · Apache 2.0 · 英文流式)",
    badge: "24kHz · 英文多口音",
    repo: "mlx-community/orpheus-3b-0.1-ft-4bit",
    localDir: ".local/demo-models/orpheus-3b-0.1-ft-4bit",
    sampleRate: 24000,
    supportsStyle: false,
    stylePlaceholder: "",
    defaultVoice: "leo",
    voices: [
      VoiceOption(id: "leo", label: "leo · 英文男声", lang: "en-US"),
      VoiceOption(id: "dan", label: "dan · 英文男声", lang: "en-US"),
      VoiceOption(id: "zac", label: "zac · 英文男声", lang: "en-US"),
      VoiceOption(id: "tara", label: "tara · 英文女声", lang: "en-US"),
      VoiceOption(id: "leah", label: "leah · 英文女声", lang: "en-US"),
      VoiceOption(id: "jess", label: "jess · 英文女声", lang: "en-US"),
      VoiceOption(id: "mia", label: "mia · 英文女声", lang: "en-US"),
      VoiceOption(id: "zoe", label: "zoe · 英文女声", lang: "en-US"),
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
    localDir: MLXBackendFactory.localQwenDirectory(),
    sampleRate: 24000,
    supportsStyle: true,
    stylePlaceholder: "0.6B 对风格指令响应较弱，例如：语速快、干练沉稳",
    defaultVoice: "Dylan",
    voices: qwen3Voices
  ),
]

func findModel(_ id: String) -> ModelSpec? {
  modelCatalog.first { $0.id == id }
}
