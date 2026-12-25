import Foundation
import MLX

// MARK: - Quantization config

struct FastQuantizationSpec: Decodable, Sendable {
    let bits: Int
    let groupSize: Int
    let mode: String

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        bits = try c.decodeIfPresent(Int.self, forKey: .bits) ?? 8
        groupSize = try c.decodeIfPresent(Int.self, forKey: .groupSize) ?? 64
        mode = try c.decodeIfPresent(String.self, forKey: .mode) ?? "affine"
    }
}

// MARK: - Flexible config value helpers

enum FastSpkIdValue: Decodable, Sendable {
    case single(Int)
    case array([Int])

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let v = try? c.decode(Int.self) {
            self = .single(v)
        } else {
            self = .array(try c.decode([Int].self))
        }
    }

    var intValue: Int {
        switch self {
        case .single(let v): return v
        case .array(let a): return a.first ?? 0
        }
    }
}

enum FastSpkDialectValue: Decodable, Sendable {
    case bool(Bool)
    case string(String)

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let v = try? c.decode(Bool.self) {
            self = .bool(v)
        } else {
            self = .string(try c.decode(String.self))
        }
    }

    var isDialect: Bool {
        switch self {
        case .bool(let v): return v
        case .string: return true
        }
    }

    var dialectName: String? {
        switch self {
        case .bool: return nil
        case .string(let s): return s
        }
    }
}

// MARK: - Code Predictor config

struct FastCodePredictorConfig: Decodable, Sendable {
    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let attentionBias: Bool
    let numCodeGroups: Int

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case attentionBias = "attention_bias"
        case numCodeGroups = "num_code_groups"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 2048
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1024
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 5
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 8
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        numCodeGroups = try c.decodeIfPresent(Int.self, forKey: .numCodeGroups) ?? 16
    }
}

// MARK: - Talker config

struct FastTalkerConfig: Decodable, Sendable {
    let codePredictorConfig: FastCodePredictorConfig
    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let maxPositionEmbeddings: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let attentionBias: Bool
    let numCodeGroups: Int
    let textHiddenSize: Int
    let textVocabSize: Int
    let codecEosTokenId: Int
    let codecThinkId: Int
    let codecNothinkId: Int
    let codecThinkBosId: Int
    let codecThinkEosId: Int
    let codecPadId: Int
    let codecBosId: Int
    let codecLanguageId: [String: Int]
    let spkId: [String: FastSpkIdValue]
    let spkIsDialect: [String: FastSpkDialectValue]

    enum CodingKeys: String, CodingKey {
        case codePredictorConfig = "code_predictor_config"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case attentionBias = "attention_bias"
        case numCodeGroups = "num_code_groups"
        case textHiddenSize = "text_hidden_size"
        case textVocabSize = "text_vocab_size"
        case codecEosTokenId = "codec_eos_token_id"
        case codecThinkId = "codec_think_id"
        case codecNothinkId = "codec_nothink_id"
        case codecThinkBosId = "codec_think_bos_id"
        case codecThinkEosId = "codec_think_eos_id"
        case codecPadId = "codec_pad_id"
        case codecBosId = "codec_bos_id"
        case codecLanguageId = "codec_language_id"
        case spkId = "spk_id"
        case spkIsDialect = "spk_is_dialect"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let cp = try c.decodeIfPresent(FastCodePredictorConfig.self, forKey: .codePredictorConfig) {
            codePredictorConfig = cp
        } else {
            codePredictorConfig = try JSONDecoder().decode(FastCodePredictorConfig.self, from: Data("{}".utf8))
        }
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 3072
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1024
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 28
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 8
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        numCodeGroups = try c.decodeIfPresent(Int.self, forKey: .numCodeGroups) ?? 16
        textHiddenSize = try c.decodeIfPresent(Int.self, forKey: .textHiddenSize) ?? 2048
        textVocabSize = try c.decodeIfPresent(Int.self, forKey: .textVocabSize) ?? 151936
        codecEosTokenId = try c.decodeIfPresent(Int.self, forKey: .codecEosTokenId) ?? 2150
        codecThinkId = try c.decodeIfPresent(Int.self, forKey: .codecThinkId) ?? 2154
        codecNothinkId = try c.decodeIfPresent(Int.self, forKey: .codecNothinkId) ?? 2155
        codecThinkBosId = try c.decodeIfPresent(Int.self, forKey: .codecThinkBosId) ?? 2156
        codecThinkEosId = try c.decodeIfPresent(Int.self, forKey: .codecThinkEosId) ?? 2157
        codecPadId = try c.decodeIfPresent(Int.self, forKey: .codecPadId) ?? 2148
        codecBosId = try c.decodeIfPresent(Int.self, forKey: .codecBosId) ?? 2149
        codecLanguageId = try c.decodeIfPresent([String: Int].self, forKey: .codecLanguageId) ?? [:]
        spkId = try c.decodeIfPresent([String: FastSpkIdValue].self, forKey: .spkId) ?? [:]
        spkIsDialect = try c.decodeIfPresent([String: FastSpkDialectValue].self, forKey: .spkIsDialect) ?? [:]
    }
}

// MARK: - Top-level Model config

struct FastQwen3ModelConfig: Decodable, Sendable {
    let talkerConfig: FastTalkerConfig
    let quantization: FastQuantizationSpec?
    let ttsModelType: String
    let ttsModelSize: String
    let ttsPadTokenId: Int
    let ttsBosTokenId: Int
    let ttsEosTokenId: Int
    let sampleRate: Int

    enum CodingKeys: String, CodingKey {
        case talkerConfig = "talker_config"
        case quantization
        case quantizationConfig = "quantization_config"
        case ttsModelType = "tts_model_type"
        case ttsModelSize = "tts_model_size"
        case ttsPadTokenId = "tts_pad_token_id"
        case ttsBosTokenId = "tts_bos_token_id"
        case ttsEosTokenId = "tts_eos_token_id"
        case sampleRate = "sample_rate"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        talkerConfig = try c.decode(FastTalkerConfig.self, forKey: .talkerConfig)
        let q1 = try c.decodeIfPresent(FastQuantizationSpec.self, forKey: .quantization)
        let q2 = try c.decodeIfPresent(FastQuantizationSpec.self, forKey: .quantizationConfig)
        quantization = q1 ?? q2
        ttsModelType = try c.decodeIfPresent(String.self, forKey: .ttsModelType) ?? "custom_voice"
        ttsModelSize = try c.decodeIfPresent(String.self, forKey: .ttsModelSize) ?? "0b6"
        ttsPadTokenId = try c.decodeIfPresent(Int.self, forKey: .ttsPadTokenId) ?? 151671
        ttsBosTokenId = try c.decodeIfPresent(Int.self, forKey: .ttsBosTokenId) ?? 151672
        ttsEosTokenId = try c.decodeIfPresent(Int.self, forKey: .ttsEosTokenId) ?? 151673
        sampleRate = try c.decodeIfPresent(Int.self, forKey: .sampleRate) ?? 24000
    }
}

// MARK: - Speech Tokenizer Decoder config

struct FastTokenizerDecoderConfig: Decodable, Sendable {
    let attentionBias: Bool
    let latentDim: Int
    let codebookDim: Int
    let codebookSize: Int
    let decoderDim: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let layerScaleInitialScale: Float
    let maxPositionEmbeddings: Int
    let headDim: Int
    let numAttentionHeads: Int
    let numHiddenLayers: Int
    let numKeyValueHeads: Int
    let numQuantizers: Int
    let numSemanticQuantizers: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let slidingWindow: Int
    let upsampleRates: [Int]
    let upsamplingRatios: [Int]

    enum CodingKeys: String, CodingKey {
        case attentionBias = "attention_bias"
        case latentDim = "latent_dim"
        case codebookDim = "codebook_dim"
        case codebookSize = "codebook_size"
        case decoderDim = "decoder_dim"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case layerScaleInitialScale = "layer_scale_initial_scale"
        case maxPositionEmbeddings = "max_position_embeddings"
        case headDim = "head_dim"
        case numAttentionHeads = "num_attention_heads"
        case numHiddenLayers = "num_hidden_layers"
        case numKeyValueHeads = "num_key_value_heads"
        case numQuantizers = "num_quantizers"
        case numSemanticQuantizers = "num_semantic_quantizers"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case slidingWindow = "sliding_window"
        case upsampleRates = "upsample_rates"
        case upsamplingRatios = "upsampling_ratios"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        latentDim = try c.decodeIfPresent(Int.self, forKey: .latentDim) ?? 1024
        codebookDim = try c.decodeIfPresent(Int.self, forKey: .codebookDim) ?? 512
        codebookSize = try c.decodeIfPresent(Int.self, forKey: .codebookSize) ?? 2048
        decoderDim = try c.decodeIfPresent(Int.self, forKey: .decoderDim) ?? 1536
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 512
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 1024
        layerScaleInitialScale = try c.decodeIfPresent(Float.self, forKey: .layerScaleInitialScale) ?? 0.01
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 8000
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 64
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 8
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 16
        numQuantizers = try c.decodeIfPresent(Int.self, forKey: .numQuantizers) ?? 16
        numSemanticQuantizers = try c.decodeIfPresent(Int.self, forKey: .numSemanticQuantizers) ?? 1
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10000
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 72
        upsampleRates = try c.decodeIfPresent([Int].self, forKey: .upsampleRates) ?? [8, 5, 4, 3]
        upsamplingRatios = try c.decodeIfPresent([Int].self, forKey: .upsamplingRatios) ?? [2, 2]
    }
}

struct FastTokenizerConfig: Decodable, Sendable {
    let decoderConfig: FastTokenizerDecoderConfig
    let decodeUpsampleRate: Int
    let outputSampleRate: Int

    enum CodingKeys: String, CodingKey {
        case decoderConfig = "decoder_config"
        case decodeUpsampleRate = "decode_upsample_rate"
        case outputSampleRate = "output_sample_rate"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let dc = try c.decodeIfPresent(FastTokenizerDecoderConfig.self, forKey: .decoderConfig) {
            decoderConfig = dc
        } else {
            decoderConfig = try JSONDecoder().decode(FastTokenizerDecoderConfig.self, from: Data("{}".utf8))
        }
        decodeUpsampleRate = try c.decodeIfPresent(Int.self, forKey: .decodeUpsampleRate) ?? 1920
        outputSampleRate = try c.decodeIfPresent(Int.self, forKey: .outputSampleRate) ?? 24000
    }
}

// MARK: - Decoder dtype setting

enum FastDecoderDType: String, Sendable {
    case bfloat16
    case float16
    case float32

    var mlxDType: DType {
        switch self {
        case .bfloat16: return .bfloat16
        case .float16: return .float16
        case .float32: return .float32
        }
    }
}
