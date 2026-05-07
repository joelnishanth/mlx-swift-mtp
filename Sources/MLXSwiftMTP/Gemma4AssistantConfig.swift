// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.
//
// Port of huggingface/transformers gemma4_assistant configuration.

import Foundation

/// Top-level configuration for the Gemma 4 MTP assistant ("gemma4_assistant").
public struct Gemma4AssistantConfig: Codable, Sendable {
    public var modelType: String = "gemma4_assistant"
    public var backboneHiddenSize: Int = 2560
    public var numCentroids: Int = 2048
    public var centroidIntermediateTopK: Int = 32
    public var useOrderedEmbeddings: Bool = true
    public var tieWordEmbeddings: Bool = true
    public var textConfig: Gemma4AssistantTextConfig

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case backboneHiddenSize = "backbone_hidden_size"
        case numCentroids = "num_centroids"
        case centroidIntermediateTopK = "centroid_intermediate_top_k"
        case useOrderedEmbeddings = "use_ordered_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case textConfig = "text_config"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4_assistant"
        self.backboneHiddenSize = try container.decodeIfPresent(Int.self, forKey: .backboneHiddenSize) ?? 2560
        self.numCentroids = try container.decodeIfPresent(Int.self, forKey: .numCentroids) ?? 2048
        self.centroidIntermediateTopK = try container.decodeIfPresent(Int.self, forKey: .centroidIntermediateTopK) ?? 32
        self.useOrderedEmbeddings = try container.decodeIfPresent(Bool.self, forKey: .useOrderedEmbeddings) ?? true
        self.tieWordEmbeddings = try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        self.textConfig = try container.decode(Gemma4AssistantTextConfig.self, forKey: .textConfig)
    }
}

/// Text sub-config for the assistant drafter model (the small 4-layer transformer).
public struct Gemma4AssistantTextConfig: Codable, Sendable {
    public var modelType: String = "gemma4_text"
    public var hiddenSize: Int = 256
    public var numHiddenLayers: Int = 4
    public var intermediateSize: Int = 2048
    public var numAttentionHeads: Int = 4
    public var headDim: Int = 256
    public var globalHeadDim: Int = 512
    public var rmsNormEps: Float = 1e-6
    public var vocabSize: Int = 262144
    public var numKeyValueHeads: Int = 2
    public var numGlobalKeyValueHeads: Int?
    public var numKvSharedLayers: Int = 4
    public var slidingWindow: Int = 512
    public var maxPositionEmbeddings: Int = 131072
    public var attentionKeqV: Bool = false
    public var layerTypes: [String] = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    public var tieWordEmbeddings: Bool = true
    public var hiddenActivation: String = "gelu_pytorch_tanh"
    public var useDoubleWideMlp: Bool = false
    public var vocabSizePerLayerInput: Int = 0
    public var hiddenSizePerLayerInput: Int = 0
    public var ropeParameters: [String: [String: RopeValue]]?

    public var slidingRopeTheta: Float = 10000.0
    public var fullRopeTheta: Float = 1_000_000.0
    public var fullPartialRotaryFactor: Float = 0.25

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case globalHeadDim = "global_head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabSize = "vocab_size"
        case numKeyValueHeads = "num_key_value_heads"
        case numGlobalKeyValueHeads = "num_global_key_value_heads"
        case numKvSharedLayers = "num_kv_shared_layers"
        case slidingWindow = "sliding_window"
        case maxPositionEmbeddings = "max_position_embeddings"
        case attentionKeqV = "attention_k_eq_v"
        case layerTypes = "layer_types"
        case tieWordEmbeddings = "tie_word_embeddings"
        case hiddenActivation = "hidden_activation"
        case useDoubleWideMlp = "use_double_wide_mlp"
        case vocabSizePerLayerInput = "vocab_size_per_layer_input"
        case hiddenSizePerLayerInput = "hidden_size_per_layer_input"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4_text"
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 256
        self.numHiddenLayers = try container.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 4
        self.intermediateSize = try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 2048
        self.numAttentionHeads = try container.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 4
        self.headDim = try container.decodeIfPresent(Int.self, forKey: .headDim) ?? 256
        self.globalHeadDim = try container.decodeIfPresent(Int.self, forKey: .globalHeadDim) ?? 512
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.vocabSize = try container.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 262144
        self.numKeyValueHeads = try container.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 2
        self.numGlobalKeyValueHeads = try container.decodeIfPresent(Int.self, forKey: .numGlobalKeyValueHeads)
        self.numKvSharedLayers = try container.decodeIfPresent(Int.self, forKey: .numKvSharedLayers) ?? 4
        self.slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 512
        self.maxPositionEmbeddings = try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        self.attentionKeqV = try container.decodeIfPresent(Bool.self, forKey: .attentionKeqV) ?? false
        self.layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes)
            ?? ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
        self.tieWordEmbeddings = try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        self.hiddenActivation = try container.decodeIfPresent(String.self, forKey: .hiddenActivation) ?? "gelu_pytorch_tanh"
        self.useDoubleWideMlp = try container.decodeIfPresent(Bool.self, forKey: .useDoubleWideMlp) ?? false
        self.vocabSizePerLayerInput = try container.decodeIfPresent(Int.self, forKey: .vocabSizePerLayerInput) ?? 0
        self.hiddenSizePerLayerInput = try container.decodeIfPresent(Int.self, forKey: .hiddenSizePerLayerInput) ?? 0
        self.ropeParameters = try container.decodeIfPresent([String: [String: RopeValue]].self, forKey: .ropeParameters)

        if let ropeParams = ropeParameters {
            if let sliding = ropeParams["sliding_attention"] {
                self.slidingRopeTheta = sliding["rope_theta"]?.asFloat() ?? 10000.0
            }
            if let full = ropeParams["full_attention"] {
                self.fullRopeTheta = full["rope_theta"]?.asFloat() ?? 1_000_000.0
                self.fullPartialRotaryFactor = full["partial_rotary_factor"]?.asFloat() ?? 0.25
            }
        }
    }
}

/// Flexible JSON value that can be a string, int, or float (for rope_parameters).
public enum RopeValue: Codable, Sendable {
    case string(String)
    case int(Int)
    case float(Float)

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let v = try? container.decode(Int.self) {
            self = .int(v)
        } else if let v = try? container.decode(Float.self) {
            self = .float(v)
        } else if let v = try? container.decode(String.self) {
            self = .string(v)
        } else {
            throw DecodingError.typeMismatch(
                RopeValue.self,
                .init(codingPath: decoder.codingPath, debugDescription: "Expected string, int, or float")
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let v): try container.encode(v)
        case .int(let v): try container.encode(v)
        case .float(let v): try container.encode(v)
        }
    }

    public func asFloat() -> Float? {
        switch self {
        case .float(let v): return v
        case .int(let v): return Float(v)
        case .string(let v): return Float(v)
        }
    }
}
