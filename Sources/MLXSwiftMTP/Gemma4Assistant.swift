// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.
//
// Swift port of the Gemma 4 MTP assistant drafter model.
// Reference: huggingface/transformers gemma4_assistant/modeling_gemma4_assistant.py
//
// The assistant is a small transformer (~78M params) that:
// 1. Takes concatenated [backbone_last_hidden_state, token_embedding] as input
// 2. Down-projects from 2 * backbone_hidden_size to drafter hidden_size
// 3. Runs through 4 transformer layers (sharing KV with backbone)
// 4. Up-projects back to backbone_hidden_size
// 5. Produces logits via centroid-masked embedder or standard lm_head

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

// MARK: - Attention

/// Attention module for the assistant drafter, matching Gemma4 attention patterns.
/// Supports both sliding window and full attention, with shared KV from backbone.
class AssistantAttention: Module {
    let layerType: String
    let isSliding: Bool
    let effectiveHeadDim: Int
    let nHeads: Int
    let nKvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ config: Gemma4AssistantTextConfig, layerIdx: Int) {
        self.layerType = config.layerTypes[layerIdx]
        self.isSliding = layerType == "sliding_attention"

        self.effectiveHeadDim = isSliding ? config.headDim : config.globalHeadDim
        self.nHeads = config.numAttentionHeads
        self.nKvHeads = config.numKeyValueHeads
        self.scale = 1.0

        let dim = config.hiddenSize
        self._qProj.wrappedValue = Linear(dim, nHeads * effectiveHeadDim, bias: false)
        self._kProj.wrappedValue = Linear(dim, nKvHeads * effectiveHeadDim, bias: false)
        self._vProj.wrappedValue = Linear(dim, nKvHeads * effectiveHeadDim, bias: false)
        self._oProj.wrappedValue = Linear(nHeads * effectiveHeadDim, dim, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: effectiveHeadDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: effectiveHeadDim, eps: config.rmsNormEps)

        super.init()
    }

    /// Forward pass with optional shared KV states from the backbone model.
    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        sharedKV: (MLXArray, MLXArray)? = nil
    ) -> MLXArray {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        var queries = qProj(x).reshaped(B, L, nHeads, effectiveHeadDim)
        queries = qNorm(queries)
        queries = queries.transposed(0, 2, 1, 3)

        let keys: MLXArray
        let values: MLXArray

        if let (sharedK, sharedV) = sharedKV {
            keys = sharedK
            values = sharedV
        } else {
            var k = kProj(x).reshaped(B, L, nKvHeads, effectiveHeadDim)
            k = kNorm(k)
            keys = k.transposed(0, 2, 1, 3)
            values = vProj(x).reshaped(B, L, nKvHeads, effectiveHeadDim).transposed(0, 2, 1, 3)
        }

        var adjustedMask = mask
        if case .array(let maskArray) = mask {
            let keysSeqLen = keys.dim(2)
            if maskArray.dim(-1) != keysSeqLen {
                adjustedMask = .array(maskArray[.ellipsis, 0 ..< keysSeqLen])
            }
        }

        let output = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: adjustedMask ?? .none
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return oProj(output)
    }
}

// MARK: - MLP

class AssistantMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: Gemma4AssistantTextConfig) {
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(geluApproximate(gateProj(x)) * upProj(x))
    }
}

// MARK: - Decoder Layer

class AssistantDecoderLayer: Module {
    let layerType: String

    @ModuleInfo(key: "self_attn") var selfAttn: AssistantAttention
    @ModuleInfo var mlp: AssistantMLP
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayernorm: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayernorm: RMSNorm

    init(_ config: Gemma4AssistantTextConfig, layerIdx: Int) {
        self.layerType = config.layerTypes[layerIdx]
        self._selfAttn.wrappedValue = AssistantAttention(config, layerIdx: layerIdx)
        self._mlp.wrappedValue = AssistantMLP(config)
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._preFeedforwardLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        sharedKV: (MLXArray, MLXArray)? = nil
    ) -> MLXArray {
        let residual = x
        let h = inputLayernorm(x)
        let attnOut = selfAttn(h, mask: mask, sharedKV: sharedKV)
        let postAttn = postAttentionLayernorm(attnOut)
        var out = residual + postAttn

        let residual2 = out
        out = preFeedforwardLayernorm(out)
        out = mlp(out)
        out = postFeedforwardLayernorm(out)
        out = residual2 + out

        return out
    }
}

// MARK: - Assistant Text Model (inner)

class AssistantTextModelInner: Module {
    let config: Gemma4AssistantTextConfig
    let embedScale: Float

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [AssistantDecoderLayer]
    @ModuleInfo var norm: RMSNorm

    init(_ config: Gemma4AssistantTextConfig) {
        self.config = config
        self.embedScale = Float(config.hiddenSize).squareRoot()

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map {
            AssistantDecoderLayer(config, layerIdx: $0)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)

        super.init()
    }

    /// Forward pass through the assistant text model.
    /// - Parameters:
    ///   - inputsEmbeds: Pre-projected embeddings [B, L, hidden_size]
    ///   - sharedKVStates: Per-layer-type shared KV from backbone
    func callAsFunction(
        _ inputsEmbeds: MLXArray,
        sharedKVStates: [String: (MLXArray, MLXArray)]? = nil
    ) -> MLXArray {
        var h = inputsEmbeds

        for layer in layers {
            let sharedKV = sharedKVStates?[layer.layerType]
            h = layer(h, mask: nil, sharedKV: sharedKV)
        }

        return norm(h)
    }
}

// MARK: - Gemma4AssistantModel (public)

/// The full Gemma 4 MTP assistant model.
///
/// Architecture (from HuggingFace transformers):
/// 1. `pre_projection`: Linear(2 * backbone_hidden_size, hidden_size) — down-projects
///    the concatenation of [backbone_last_hidden, token_embedding] into drafter space
/// 2. `model`: 4-layer Gemma4Text transformer with shared KV from backbone
/// 3. `post_projection`: Linear(hidden_size, backbone_hidden_size) — up-projects back
/// 4. `lm_head` or `masked_embedding`: produces logits over vocabulary
public class Gemma4AssistantModel: Module {
    let config: Gemma4AssistantConfig
    let vocabSize: Int
    let backboneHiddenSize: Int

    @ModuleInfo(key: "model") var textModel: AssistantTextModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    @ModuleInfo(key: "pre_projection") var preProjection: Linear
    @ModuleInfo(key: "post_projection") var postProjection: Linear
    @ModuleInfo(key: "masked_embedding") var maskedEmbedding: CentroidMaskedEmbedder?

    public init(_ config: Gemma4AssistantConfig) {
        self.config = config
        self.vocabSize = config.textConfig.vocabSize
        self.backboneHiddenSize = config.backboneHiddenSize
        let hiddenSize = config.textConfig.hiddenSize

        self._textModel.wrappedValue = AssistantTextModelInner(config.textConfig)
        self._lmHead.wrappedValue = Linear(hiddenSize, config.textConfig.vocabSize, bias: false)
        self._preProjection.wrappedValue = Linear(2 * config.backboneHiddenSize, hiddenSize, bias: false)
        self._postProjection.wrappedValue = Linear(hiddenSize, config.backboneHiddenSize, bias: false)

        if config.useOrderedEmbeddings {
            self._maskedEmbedding.wrappedValue = CentroidMaskedEmbedder(config)
        }

        super.init()
    }

    /// Represents the output of the assistant model's forward pass.
    public struct AssistantOutput {
        /// Up-projected hidden state back in backbone dimension space.
        public let projectedState: MLXArray
        /// Logits over the vocabulary [B, L, vocab_size].
        public let logits: MLXArray
    }

    /// Forward pass of the assistant drafter.
    /// - Parameters:
    ///   - inputsEmbeds: Concatenated [backbone_hidden, token_embedding] of shape [B, L, 2*backbone_hidden_size]
    ///   - sharedKVStates: Per-layer-type shared KV from backbone's last layers
    public func callAsFunction(
        inputsEmbeds: MLXArray,
        sharedKVStates: [String: (MLXArray, MLXArray)]? = nil
    ) -> AssistantOutput {
        let projected = preProjection(inputsEmbeds)

        let lastHidden = textModel(projected, sharedKVStates: sharedKVStates)

        let projectedState = postProjection(lastHidden)

        let logits: MLXArray
        if let maskedEmbedding {
            logits = maskedEmbedding(lastHidden, lmHeadWeight: lmHead.weight)
        } else {
            logits = lmHead(lastHidden)
        }

        return AssistantOutput(projectedState: projectedState, logits: logits)
    }

    /// Sanitize weight keys loaded from HuggingFace checkpoints.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = [String: MLXArray]()
        for (key, value) in weights {
            var k = key
            if k.hasPrefix("model.") && !k.hasPrefix("model.embed_tokens") && !k.hasPrefix("model.layers") && !k.hasPrefix("model.norm") {
                sanitized[k] = value
                continue
            }
            if k.contains("self_attn.rotary_emb") {
                continue
            }
            sanitized[k] = value
        }
        return sanitized
    }
}
