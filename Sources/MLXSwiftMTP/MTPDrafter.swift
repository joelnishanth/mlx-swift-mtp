// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Represents the output of a single draft step from the MTP assistant.
public struct DraftStepOutput {
    /// The drafted token ID.
    public let token: Int
    /// Raw logits from the drafter for this position [vocab_size].
    public let logits: MLXArray
    /// The projected hidden state back in backbone dimension space.
    public let projectedState: MLXArray
}

/// Runs the MTP draft phase using the Gemma 4 assistant model.
///
/// The drafter operates differently from a standard autoregressive model:
/// 1. It receives backbone activations (last hidden state) concatenated with token embeddings
/// 2. It uses shared KV from the backbone (no separate KV cache)
/// 3. Each draft step produces a token AND a projected hidden state that feeds the next step
///
/// The assistant's forward pass:
///   input = concat(backbone_hidden, token_embedding)  -> shape [B, 1, 2*backbone_dim]
///   projected = pre_projection(input)                  -> shape [B, 1, drafter_dim]
///   hidden = transformer_layers(projected, shared_kv)  -> shape [B, 1, drafter_dim]
///   next_backbone_hidden = post_projection(hidden)     -> shape [B, 1, backbone_dim]
///   logits = lm_head(hidden) or masked_embed(hidden)   -> shape [B, 1, vocab_size]
public struct MTPDrafter: Sendable {
    private let assistantModel: Gemma4AssistantModel
    private let backboneEmbeddings: Embedding
    private let backboneHiddenSize: Int
    private let embedScale: Float

    /// Initialize the drafter.
    /// - Parameters:
    ///   - assistantModel: The loaded Gemma4AssistantModel
    ///   - backboneEmbeddings: The backbone model's token embedding layer (shared)
    ///   - backboneHiddenSize: Dimension of backbone hidden states
    public init(
        assistantModel: Gemma4AssistantModel,
        backboneEmbeddings: Embedding,
        backboneHiddenSize: Int
    ) {
        self.assistantModel = assistantModel
        self.backboneEmbeddings = backboneEmbeddings
        self.backboneHiddenSize = backboneHiddenSize
        self.embedScale = Float(backboneHiddenSize).squareRoot()
    }

    /// Generate K draft tokens autoregressively using the MTP assistant.
    ///
    /// - Parameters:
    ///   - backboneHidden: Last-layer hidden state from the backbone [B, 1, backbone_dim]
    ///   - startToken: The token to start drafting from
    ///   - count: Number of tokens to draft (K)
    ///   - sharedKVStates: Shared KV from backbone cache, keyed by layer type
    ///   - temperature: Sampling temperature for draft tokens (0 = greedy)
    ///   - eosTokenId: End-of-sequence token to stop early
    /// - Returns: Array of draft step outputs
    public func generateDraftTokens(
        backboneHidden: MLXArray,
        startToken: Int,
        count: Int,
        sharedKVStates: [String: (MLXArray, MLXArray)],
        temperature: Float = 0.0,
        eosTokenId: Int? = nil
    ) -> [DraftStepOutput] {
        var results: [DraftStepOutput] = []
        var currentHidden = backboneHidden
        var currentToken = startToken

        for _ in 0 ..< count {
            let tokenEmbedding = backboneEmbeddings(MLXArray([Int32(currentToken)])).expandedDimensions(axis: 0)
            let scaledEmbedding = tokenEmbedding * embedScale

            // Concatenate backbone hidden state with token embedding
            // [B, 1, backbone_dim] cat [B, 1, backbone_dim] -> [B, 1, 2*backbone_dim]
            let inputEmbeds = concatenated([currentHidden, scaledEmbedding], axis: -1)

            let output = assistantModel(inputsEmbeds: inputEmbeds, sharedKVStates: sharedKVStates)
            let logits = output.logits.squeezed(axis: 0).squeezed(axis: 0)  // [vocab_size]

            let token: Int
            if temperature == 0 {
                token = argMax(logits, axis: -1).item(Int.self)
            } else {
                let logits32 = logits.asType(.float32)
                token = categorical(softmax(logits32 / temperature)).item(Int.self)
            }

            results.append(DraftStepOutput(
                token: token,
                logits: logits,
                projectedState: output.projectedState
            ))

            if let eos = eosTokenId, token == eos { break }

            // Feed projected state as next step's "backbone hidden"
            currentHidden = output.projectedState
            currentToken = token
        }

        return results
    }
}
