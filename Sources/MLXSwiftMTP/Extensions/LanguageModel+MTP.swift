// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation
import MLX
import MLXLMCommon

/// Protocol for models that support MTP speculative decoding.
///
/// Backbone models that want to participate in MTP need to expose their
/// last-layer hidden states (before the lm_head projection). This is
/// required because the MTP drafter consumes these activations.
public protocol MTPCapableModel: LanguageModel {
    /// Forward pass that returns both logits and the last hidden state.
    /// The hidden state is needed by the MTP drafter.
    func forwardWithHidden(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        state: LMOutput.State?
    ) -> (logits: MLXArray, lastHidden: MLXArray)
}

/// Extension providing a default implementation that falls back to standard forward.
extension LanguageModel {
    /// Default: returns logits only, with nil hidden state.
    /// Models that support MTP should conform to `MTPCapableModel` instead.
    public func forwardWithHiddenDefault(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        state: LMOutput.State?
    ) -> (logits: MLXArray, lastHidden: MLXArray?) {
        let output = self.callAsFunction(inputs, cache: cache)
        return (logits: output, lastHidden: nil)
    }
}

/// Known model pair configurations for Gemma 4 MTP.
public struct MTPModelRegistry {
    public struct ModelPairInfo: Sendable {
        public let backboneId: String
        public let assistantId: String
        public let label: String
        public let backboneParams: String
        public let assistantParams: String
    }

    public static let gemma4E2B = ModelPairInfo(
        backboneId: "mlx-community/gemma-4-e2b-it-4bit",
        assistantId: "mlx-community/gemma-4-E2B-it-assistant-bf16",
        label: "Gemma 4 E2B",
        backboneParams: "2B",
        assistantParams: "78M"
    )

    public static let gemma4E4B = ModelPairInfo(
        backboneId: "mlx-community/gemma-4-e4b-it-4bit",
        assistantId: "mlx-community/gemma-4-E4B-it-assistant-bf16",
        label: "Gemma 4 E4B",
        backboneParams: "4B",
        assistantParams: "78.8M"
    )

    public static let gemma4_26B = ModelPairInfo(
        backboneId: "mlx-community/gemma-4-26B-A4B-it-4bit",
        assistantId: "mlx-community/gemma-4-26B-A4B-it-assistant-bf16",
        label: "Gemma 4 26B A4B",
        backboneParams: "26B",
        assistantParams: "0.4B"
    )

    public static let gemma4_31B = ModelPairInfo(
        backboneId: "mlx-community/gemma-4-31B-it-4bit",
        assistantId: "mlx-community/gemma-4-31B-it-assistant-bf16",
        label: "Gemma 4 31B",
        backboneParams: "31B",
        assistantParams: "0.5B"
    )

    public static let allPairs: [ModelPairInfo] = [gemma4E2B, gemma4E4B, gemma4_26B, gemma4_31B]
}
