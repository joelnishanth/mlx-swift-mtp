// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation

/// Parameters controlling the MTP speculative decoding loop.
public struct MTPParameters: Sendable {
    /// Number of tokens the drafter proposes per cycle.
    public var draftDepth: Int

    /// Temperature for target model sampling. 0 = greedy.
    public var targetTemperature: Float

    /// Temperature for draft model sampling. 0 = greedy.
    public var draftTemperature: Float

    /// Top-p (nucleus) sampling threshold for the target model.
    public var targetTopP: Float

    /// Maximum tokens to generate before stopping.
    public var maxTokens: Int?

    /// Chunk size for prompt prefill (larger = faster prefill, more memory).
    public var prefillStepSize: Int

    public init(
        draftDepth: Int = 3,
        targetTemperature: Float = 0.0,
        draftTemperature: Float = 0.0,
        targetTopP: Float = 1.0,
        maxTokens: Int? = nil,
        prefillStepSize: Int = 512
    ) {
        self.draftDepth = draftDepth
        self.targetTemperature = targetTemperature
        self.draftTemperature = draftTemperature
        self.targetTopP = targetTopP
        self.maxTokens = maxTokens
        self.prefillStepSize = prefillStepSize
    }
}

extension MTPParameters {
    /// Balanced defaults: 3-token draft depth, greedy decoding.
    public static let `default` = MTPParameters()

    /// Greedy decoding with aggressive draft depth.
    public static let greedy = MTPParameters(draftDepth: 4, targetTemperature: 0.0, draftTemperature: 0.0)

    /// Creative sampling with speculative acceleration.
    public static let creative = MTPParameters(
        draftDepth: 3,
        targetTemperature: 0.7,
        draftTemperature: 0.7,
        targetTopP: 0.95
    )

    /// Conservative: fewer drafts, better acceptance rate on hard tasks.
    public static let conservative = MTPParameters(draftDepth: 2, targetTemperature: 0.0)
}
