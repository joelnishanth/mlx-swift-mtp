// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Holds the loaded backbone (target) model and MTP assistant (drafter) model together.
///
/// The backbone is a standard Gemma 4 model loaded via mlx-swift-lm.
/// The assistant is the tiny MTP drafter model loaded separately.
public final class MTPModelPair: @unchecked Sendable {
    /// The full backbone model container (Gemma 4 E2B/E4B/26B/31B).
    public let backboneContainer: ModelContainer

    /// The MTP assistant drafter model.
    public let assistantModel: Gemma4AssistantModel

    /// The assistant configuration (needed for cache and layer type info).
    public let assistantConfig: Gemma4AssistantConfig

    /// Backbone model's tokenizer.
    public let tokenizer: any Tokenizer

    /// Backbone layer types (for extracting shared KV).
    public let backboneLayerTypes: [String]

    public init(
        backboneContainer: ModelContainer,
        assistantModel: Gemma4AssistantModel,
        assistantConfig: Gemma4AssistantConfig,
        tokenizer: any Tokenizer,
        backboneLayerTypes: [String]
    ) {
        self.backboneContainer = backboneContainer
        self.assistantModel = assistantModel
        self.assistantConfig = assistantConfig
        self.tokenizer = tokenizer
        self.backboneLayerTypes = backboneLayerTypes
    }

    /// Create an MTPModelPair from an already-loaded backbone container and an assistant model directory.
    ///
    /// This is the recommended initialization path. Load your backbone using
    /// `loadModelContainer(from:using:...)` from MLXLMCommon/MLXHuggingFace first,
    /// then pass it here along with the assistant model directory.
    ///
    /// - Parameters:
    ///   - backboneContainer: Pre-loaded backbone model container
    ///   - assistantDirectory: Local directory containing the assistant model weights and config.json
    ///   - backboneLayerTypes: Layer types of the backbone model (optional, auto-detected for Gemma 4)
    public static func create(
        backboneContainer: ModelContainer,
        assistantDirectory: URL,
        backboneLayerTypes: [String]? = nil
    ) async throws -> MTPModelPair {
        // Load assistant config
        let configURL = assistantDirectory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let assistantConfig = try JSONDecoder().decode(Gemma4AssistantConfig.self, from: configData)

        // Load assistant model
        let assistantModel = Gemma4AssistantModel(assistantConfig)
        let weights = try loadWeightsFromDirectory(assistantDirectory)
        let sanitized = assistantModel.sanitize(weights: weights)
        let parameters = ModuleParameters.unflattened(sanitized)
        try assistantModel.update(parameters: parameters, verify: .noUnusedKeys)
        eval(assistantModel.parameters())

        // Get tokenizer from backbone
        let tokenizer = await backboneContainer.tokenizer

        // Determine backbone layer types
        let layerTypes = backboneLayerTypes ?? defaultGemma4LayerTypes(
            numLayers: assistantConfig.textConfig.numHiddenLayers > 4 ? 35 : 22
        )

        return MTPModelPair(
            backboneContainer: backboneContainer,
            assistantModel: assistantModel,
            assistantConfig: assistantConfig,
            tokenizer: tokenizer,
            backboneLayerTypes: layerTypes
        )
    }
}

// MARK: - Loading Helpers

private func loadWeightsFromDirectory(_ directory: URL) throws -> [String: MLXArray] {
    let fm = FileManager.default
    let files = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "safetensors" }

    var allWeights = [String: MLXArray]()
    for file in files {
        let shard = try MLX.loadArrays(url: file)
        for (k, v) in shard { allWeights[k] = v }
    }

    guard !allWeights.isEmpty else {
        throw MTPError.assistantWeightsNotFound(directory.path)
    }
    return allWeights
}

/// Default Gemma 4 layer type pattern: sliding_attention × (N-1), then full_attention, repeated.
public func defaultGemma4LayerTypes(numLayers: Int) -> [String] {
    let pattern = 5
    return (0 ..< numLayers).map { i in
        (i % pattern == pattern - 1) ? "full_attention" : "sliding_attention"
    }
}

/// Errors specific to MTP model loading and generation.
public enum MTPError: LocalizedError {
    case assistantWeightsNotFound(String)
    case backboneModelIncompatible
    case generationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .assistantWeightsNotFound(let path):
            "Could not load MTP assistant weights from '\(path)'. Ensure safetensors files exist."
        case .backboneModelIncompatible:
            "Backbone model is not compatible with MTP assistant."
        case .generationFailed(let reason):
            "MTP generation failed: \(reason)"
        }
    }
}
