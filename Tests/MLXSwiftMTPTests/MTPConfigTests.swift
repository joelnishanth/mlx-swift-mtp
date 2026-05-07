// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation
import Testing

@testable import MLXSwiftMTP

@Suite("MTP Configuration Tests")
struct MTPConfigTests {

    @Test("Default parameters have sensible values")
    func defaultParameters() {
        let params = MTPParameters.default
        #expect(params.draftDepth == 3)
        #expect(params.targetTemperature == 0.0)
        #expect(params.draftTemperature == 0.0)
        #expect(params.targetTopP == 1.0)
        #expect(params.maxTokens == nil)
        #expect(params.prefillStepSize == 512)
    }

    @Test("Greedy preset is zero temperature with higher draft depth")
    func greedyPreset() {
        let params = MTPParameters.greedy
        #expect(params.draftDepth == 4)
        #expect(params.targetTemperature == 0.0)
    }

    @Test("Creative preset has non-zero temperature and top-p")
    func creativePreset() {
        let params = MTPParameters.creative
        #expect(params.targetTemperature > 0)
        #expect(params.targetTopP < 1.0)
    }

    @Test("Model registry contains all Gemma 4 variants")
    func modelRegistryComplete() {
        #expect(MTPModelRegistry.allPairs.count == 4)

        let labels = MTPModelRegistry.allPairs.map(\.label)
        #expect(labels.contains("Gemma 4 E2B"))
        #expect(labels.contains("Gemma 4 E4B"))
        #expect(labels.contains("Gemma 4 26B A4B"))
        #expect(labels.contains("Gemma 4 31B"))
    }

    @Test("Assistant config decodes from JSON")
    func assistantConfigDecoding() throws {
        let json = """
        {
            "model_type": "gemma4_assistant",
            "backbone_hidden_size": 2560,
            "num_centroids": 2048,
            "centroid_intermediate_top_k": 32,
            "use_ordered_embeddings": true,
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "intermediate_size": 2048,
                "num_attention_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "rms_norm_eps": 1e-6,
                "vocab_size": 262144,
                "num_key_value_heads": 2,
                "num_kv_shared_layers": 4,
                "sliding_window": 512,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "tie_word_embeddings": true
            }
        }
        """.data(using: .utf8)!

        let config = try JSONDecoder().decode(Gemma4AssistantConfig.self, from: json)

        #expect(config.modelType == "gemma4_assistant")
        #expect(config.backboneHiddenSize == 2560)
        #expect(config.numCentroids == 2048)
        #expect(config.centroidIntermediateTopK == 32)
        #expect(config.useOrderedEmbeddings == true)

        #expect(config.textConfig.hiddenSize == 256)
        #expect(config.textConfig.numHiddenLayers == 4)
        #expect(config.textConfig.numAttentionHeads == 4)
        #expect(config.textConfig.layerTypes.count == 4)
        #expect(config.textConfig.layerTypes.last == "full_attention")
        #expect(config.textConfig.vocabSize == 262144)
    }

    @Test("Generation statistics compute correctly")
    func generationStatistics() {
        var stats = MTPGenerationStatistics()
        stats.generatedTokenCount = 100
        stats.totalDrafted = 90
        stats.totalAccepted = 72
        stats.verificationSteps = 30
        stats.generateTime = 5.0
        stats.totalTime = 6.0

        #expect(abs(stats.acceptanceRate - 0.8) < 0.01)
        #expect(abs(stats.tokensPerSecond - 20.0) < 0.01)
        #expect(abs(stats.avgTokensPerStep - 3.33) < 0.01)
        #expect(stats.summary.contains("20.0"))
    }
}
