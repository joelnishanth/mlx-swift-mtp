// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.
//
// CLI tool for benchmarking MTP speculative decoding vs standard generation.
// Loads models from local directories. Use `huggingface-cli download` to download models first.

import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXSwiftMTP

@main
struct MTPBenchmark: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "mtp-cli",
        abstract: "Benchmark MTP speculative decoding on Apple Silicon"
    )

    @Option(name: .long, help: "Local directory containing the backbone model")
    var backboneDir: String

    @Option(name: .long, help: "Local directory containing the MTP assistant model")
    var assistantDir: String = ""

    @Option(name: .long, help: "Prompt text for generation")
    var prompt: String = "Explain the theory of relativity in simple terms."

    @Option(name: .long, help: "Maximum number of tokens to generate")
    var maxTokens: Int = 256

    @Option(name: .long, help: "Sampling temperature (0 = greedy)")
    var temperature: Float = 0.0

    @Option(name: .long, help: "Number of draft tokens per speculative step")
    var draftDepth: Int = 3

    @Flag(name: .long, help: "Stream output tokens as they are generated")
    var stream: Bool = false

    func run() async throws {
        print("╔══════════════════════════════════════════════╗")
        print("║       MLX Swift MTP — Benchmark Tool        ║")
        print("╚══════════════════════════════════════════════╝")
        print()

        print("Configuration:")
        print("  Backbone dir:  \(backboneDir)")
        print("  Assistant dir: \(assistantDir.isEmpty ? "(not specified)" : assistantDir)")
        print("  Max tokens:    \(maxTokens)")
        print("  Temperature:   \(temperature)")
        print("  Draft depth:   \(draftDepth)")
        print()

        print("═══ MTP Generation ═══")
        try await runGeneration()
    }

    func runGeneration() async throws {
        print("Loading backbone model...")
        let loadStart = Date()

        let backboneURL = URL(fileURLWithPath: backboneDir)
        let container = try await loadModelContainerFromDirectory(backboneURL)

        let modelPair: MTPModelPair
        if !assistantDir.isEmpty {
            print("Loading assistant model...")
            modelPair = try await MTPModelPair.create(
                backboneContainer: container,
                assistantDirectory: URL(fileURLWithPath: assistantDir)
            )
        } else {
            let tokenizer = await container.tokenizer
            let dummyConfig = try JSONDecoder().decode(
                Gemma4AssistantConfig.self,
                from: """
                {"model_type":"gemma4_assistant","backbone_hidden_size":2560,"text_config":{"hidden_size":256,"num_hidden_layers":4,"intermediate_size":2048,"num_attention_heads":4,"vocab_size":262144,"num_key_value_heads":2,"num_kv_shared_layers":4,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}}
                """.data(using: .utf8)!
            )
            modelPair = MTPModelPair(
                backboneContainer: container,
                assistantModel: Gemma4AssistantModel(dummyConfig),
                assistantConfig: dummyConfig,
                tokenizer: tokenizer,
                backboneLayerTypes: defaultGemma4LayerTypes(numLayers: 35)
            )
        }

        let loadTime = Date().timeIntervalSince(loadStart)
        print("  Models loaded in \(String(format: "%.1f", loadTime))s")
        print()

        let parameters = MTPParameters(
            draftDepth: draftDepth,
            targetTemperature: temperature,
            draftTemperature: temperature,
            maxTokens: maxTokens
        )

        if stream {
            print("Generating (streaming):")
            print("─────────────────────────────────")
            for await event in MTPGenerator.generateStream(
                prompt: prompt, modelPair: modelPair, parameters: parameters
            ) {
                switch event {
                case .text(let chunk):
                    print(chunk, terminator: "")
                    fflush(stdout)
                case .result(let result):
                    print()
                    print("─────────────────────────────────")
                    print(result.statistics.summary)
                case .error(let error):
                    print("\nError: \(error)")
                }
            }
        } else {
            print("Generating...")
            let result = try await MTPGenerator.generateWithResult(
                prompt: prompt, modelPair: modelPair, parameters: parameters
            )
            let text = result.decode(with: modelPair.tokenizer)
            print("─────────────────────────────────")
            print(text)
            print("─────────────────────────────────")
            print(result.statistics.summary)
        }
    }
}

/// Minimal tokenizer loader that reads tokenizer.json from a local directory.
struct LocalTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        // Try to load a basic tokenizer from the directory
        // This is a placeholder — real usage should go through MLXHuggingFace
        throw MTPError.generationFailed(
            "Local tokenizer loading requires MLXHuggingFace. "
            + "Use the library API with a pre-loaded ModelContainer instead."
        )
    }
}

func loadModelContainerFromDirectory(_ directory: URL) async throws -> ModelContainer {
    let context = try await loadModel(from: directory, using: LocalTokenizerLoader())
    return ModelContainer(context: context)
}
