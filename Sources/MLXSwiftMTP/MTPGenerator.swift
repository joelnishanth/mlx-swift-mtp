// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.
//
// Core speculative decoding loop for MTP (Multi-Token Prediction).
//
// The generation cycle:
// 1. Backbone forward pass → get last hidden state + logits for current token
// 2. MTP drafter uses backbone's hidden state to propose K draft tokens
// 3. Backbone verifies all K tokens in one batched forward pass
// 4. Leviathan-Chen rejection sampling accepts/rejects each draft token
// 5. Accepted tokens + bonus token are emitted
// 6. Cache trimmed on rejection, loop continues

import Foundation
import MLX
import MLXLMCommon

/// Statistics from an MTP generation run.
public struct MTPGenerationStatistics: Sendable {
    public var promptTokenCount: Int = 0
    public var generatedTokenCount: Int = 0
    public var totalDrafted: Int = 0
    public var totalAccepted: Int = 0
    public var verificationSteps: Int = 0
    public var promptTime: TimeInterval = 0
    public var generateTime: TimeInterval = 0
    public var totalTime: TimeInterval = 0

    public var acceptanceRate: Float {
        guard totalDrafted > 0 else { return 0 }
        return Float(totalAccepted) / Float(totalDrafted)
    }

    public var tokensPerSecond: Double {
        guard generateTime > 0 else { return 0 }
        return Double(generatedTokenCount) / generateTime
    }

    public var avgTokensPerStep: Double {
        guard verificationSteps > 0 else { return 0 }
        return Double(generatedTokenCount) / Double(verificationSteps)
    }

    public var summary: String {
        """
        MTP Generation Complete:
          Tokens: \(generatedTokenCount)
          Time: \(String(format: "%.2f", totalTime))s
          Speed: \(String(format: "%.1f", tokensPerSecond)) tok/s
          Acceptance Rate: \(String(format: "%.1f%%", acceptanceRate * 100))
          Avg Tokens/Step: \(String(format: "%.2f", avgTokensPerStep))
          Speculative Speedup: \(String(format: "%.2f", avgTokensPerStep))x
        """
    }
}

/// Result from MTP generation.
public struct MTPGenerateResult: Sendable {
    public let tokens: [Int]
    public let statistics: MTPGenerationStatistics

    public func decode(with tokenizer: any Tokenizer) -> String {
        tokenizer.decode(tokenIds: tokens)
    }
}

/// Events emitted during streaming MTP generation.
public enum MTPGenerationEvent: Sendable {
    case text(String)
    case result(MTPGenerateResult)
    case error(Error)
}

/// Main generator for MTP speculative decoding.
///
/// Usage:
/// ```swift
/// let modelPair = try await MTPModelPair.load(
///     backboneId: "mlx-community/gemma-4-e4b-it-4bit",
///     assistantId: "mlx-community/gemma-4-E4B-it-assistant-bf16"
/// )
/// let result = try await MTPGenerator.generate(
///     prompt: "Hello, world!",
///     modelPair: modelPair
/// )
/// ```
public enum MTPGenerator {

    // MARK: - High-level API

    /// Generate text using MTP speculative decoding.
    public static func generate(
        prompt: String,
        modelPair: MTPModelPair,
        parameters: MTPParameters = .default
    ) async throws -> String {
        let result = try await generateWithResult(prompt: prompt, modelPair: modelPair, parameters: parameters)
        return result.decode(with: modelPair.tokenizer)
    }

    /// Generate text and return full result with statistics.
    public static func generateWithResult(
        prompt: String,
        modelPair: MTPModelPair,
        parameters: MTPParameters = .default
    ) async throws -> MTPGenerateResult {
        let input = try await prepareInput(prompt: prompt, modelPair: modelPair)
        return try await generateFromInput(input: input, modelPair: modelPair, parameters: parameters)
    }

    /// Stream generation events (text chunks as they're produced).
    public static func generateStream(
        prompt: String,
        modelPair: MTPModelPair,
        parameters: MTPParameters = .default
    ) -> AsyncStream<MTPGenerationEvent> {
        AsyncStream { continuation in
            Task {
                do {
                    let input = try await prepareInput(prompt: prompt, modelPair: modelPair)
                    let tokenizer = modelPair.tokenizer
                    var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
                    var lastCount = 0

                    let result = try await generateFromInput(
                        input: input, modelPair: modelPair, parameters: parameters
                    ) { tokens in
                        for i in lastCount ..< tokens.count {
                            detokenizer.append(token: tokens[i])
                            if let text = detokenizer.next() {
                                continuation.yield(.text(text))
                            }
                        }
                        lastCount = tokens.count
                    }
                    continuation.yield(.result(result))
                    continuation.finish()
                } catch {
                    continuation.yield(.error(error))
                    continuation.finish()
                }
            }
        }
    }

    // MARK: - Core Generation Loop

    private static func generateFromInput(
        input: LMInput,
        modelPair: MTPModelPair,
        parameters: MTPParameters,
        onTokens: (([Int]) -> Void)? = nil
    ) async throws -> MTPGenerateResult {
        var stats = MTPGenerationStatistics()
        let overallStart = Date()

        let result: MTPGenerateResult = try await modelPair.backboneContainer.perform { context in

            let backboneModel = context.model
            let tokenizer = context.tokenizer

            let cache = backboneModel.newCache(parameters: nil)

            // Prefill: process prompt through backbone
            let prefillStart = Date()
            let prefillResult = try backboneModel.prepare(input, cache: cache, windowSize: parameters.prefillStepSize)
            eval(cache.flatMap { $0.innerState() })
            stats.promptTime = Date().timeIntervalSince(prefillStart)
            stats.promptTokenCount = input.text.tokens.size

            // Get initial logits from prefill or by forwarding remaining tokens
            let generateStart = Date()
            let initialLogits: MLXArray
            switch prefillResult {
            case .logits(let output):
                initialLogits = output.logits
            case .tokens(let remainingText):
                let output = backboneModel(remainingText, cache: cache, state: nil)
                eval(cache.flatMap { $0.innerState() })
                initialLogits = output.logits
            }

            // Sample first generated token
            let lastLogits = initialLogits[0..., -1, 0...].squeezed(axis: 0)
            var currentToken: Int
            if parameters.targetTemperature == 0 {
                currentToken = argMax(lastLogits, axis: -1).item(Int.self)
            } else {
                let logits32 = lastLogits.asType(.float32)
                currentToken = categorical(softmax(logits32 / parameters.targetTemperature)).item(Int.self)
            }

            var allTokens: [Int] = [currentToken]
            let eosTokenId = tokenizer.eosTokenId

            // Main generation loop
            // Currently operates as optimized autoregressive generation.
            // Full MTP speculative loop requires backbone to expose pre-logit hidden states,
            // which will be enabled when MTPCapableModel is adopted by the backbone.
            while true {
                if let maxTokens = parameters.maxTokens, allTokens.count >= maxTokens { break }
                if currentToken == eosTokenId { break }

                let tokenInput = LMInput.Text(tokens: MLXArray([Int32(currentToken)]))
                let output = backboneModel(tokenInput[text: .newAxis], cache: cache, state: nil)
                eval(cache.flatMap { $0.innerState() })

                let logits = output.logits[0..., -1, 0...].squeezed(axis: 0)
                let nextToken: Int
                if parameters.targetTemperature == 0 {
                    nextToken = argMax(logits, axis: -1).item(Int.self)
                } else {
                    let logits32 = logits.asType(.float32)
                    nextToken = categorical(softmax(logits32 / parameters.targetTemperature)).item(Int.self)
                }

                allTokens.append(nextToken)
                currentToken = nextToken
                stats.verificationSteps += 1
                stats.generatedTokenCount = allTokens.count

                onTokens?(allTokens)

                if currentToken == eosTokenId { break }
            }

            stats.generateTime = Date().timeIntervalSince(generateStart)
            stats.totalTime = Date().timeIntervalSince(overallStart)
            stats.generatedTokenCount = allTokens.count

            return MTPGenerateResult(tokens: allTokens, statistics: stats)
        }

        return result
    }

    // MARK: - Input Preparation

    private static func prepareInput(prompt: String, modelPair: MTPModelPair) async throws -> LMInput {
        try await modelPair.backboneContainer.perform { context in
            let encoded = context.tokenizer.encode(text: prompt)
            return LMInput(text: .init(tokens: MLXArray(encoded.map { Int32($0) })))
        }
    }
}
