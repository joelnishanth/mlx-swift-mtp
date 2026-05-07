// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.
//
// Implements the speculative decoding verification algorithm from:
// "Fast Inference from Transformers via Speculative Decoding" (Leviathan et al., 2023)
//
// Critical implementation detail (from MTPLX): p/q ratios MUST be computed in fp32.
// BF16 underflows at small q values, corrupting acceptance decisions.

import Foundation
import MLX
import MLXRandom

/// Result of verifying a batch of draft tokens against target logits.
public struct MTPVerificationResult: Sendable {
    /// Tokens accepted from the draft (may be empty if first token rejected).
    public let acceptedTokens: [Int]
    /// The next token to continue generation from (always valid).
    public let nextToken: Int
    /// Per-position acceptance probabilities.
    public let acceptanceProbabilities: [Float]

    public var acceptanceRate: Float {
        guard !acceptanceProbabilities.isEmpty else { return 0 }
        let accepted = Float(acceptedTokens.count)
        let total = Float(acceptanceProbabilities.count)
        return accepted / total
    }

    /// All tokens produced in this verification step (accepted + next).
    public var allTokens: [Int] {
        acceptedTokens + [nextToken]
    }

    public var totalNewTokens: Int { allTokens.count }
}

/// Verifies draft tokens against target model logits using Leviathan-Chen
/// rejection sampling with residual correction.
public struct MTPVerifier: Sendable {
    private let epsilon: Float = 1e-10

    public init() {}

    /// Verify draft tokens against target logits.
    ///
    /// For temperature == 0 (greedy): exact argmax match per position.
    /// For temperature > 0 (stochastic): probability-ratio rejection sampling.
    ///
    /// - Parameters:
    ///   - draftTokens: Token IDs proposed by the MTP drafter
    ///   - draftLogits: Logits from drafter for each draft position [K arrays, each [vocab]]
    ///   - targetLogits: Logits from backbone verification pass [K+1, vocab]
    ///   - temperature: Sampling temperature (0 = greedy)
    public func verify(
        draftTokens: [Int],
        draftLogits: [MLXArray],
        targetLogits: MLXArray,
        temperature: Float
    ) -> MTPVerificationResult {
        let n = draftTokens.count

        if temperature == 0 {
            return verifyGreedy(draftTokens: draftTokens, targetLogits: targetLogits)
        }

        var acceptedTokens: [Int] = []
        var nextToken: Int?
        var probabilities: [Float] = []

        for i in 0 ..< n {
            // Compute probabilities in fp32 to avoid BF16 underflow
            var draftProbs = softmax(draftLogits[i].asType(.float32) / temperature)
            var targetProbs = softmax(targetLogits[i].asType(.float32) / temperature)

            // Ensure 1D
            draftProbs = draftProbs.squeezed()
            targetProbs = targetProbs.squeezed()

            let draftToken = draftTokens[i]
            let pTarget = targetProbs[draftToken].item(Float.self)
            let pDraft = max(draftProbs[draftToken].item(Float.self), epsilon)

            let acceptProb = min(1.0, pTarget / pDraft)
            probabilities.append(acceptProb)

            let u = Float.random(in: 0 ..< 1)
            if u < acceptProb {
                acceptedTokens.append(draftToken)
            } else {
                // Rejection: sample from residual distribution max(0, p_target - p_draft)
                let residual = maximum(targetProbs - draftProbs, MLXArray(0.0))
                let residualSum = residual.sum().item(Float.self)

                if residualSum > epsilon {
                    let normalized = residual / residualSum
                    nextToken = categorical(normalized).item(Int.self)
                } else {
                    nextToken = categorical(targetProbs).item(Int.self)
                }
                break
            }
        }

        // All drafts accepted — sample bonus token from target logits at position n
        if nextToken == nil {
            let bonusLogits = targetLogits[n].asType(.float32)
            nextToken = categorical(softmax(bonusLogits / temperature)).item(Int.self)
        }

        return MTPVerificationResult(
            acceptedTokens: acceptedTokens,
            nextToken: nextToken!,
            acceptanceProbabilities: probabilities
        )
    }

    /// Greedy verification: accept while target argmax matches draft token.
    private func verifyGreedy(
        draftTokens: [Int],
        targetLogits: MLXArray
    ) -> MTPVerificationResult {
        var acceptedTokens: [Int] = []
        var nextToken: Int?

        for i in 0 ..< draftTokens.count {
            let targetToken = argMax(targetLogits[i].squeezed(), axis: -1).item(Int.self)
            if targetToken == draftTokens[i] {
                acceptedTokens.append(draftTokens[i])
            } else {
                nextToken = targetToken
                break
            }
        }

        // All matched — bonus token from last target logits row
        if nextToken == nil {
            let n = draftTokens.count
            nextToken = argMax(targetLogits[n].squeezed(), axis: -1).item(Int.self)
        }

        let probs = acceptedTokens.map { _ in Float(1.0) }
        return MTPVerificationResult(
            acceptedTokens: acceptedTokens,
            nextToken: nextToken!,
            acceptanceProbabilities: probs
        )
    }
}
