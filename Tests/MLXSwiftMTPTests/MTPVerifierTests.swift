// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXSwiftMTP

@Suite("MTP Verifier Tests")
struct MTPVerifierTests {

    let verifier = MTPVerifier()

    // MARK: - Greedy Verification

    @Test("Greedy: all drafts match target → all accepted + bonus token")
    func greedyAllAccepted() {
        let draftTokens = [5, 10, 15]

        let targetLogits = stacked([
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 5),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 10),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 15),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 20),
        ])

        let draftLogits = (0 ..< 3).map { _ in MLXArray.zeros([100]) }

        let result = verifier.verify(
            draftTokens: draftTokens,
            draftLogits: draftLogits,
            targetLogits: targetLogits,
            temperature: 0
        )

        #expect(result.acceptedTokens == [5, 10, 15])
        #expect(result.nextToken == 20)
        #expect(result.totalNewTokens == 4)
    }

    @Test("Greedy: first draft rejected → only next token returned")
    func greedyFirstRejected() {
        let draftTokens = [5, 10, 15]

        let targetLogits = stacked([
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 99),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 10),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 15),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 20),
        ])

        let draftLogits = (0 ..< 3).map { _ in MLXArray.zeros([100]) }

        let result = verifier.verify(
            draftTokens: draftTokens,
            draftLogits: draftLogits,
            targetLogits: targetLogits,
            temperature: 0
        )

        #expect(result.acceptedTokens.isEmpty)
        #expect(result.nextToken == 99)
        #expect(result.totalNewTokens == 1)
    }

    @Test("Greedy: partial acceptance → some accepted + correction token")
    func greedyPartialAcceptance() {
        let draftTokens = [5, 10, 15]

        let targetLogits = stacked([
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 5),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 10),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 99),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 20),
        ])

        let draftLogits = (0 ..< 3).map { _ in MLXArray.zeros([100]) }

        let result = verifier.verify(
            draftTokens: draftTokens,
            draftLogits: draftLogits,
            targetLogits: targetLogits,
            temperature: 0
        )

        #expect(result.acceptedTokens == [5, 10])
        #expect(result.nextToken == 99)
        #expect(result.totalNewTokens == 3)
    }

    // MARK: - Stochastic Verification

    @Test("Stochastic: identical distributions → always accepts")
    func stochasticIdenticalDistributions() {
        let draftTokens = [5, 10, 15]

        let uniformLogits = MLXArray.zeros([100])

        let targetLogits = stacked([
            uniformLogits, uniformLogits, uniformLogits, uniformLogits,
        ])
        let draftLogits = [uniformLogits, uniformLogits, uniformLogits]

        let result = verifier.verify(
            draftTokens: draftTokens,
            draftLogits: draftLogits,
            targetLogits: targetLogits,
            temperature: 1.0
        )

        #expect(result.acceptedTokens.count == 3)
        #expect(result.totalNewTokens == 4)
    }

    @Test("Stochastic: result always contains at least one token")
    func stochasticAlwaysProducesToken() {
        let draftTokens = [5]

        let draftLogits = [makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 5)]
        let targetLogits = stacked([
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 99),
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 50),
        ])

        let result = verifier.verify(
            draftTokens: draftTokens,
            draftLogits: draftLogits,
            targetLogits: targetLogits,
            temperature: 0.5
        )

        #expect(result.totalNewTokens >= 1)
    }

    // MARK: - Edge Cases

    @Test("Empty draft tokens → single next token from target")
    func emptyDraftTokens() {
        let draftTokens: [Int] = []
        let draftLogits: [MLXArray] = []

        let targetLogits = stacked([
            makeLogitsWithArgmax(vocabSize: 100, argmaxIdx: 42),
        ])

        let result = verifier.verify(
            draftTokens: draftTokens,
            draftLogits: draftLogits,
            targetLogits: targetLogits,
            temperature: 0
        )

        #expect(result.acceptedTokens.isEmpty)
        #expect(result.nextToken == 42)
    }

    @Test("Statistics: acceptance rate computed correctly")
    func acceptanceRateComputed() {
        let result = MTPVerificationResult(
            acceptedTokens: [1, 2],
            nextToken: 3,
            acceptanceProbabilities: [0.9, 0.8, 0.3]
        )

        let rate = result.acceptanceRate
        #expect(abs(rate - (2.0 / 3.0)) < 0.01)
        #expect(result.totalNewTokens == 3)
    }

    // MARK: - Helpers

    func makeLogitsWithArgmax(vocabSize: Int, argmaxIdx: Int) -> MLXArray {
        var logits = [Float](repeating: -10.0, count: vocabSize)
        logits[argmaxIdx] = 10.0
        return MLXArray(logits)
    }

    func stacked(_ arrays: [MLXArray]) -> MLXArray {
        MLX.stacked(arrays)
    }
}
