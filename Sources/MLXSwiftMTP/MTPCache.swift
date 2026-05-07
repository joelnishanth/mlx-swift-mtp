// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import Foundation
import MLX
import MLXLMCommon

/// Manages the shared KV cache between backbone and drafter in MTP speculative decoding.
///
/// Key difference from classic two-model speculative decoding:
/// - The backbone owns the KV cache for its layers
/// - The drafter does NOT maintain its own KV cache — it reads shared KV from backbone
/// - After verification, only backbone KV is authoritative
/// - On rejection, backbone KV from the verify pass is already correct;
///   we just need to trim any speculative positions beyond the accepted prefix
public final class MTPCache: @unchecked Sendable {

    /// Backbone model's KV cache (source of truth).
    public private(set) var backboneCache: [KVCache]

    /// Track how many rollbacks occurred (for statistics).
    public private(set) var rollbackCount: Int = 0

    private let lock = NSLock()

    public init(backboneCache: [KVCache]) {
        self.backboneCache = backboneCache
    }

    /// Create an MTPCache from the backbone model's cache factory.
    public static func create(backboneModel: any LanguageModel, parameters: GenerateParameters? = nil) -> MTPCache {
        MTPCache(backboneCache: backboneModel.newCache(parameters: parameters))
    }

    /// Current sequence length in the backbone cache.
    public var backboneOffset: Int {
        lock.lock()
        defer { lock.unlock() }
        return backboneCache.first?.offset ?? 0
    }

    /// Trim backbone cache to a specific offset (used when draft tokens are rejected).
    /// Returns the number of positions trimmed.
    @discardableResult
    public func trimBackbone(toOffset offset: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }

        var totalTrimmed = 0
        for cache in backboneCache {
            let currentOffset = cache.offset
            if currentOffset > offset {
                let trimAmount = currentOffset - offset
                let trimmed = cache.trim(trimAmount)
                totalTrimmed = max(totalTrimmed, trimmed)
            }
        }
        if totalTrimmed > 0 { rollbackCount += 1 }
        return totalTrimmed
    }

    /// Force-evaluate all cache states to ensure materialization.
    public func synchronize() {
        lock.lock()
        defer { lock.unlock() }

        var arrays: [MLXArray] = []
        for cache in backboneCache {
            arrays.append(contentsOf: cache.innerState())
        }
        if !arrays.isEmpty {
            eval(arrays)
        }
    }

    /// Extract the shared KV states from the backbone cache, organized by layer type.
    /// The drafter uses these as cross-attention KV (it does not compute its own KV).
    ///
    /// In the Gemma 4 architecture, the backbone's last layers of each attention type
    /// (sliding and full) provide the shared KV to the drafter.
    public func extractSharedKVStates(
        layerTypes: [String],
        backboneLayerTypes: [String]
    ) -> [String: (MLXArray, MLXArray)] {
        lock.lock()
        defer { lock.unlock() }

        var lastByType = [String: Int]()
        for (i, layerType) in backboneLayerTypes.enumerated() {
            if i < backboneCache.count {
                lastByType[layerType] = i
            }
        }

        var result = [String: (MLXArray, MLXArray)]()
        for (layerType, cacheIdx) in lastByType {
            let cache = backboneCache[cacheIdx]
            let state = cache.innerState()
            if state.count >= 2 {
                result[layerType] = (state[0], state[1])
            }
        }
        return result
    }

    /// Statistics for diagnostics.
    public var statistics: Statistics {
        lock.lock()
        defer { lock.unlock() }
        return Statistics(
            rollbackCount: rollbackCount,
            finalBackboneOffset: backboneCache.first?.offset ?? 0
        )
    }

    public struct Statistics: Sendable {
        public let rollbackCount: Int
        public let finalBackboneOffset: Int
    }
}
