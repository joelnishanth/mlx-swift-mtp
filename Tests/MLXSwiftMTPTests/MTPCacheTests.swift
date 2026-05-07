// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.

import MLX
import Testing

@testable import MLXSwiftMTP

@Suite("MTP Cache Tests")
struct MTPCacheTests {

    @Test("Statistics track rollback count")
    func rollbackCountTracked() {
        // Verify statistics work with empty cache
        let cache = MTPCache(backboneCache: [])
        let stats = cache.statistics
        #expect(stats.rollbackCount == 0)
        #expect(stats.finalBackboneOffset == 0)
    }

    @Test("Backbone offset reads correctly from empty cache")
    func emptyBackboneOffset() {
        let cache = MTPCache(backboneCache: [])
        #expect(cache.backboneOffset == 0)
    }

    @Test("Synchronize does not crash on empty cache")
    func synchronizeEmpty() {
        let cache = MTPCache(backboneCache: [])
        cache.synchronize()
        #expect(cache.backboneOffset == 0)
    }
}
