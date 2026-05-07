// Copyright 2026 Joel Nishanth / Offlyn AI. Apache-2.0 license.
//
// Port of Gemma4AssistantMaskedEmbedder from HuggingFace transformers.
//
// Instead of computing logits over the full 262K vocabulary (expensive matmul),
// this groups tokens into 2048 centroids. For each position:
// 1. Predict top-32 most likely centroids via a small linear layer
// 2. Gather only the embedding rows for tokens in those centroids
// 3. Compute dot-product logits only for those ~4K candidate tokens
// 4. Scatter results back into a full-vocab tensor (rest filled with min value)
//
// This reduces the lm_head computation from 262K to ~4K output dims during drafting.

import Foundation
import MLX
import MLXNN

/// Centroid-based masked embedder for efficient vocabulary logit computation.
/// Used by Gemma 4 E2B and E4B MTP assistant models.
public class CentroidMaskedEmbedder: Module {
    let numCentroids: Int
    let centroidIntermediateTopK: Int
    let hiddenSize: Int
    let vocabSize: Int
    let vocabSizePerCentroid: Int

    @ModuleInfo var centroids: Linear

    /// Buffer: maps each vocab token to its centroid-ordered position.
    /// Shape: [vocab_size], dtype: int64. Loaded from checkpoint as `masked_embedding.token_ordering`.
    @ModuleInfo(key: "token_ordering") var tokenOrdering: MLXArray

    public init(_ config: Gemma4AssistantConfig) {
        let textConfig = config.textConfig
        self.numCentroids = config.numCentroids
        self.centroidIntermediateTopK = config.centroidIntermediateTopK
        self.hiddenSize = textConfig.hiddenSize
        self.vocabSize = textConfig.vocabSize
        self.vocabSizePerCentroid = vocabSize / numCentroids

        self._centroids.wrappedValue = Linear(hiddenSize, numCentroids, bias: false)
        self._tokenOrdering.wrappedValue = MLXArray.zeros([vocabSize], dtype: .int64)

        super.init()
    }

    /// Compute masked logits over the vocabulary.
    /// - Parameters:
    ///   - hiddenStates: Hidden states from the assistant model [B, L, hidden_size]
    ///   - lmHeadWeight: The lm_head weight matrix [vocab_size, hidden_size]
    /// - Returns: Logits tensor [B, L, vocab_size] with non-candidate positions set to min
    public func callAsFunction(_ hiddenStates: MLXArray, lmHeadWeight: MLXArray) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)

        // Step 1: Predict centroid probabilities
        let centroidLogits = centroids(hiddenStates)

        // Step 2: Select top-K centroids per position
        let topKResult = topK(centroidLogits, k: centroidIntermediateTopK, axis: -1)
        let topKIndices = topKResult.1  // [B, L, top_k]

        // Step 3: Map centroids to canonical token positions
        let ordering = tokenOrdering.asType(.int32)
        let canonicalPositions = ordering.reshaped(numCentroids, vocabSizePerCentroid)
        let selectedCanonical = canonicalPositions[topKIndices]  // [B, L, top_k, K_per_centroid]

        // Step 4: Gather embeddings for selected tokens
        let selectedFlat = selectedCanonical.reshaped(-1)  // [B*L*top_k*K_per_centroid]
        let selectedEmbeddings = lmHeadWeight[selectedFlat].reshaped(
            batch, seqLen,
            centroidIntermediateTopK * vocabSizePerCentroid,
            hiddenSize
        )

        // Step 5: Compute dot-product logits for selected tokens only
        let query = hiddenStates.expandedDimensions(axis: -2)  // [B, L, 1, D]
        let selectedLogits = matmul(query, selectedEmbeddings.transposed(0, 1, 3, 2))
            .squeezed(axis: -2)  // [B, L, top_k*K_per_centroid]

        // Step 6: Scatter into full vocab tensor
        let maskValue = selectedLogits.min().item(Float.self) - 1.0
        var output = MLXArray.full([batch, seqLen, vocabSize], values: MLXArray(maskValue))

        let scatterIdx = selectedCanonical.reshaped(batch, seqLen, -1)  // [B, L, top_k*K_per_centroid]

        output = scatterND(output, indices: scatterIdx, updates: selectedLogits)

        return output
    }
}

/// Scatter values into a tensor at specified indices along the last dimension.
/// Equivalent to PyTorch's `tensor.scatter_(dim=-1, index=indices, src=values)`.
///
/// Uses MLX's `.at` indexing API for scatter-add (which becomes scatter-set on
/// a zero-initialized base).
func scatterND(_ base: MLXArray, indices: MLXArray, updates: MLXArray) -> MLXArray {
    let batch = base.dim(0)
    let seqLen = base.dim(1)
    let vocabSize = base.dim(2)
    let numUpdates = indices.dim(2)
    let numRows = batch * seqLen

    // Flatten to 1D for absolute scatter
    var flatBase = base.reshaped(-1)

    // Build absolute indices: row_offset + per-row vocab index
    let flatIndices = indices.reshaped(numRows, numUpdates).asType(.int32)
    let rowOffsets = (MLXArray(0 ..< Int32(numRows)) * Int32(vocabSize))
        .expandedDimensions(axis: 1)
    let absIndices = (flatIndices + rowOffsets).reshaped(-1)

    let flatUpdates = updates.reshaped(-1)

    // Zero the base and add updates at target positions
    flatBase = MLXArray.full([numRows * vocabSize], values: base.min())
    flatBase = flatBase.at[absIndices].add(flatUpdates - base.min())

    return flatBase.reshaped(batch, seqLen, vocabSize)
}

/// Top-K selection returning both values and indices.
func topK(_ input: MLXArray, k: Int, axis: Int = -1) -> (MLXArray, MLXArray) {
    let sorted = argSort(input, axis: axis)
    let n = input.dim(axis < 0 ? input.ndim + axis : axis)
    let topIndices = sorted[.ellipsis, (n - k)...]
    let topValues = takeAlong(input, topIndices, axis: axis)
    return (topValues, topIndices)
}
