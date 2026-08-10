import Foundation

@available(macOS 14.0, iOS 17.0, *)
enum OfflineDiarizerWorkerCoordinator {
    private enum Completion<Segmentation: Sendable, Embeddings: Sendable>: Sendable {
        case segmentation(Segmentation)
        case embeddings(Embeddings)
    }

    static func awaitResults<Segmentation: Sendable, Embeddings: Sendable>(
        segmentationTask: Task<Segmentation, Error>,
        embeddingTask: Task<Embeddings, Error>,
        terminateStream: @escaping @Sendable (Error) -> Void
    ) async throws -> (Segmentation, Embeddings) {
        try await withTaskCancellationHandler {
            try await withThrowingTaskGroup(
                of: Completion<Segmentation, Embeddings>.self
            ) { group in
                group.addTask {
                    .segmentation(try await segmentationTask.value)
                }
                group.addTask {
                    .embeddings(try await embeddingTask.value)
                }

                var segmentationResult: Segmentation?
                var embeddingResult: Embeddings?
                do {
                    while let completion = try await group.next() {
                        switch completion {
                        case .segmentation(let result):
                            segmentationResult = result
                        case .embeddings(let result):
                            embeddingResult = result
                        }
                    }
                } catch {
                    segmentationTask.cancel()
                    embeddingTask.cancel()
                    terminateStream(error)
                    group.cancelAll()
                    if Task.isCancelled {
                        throw CancellationError()
                    }
                    throw error
                }

                guard let segmentationResult, let embeddingResult else {
                    let error = OfflineDiarizationError.processingFailed(
                        "Offline diarizer workers completed without both results"
                    )
                    segmentationTask.cancel()
                    embeddingTask.cancel()
                    terminateStream(error)
                    group.cancelAll()
                    throw error
                }
                return (segmentationResult, embeddingResult)
            }
        } onCancel: {
            segmentationTask.cancel()
            embeddingTask.cancel()
            terminateStream(CancellationError())
        }
    }
}
