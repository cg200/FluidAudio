@testable import FluidAudio
import XCTest

@available(macOS 14.0, iOS 17.0, *)
final class FriendCancellationPropagationTests: XCTestCase {
    func testClusterChecksCallerCancellationBeforeModels() async {
        let gate = CancellationGate()
        let manager = OfflineDiarizerManager()
        let prepared = PreparedDiarization(
            audioSource: ArrayAudioSampleSource(samples: []),
            segmentation: SegmentationOutput(
                logProbs: [],
                numChunks: 0,
                numFrames: 0,
                numSpeakers: 0
            ),
            timedEmbeddings: [],
            audioLoadingSeconds: 0,
            segmentationSeconds: 0,
            embeddingExtractionSeconds: 0,
            prepareWallSeconds: 0
        )

        let clusteringTask = Task {
            await gate.wait()
            return try manager.cluster(prepared)
        }

        await gate.waitUntilBlocked()
        clusteringTask.cancel()
        await gate.release()

        do {
            _ = try await clusteringTask.value
            XCTFail("Expected cancellation before model access")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError before model access, got \(error)")
        }
    }

    func testWorkerCoordinatorPropagatesCallerCancellationToDetachedWorkers() async {
        let gate = CancellationGate()
        let segmentationTask = Task.detached { () throws -> Int in
            try await Task.sleep(for: .seconds(30))
            return 1
        }
        let embeddingTask = Task.detached { () throws -> String in
            try await Task.sleep(for: .seconds(30))
            return "embedding"
        }
        let caller = Task {
            await gate.wait()
            return try await OfflineDiarizerWorkerCoordinator.awaitResults(
                segmentationTask: segmentationTask,
                embeddingTask: embeddingTask,
                terminateStream: { _ in }
            )
        }

        await gate.waitUntilBlocked()
        caller.cancel()
        await gate.release()

        do {
            _ = try await caller.value
            XCTFail("Expected caller cancellation")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
        XCTAssertTrue(segmentationTask.isCancelled)
        XCTAssertTrue(embeddingTask.isCancelled)
    }

    private actor CancellationGate {
        private var blockedContinuation: CheckedContinuation<Void, Never>?
        private var observerContinuation: CheckedContinuation<Void, Never>?

        func wait() async {
            await withCheckedContinuation { continuation in
                blockedContinuation = continuation
                observerContinuation?.resume()
                observerContinuation = nil
            }
        }

        func waitUntilBlocked() async {
            if blockedContinuation != nil {
                return
            }
            await withCheckedContinuation { continuation in
                observerContinuation = continuation
            }
        }

        func release() {
            blockedContinuation?.resume()
            blockedContinuation = nil
        }
    }
}
