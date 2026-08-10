import XCTest

@testable import FluidAudio

@available(macOS 14.0, *)
final class OfflineDiarizerManagerStagedAPITests: XCTestCase {
    func testClusterFromEmbeddingsChecksCancellationBeforeModels() async throws {
        let gate = CancellationGate()
        let manager = OfflineDiarizerManager(
            modelLoader: { _, _ in
                throw ModelLoaderError.unexpectedInvocation
            },
            now: Date.init
        )

        let segmentation = SegmentationOutput(
            logProbs: [],
            numChunks: 0,
            numFrames: 0,
            numSpeakers: 0
        )

        let clusteringTask = Task {
            await gate.wait()
            return try await manager.clusterFromEmbeddings(
                segmentation: segmentation,
                embeddings: []
            )
        }

        await gate.waitUntilBlocked()
        clusteringTask.cancel()
        await gate.release()

        do {
            _ = try await clusteringTask.value
            XCTFail("Expected cancellation before model loading")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError before model loading, got \(error)")
        }
    }

    func testClusterFromEmbeddingsValidatesConfigurationBeforeModels() async throws {
        let manager = OfflineDiarizerManager(
            config: OfflineDiarizerConfig(clusteringThreshold: 1.5),
            modelLoader: { _, _ in
                throw ModelLoaderError.unexpectedInvocation
            },
            now: Date.init
        )

        let segmentation = SegmentationOutput(
            logProbs: [],
            numChunks: 0,
            numFrames: 0,
            numSpeakers: 0
        )

        do {
            _ = try await manager.clusterFromEmbeddings(
                segmentation: segmentation,
                embeddings: []
            )
            XCTFail("Expected invalid configuration")
        } catch OfflineDiarizationError.invalidConfiguration(let message) {
            XCTAssertTrue(message.contains("clustering.threshold"))
        } catch {
            XCTFail("Expected invalidConfiguration, got \(error)")
        }
    }

    func testProcessExcludesModelPreparationFromPostProcessing() async throws {
        var elapsed = 0.0
        let manager = OfflineDiarizerManager(
            modelLoader: { directory, configuration in
                let models = try await OfflineDiarizerModels.load(
                    from: directory,
                    configuration: configuration
                )
                elapsed += 10
                return models
            },
            now: {
                Date(timeIntervalSinceReferenceDate: elapsed)
            }
        )

        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)
        let result = try await manager.process(
            audioSource: ArrayAudioSampleSource(samples: audio),
            audioLoadingSeconds: 0
        )

        guard let timings = result.timings else {
            XCTFail("Expected process to return pipeline timings")
            return
        }

        XCTAssertGreaterThan(timings.modelCompilationSeconds, 0)
        XCTAssertLessThan(
            timings.postProcessingSeconds,
            timings.modelCompilationSeconds,
            "Post-processing must exclude model loading, compilation, and prewarming"
        )
    }

    private enum ModelLoaderError: Error {
        case unexpectedInvocation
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
