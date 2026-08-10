import Foundation
@preconcurrency import CoreML
import XCTest

@testable import FluidAudio

@available(macOS 14.0, *)
final class OfflineDiarizerManagerStagedAPITests: XCTestCase {
    func testClusterFromEmbeddingsChecksCancellationBeforeModels() async throws {
        let loader = ModelLoaderProbe()
        let manager = try makeManager(loader: loader)
        let extraction = makeExtraction(segmentation: validSegmentation(), embeddings: [validEmbedding()])

        withUnsafeCurrentTask { task in
            task?.cancel()
        }

        do {
            _ = try await manager.clusterFromEmbeddings(extraction: extraction)
            XCTFail("Expected cancellation before model loading")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError before model loading, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0)
    }

    func testClusterFromEmbeddingsValidatesConfigurationBeforeModels() async throws {
        let loader = ModelLoaderProbe()
        let manager = try makeManager(
            config: OfflineDiarizerConfig(clusteringThreshold: 1.5),
            loader: loader
        )
        let extraction = makeExtraction(segmentation: validSegmentation(), embeddings: [validEmbedding()])

        do {
            _ = try await manager.clusterFromEmbeddings(extraction: extraction)
            XCTFail("Expected invalid configuration")
        } catch OfflineDiarizationError.invalidConfiguration(let message) {
            XCTAssertTrue(message.contains("clustering.threshold"))
        } catch {
            XCTFail("Expected invalidConfiguration, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0)
    }

    func testClusterRejectsNegativeSegmentationCountsBeforeModelLoading() async throws {
        let segmentation = SegmentationOutput(
            logProbs: [],
            speakerWeights: [],
            numChunks: -1,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [],
            frameDuration: 0.02
        )

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: segmentation,
            embeddings: [],
            messageContains: "numChunks"
        )
    }

    func testClusterRejectsNonFiniteFrameDurationBeforeModelLoading() async throws {
        let segmentation = SegmentationOutput(
            logProbs: [[[0]]],
            speakerWeights: [[[1]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [0],
            frameDuration: .nan
        )

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: segmentation,
            embeddings: [validEmbedding()],
            messageContains: "frameDuration"
        )
    }

    func testClusterRejectsNonFiniteChunkOffsetBeforeModelLoading() async throws {
        let segmentation = SegmentationOutput(
            logProbs: [[[0]]],
            speakerWeights: [[[1]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [.infinity],
            frameDuration: 0.02
        )

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: segmentation,
            embeddings: [validEmbedding()],
            messageContains: "chunkOffsets"
        )
    }

    func testClusterRejectsInconsistentSegmentationDimensionsBeforeModelLoading() async throws {
        let segmentation = SegmentationOutput(
            logProbs: [[[0]]],
            speakerWeights: [[[1]]],
            numChunks: 2,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [0, 1],
            frameDuration: 0.02
        )

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: segmentation,
            embeddings: [],
            messageContains: "logProbs"
        )
    }

    func testClusterRejectsInvalidEmbeddingDimensionsBeforeModelLoading() async throws {
        let embedding = validEmbedding(embedding256: [Float](repeating: 0, count: 255))

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: validSegmentation(),
            embeddings: [embedding],
            messageContains: "256"
        )
    }

    func testClusterRejectsOutOfRangeEmbeddingIndicesBeforeModelLoading() async throws {
        let embedding = validEmbedding(chunkIndex: 1)

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: validSegmentation(),
            embeddings: [embedding],
            messageContains: "chunkIndex"
        )
    }

    func testClusterRejectsNonFiniteEmbeddingValuesBeforeModelLoading() async throws {
        var embeddingValues = [Float](repeating: 0, count: 256)
        embeddingValues[42] = .infinity
        let embedding = validEmbedding(embedding256: embeddingValues)

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: validSegmentation(),
            embeddings: [embedding],
            messageContains: "finite"
        )
    }

    func testClusterRejectsInvalidRhoDimensionsBeforeModelLoading() async throws {
        let embedding = validEmbedding(rho128: [Double](repeating: 0, count: 127))

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: validSegmentation(),
            embeddings: [embedding],
            messageContains: "128"
        )
    }

    func testClusterRejectsNonFiniteSpeakerWeightsBeforeModelLoading() async throws {
        let segmentation = SegmentationOutput(
            logProbs: [[[0, 0, 0, 0, 0, 0, 0, 0]]],
            speakerWeights: [[[.nan, 0, 0]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 3,
            chunkOffsets: [0],
            frameDuration: 0.02
        )

        try await assertProcessingFailureBeforeModelLoading(
            segmentation: segmentation,
            embeddings: [validEmbedding()],
            messageContains: "speakerWeights"
        )
    }

    func testClusterRejectsNonFinitePriorTimingBeforeModelLoading() async throws {
        let loader = ModelLoaderProbe()
        let manager = try makeManager(loader: loader)
        let extraction = makeExtraction(
            segmentation: validSegmentation(),
            embeddings: [validEmbedding()],
            timings: PipelineTimings(audioLoadingSeconds: .infinity)
        )

        do {
            _ = try await manager.clusterFromEmbeddings(extraction: extraction)
            XCTFail("Expected invalid prior timings")
        } catch OfflineDiarizationError.processingFailed(let message) {
            XCTAssertTrue(message.contains("timings"))
        } catch {
            XCTFail("Expected processingFailed, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0)
    }

    func testClusterRejectsInvalidSpeakerOverrideBeforeModelLoading() async throws {
        let loader = ModelLoaderProbe()
        let manager = try makeManager(loader: loader)
        let extraction = makeExtraction(segmentation: validSegmentation(), embeddings: [validEmbedding()])

        do {
            _ = try await manager.clusterFromEmbeddings(extraction: extraction, numSpeakers: 0)
            XCTFail("Expected invalid speaker override")
        } catch OfflineDiarizationError.invalidConfiguration(let message) {
            XCTAssertTrue(message.contains("numSpeakers"))
        } catch {
            XCTFail("Expected invalidConfiguration, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0)
    }

    func testPreCancelledProcessDoesNotLoadModels() async throws {
        let loader = ModelLoaderProbe(error: CancellationError())
        let manager = try makeManager(loader: loader)
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)

        withUnsafeCurrentTask { task in
            task?.cancel()
        }

        do {
            _ = try await manager.process(audio: audio)
            XCTFail("Expected cancellation before model loading")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0)
    }

    func testPreCancelledExtractionDoesNotLoadModels() async throws {
        let loader = ModelLoaderProbe(error: CancellationError())
        let manager = try makeManager(loader: loader)
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)

        withUnsafeCurrentTask { task in
            task?.cancel()
        }

        do {
            _ = try await manager.extractEmbeddings(
                audioSource: ArrayAudioSampleSource(samples: audio)
            )
            XCTFail("Expected cancellation before model loading")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0)
    }

    func testLoaderCancellationIsNotRetried() async throws {
        let loader = ModelLoaderProbe(error: CancellationError())
        let manager = try makeManager(loader: loader)
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)

        do {
            _ = try await manager.extractEmbeddings(
                audioSource: ArrayAudioSampleSource(samples: audio)
            )
            XCTFail("Expected loader cancellation")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 1)
    }

    func testPrewarmCancellationStopsBeforeEmbeddingStage() async throws {
        let gate = PrewarmCancellationGate()
        let hooks = OfflineDiarizerPrewarmHooks(
            beforeSegmentation: {
                throw CancellationError()
            },
            beforeEmbedding: {
                await gate.recordEmbeddingStage()
            }
        )
        let manager = try makeManager(
            loader: ModelLoaderProbe(),
            modelLoader: { _, configuration in
                try await OfflineDiarizerModels.load(configuration: configuration)
            },
            prewarmHooks: hooks
        )

        do {
            try await manager.prepareModels()
            XCTFail("Expected prewarm cancellation")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
        let embeddingStageStarted = await gate.embeddingStageStarted
        XCTAssertFalse(embeddingStageStarted)
    }

    func testWorkerFailureCancelsBlockedSiblingPromptly() async throws {
        let gate = WorkerFailureGate()
        let hooks = OfflineDiarizerWorkerHooks(
            beforeSegmentation: {
                try await gate.blockSegmentationWorker()
            },
            beforeEmbedding: {
                try await gate.failEmbeddingAfterSegmentationBlocks()
            }
        )
        let manager = try makeManager(
            loader: ModelLoaderProbe(),
            modelLoader: { _, configuration in
                try await OfflineDiarizerModels.load(configuration: configuration)
            },
            workerHooks: hooks
        )
        try await manager.prepareModels()
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)

        do {
            _ = try await manager.extractEmbeddings(
                audioSource: ArrayAudioSampleSource(samples: audio)
            )
            XCTFail("Expected embedding worker failure")
        } catch WorkerFailureGate.Failure.embeddingFailed {
            // Expected.
        } catch {
            XCTFail("Expected embeddingFailed, got \(error)")
        }

        let segmentationWasCancelled = await gate.segmentationWasCancelled
        XCTAssertTrue(segmentationWasCancelled)
    }

    func testCallerCancellationWinsConcurrentWorkerFailure() async throws {
        let entryGate = CoordinatorEntryGate()
        let delayedResult = Task.detached {
            try await Task.sleep(for: .milliseconds(100))
            return 1
        }
        let segmentationTask = Task<Int, Error> {
            try await delayedResult.value
        }
        let embeddingTask = Task<String, Error> {
            throw CoordinatorRaceFailure.workerFailed
        }
        let caller = Task {
            await entryGate.wait()
            return try await OfflineDiarizerWorkerCoordinator.awaitResults(
                segmentationTask: segmentationTask,
                embeddingTask: embeddingTask,
                terminateStream: { _ in }
            )
        }

        caller.cancel()
        await entryGate.release()

        do {
            _ = try await caller.value
            XCTFail("Expected caller cancellation to take precedence")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }
    }

    func testPublicStagedFlowPreservesTimingsAndSpeakerOverride() async throws {
        let config = OfflineDiarizerConfig(
            minSegmentDuration: 0,
            minGapDuration: 0,
            exclusiveSegments: false
        )
        let extractionManager = try makeManager(
            config: config,
            loader: ModelLoaderProbe(),
            modelLoader: { _, configuration in
                try await OfflineDiarizerModels.load(configuration: configuration)
            }
        )
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)
        let extraction = try await extractionManager.extractEmbeddings(
            audioSource: ArrayAudioSampleSource(samples: audio),
            audioLoadingSeconds: 1.25
        )
        let priorTimings = extraction.timings
        let spacedOffsets = extraction.segmentation.chunkOffsets.indices.map { Double($0) * 10 }
        let spacedSegmentation = SegmentationOutput(
            logProbs: extraction.segmentation.logProbs,
            speakerWeights: extraction.segmentation.speakerWeights,
            numChunks: extraction.segmentation.numChunks,
            numFrames: extraction.segmentation.numFrames,
            numSpeakers: extraction.segmentation.numSpeakers,
            chunkOffsets: spacedOffsets,
            frameDuration: extraction.segmentation.frameDuration
        )
        let spacedEmbeddings = extraction.embeddings.map { embedding in
            let chunkOffset = spacedOffsets[embedding.chunkIndex]
            return TimedEmbedding(
                chunkIndex: embedding.chunkIndex,
                speakerIndex: embedding.speakerIndex,
                startFrame: embedding.startFrame,
                endFrame: embedding.endFrame,
                frameWeights: embedding.frameWeights,
                startTime: chunkOffset + Double(embedding.startFrame) * spacedSegmentation.frameDuration,
                endTime: chunkOffset + Double(embedding.endFrame + 1) * spacedSegmentation.frameDuration,
                embedding256: embedding.embedding256,
                rho128: embedding.rho128
            )
        }
        let stagedExtraction = makeExtraction(
            segmentation: spacedSegmentation,
            embeddings: spacedEmbeddings,
            timings: priorTimings
        )

        var elapsed = 0.0
        let clusteringManager = try makeManager(
            config: config,
            loader: ModelLoaderProbe(),
            modelLoader: { _, configuration in
                let models = try await OfflineDiarizerModels.load(configuration: configuration)
                elapsed += 10
                return models
            },
            now: { Date(timeIntervalSinceReferenceDate: elapsed) }
        )

        let result = try await clusteringManager.clusterFromEmbeddings(
            extraction: stagedExtraction,
            numSpeakers: 2
        )
        let singleSpeakerResult = try await clusteringManager.clusterFromEmbeddings(
            extraction: stagedExtraction,
            numSpeakers: 1
        )

        guard let timings = result.timings else {
            XCTFail("Expected staged flow timings")
            return
        }
        XCTAssertEqual(timings.audioLoadingSeconds, 1.25, accuracy: 0.000_001)
        XCTAssertEqual(timings.segmentationSeconds, priorTimings.segmentationSeconds, accuracy: 0.000_001)
        XCTAssertEqual(
            timings.embeddingExtractionSeconds,
            priorTimings.embeddingExtractionSeconds,
            accuracy: 0.000_001
        )
        XCTAssertGreaterThan(timings.modelCompilationSeconds, priorTimings.modelCompilationSeconds)
        XCTAssertEqual(
            timings.postProcessingSeconds,
            0,
            accuracy: 0.000_001,
            "Fresh model preparation must not be classified as post-processing"
        )
        XCTAssertEqual(Set(result.segments.map(\.speakerId)).count, 2)
        XCTAssertEqual(Set(singleSpeakerResult.segments.map(\.speakerId)).count, 1)
    }

    func testProcessExcludesModelPreparationFromPostProcessing() async throws {
        var elapsed = 0.0
        let manager = try makeManager(
            loader: ModelLoaderProbe(),
            modelLoader: { _, configuration in
                let models = try await OfflineDiarizerModels.load(configuration: configuration)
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

    private func assertProcessingFailureBeforeModelLoading(
        segmentation: SegmentationOutput,
        embeddings: [TimedEmbedding],
        messageContains expectedText: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws {
        let loader = ModelLoaderProbe()
        let manager = try makeManager(loader: loader)
        let extraction = makeExtraction(segmentation: segmentation, embeddings: embeddings)

        do {
            _ = try await manager.clusterFromEmbeddings(extraction: extraction)
            XCTFail("Expected malformed extraction result to be rejected", file: file, line: line)
        } catch OfflineDiarizationError.processingFailed(let message) {
            XCTAssertTrue(message.contains(expectedText), "Unexpected message: \(message)", file: file, line: line)
        } catch {
            XCTFail("Expected processingFailed, got \(error)", file: file, line: line)
        }
        let invocationCount = await loader.invocationCount
        XCTAssertEqual(invocationCount, 0, file: file, line: line)
    }

    private func makeManager(
        config: OfflineDiarizerConfig = .default,
        loader: ModelLoaderProbe,
        modelLoader: ((URL, MLModelConfiguration?) async throws -> OfflineDiarizerModels)? = nil,
        now: @escaping () -> Date = Date.init,
        workerHooks: OfflineDiarizerWorkerHooks = .none,
        prewarmHooks: OfflineDiarizerPrewarmHooks = .none
    ) throws -> OfflineDiarizerManager {
        let modelsDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("offline-diarizer-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        addTeardownBlock {
            try? FileManager.default.removeItem(at: modelsDirectory)
        }
        return OfflineDiarizerManager(
            config: config,
            modelLoader: modelLoader ?? { directory, _ in
                try await loader.load(directory: directory)
            },
            now: now,
            modelsDirectory: modelsDirectory,
            workerHooks: workerHooks,
            prewarmHooks: prewarmHooks
        )
    }

    private func makeExtraction(
        segmentation: SegmentationOutput,
        embeddings: [TimedEmbedding],
        timings: PipelineTimings = PipelineTimings()
    ) -> OfflineDiarizerEmbeddingResult {
        OfflineDiarizerEmbeddingResult(
            segmentation: segmentation,
            embeddings: embeddings,
            timings: timings
        )
    }

    private func validSegmentation() -> SegmentationOutput {
        SegmentationOutput(
            logProbs: [[[0, 0, 0, 0, 0, 0, 0, 0]]],
            speakerWeights: [[[1, 0, 0]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 3,
            chunkOffsets: [0],
            frameDuration: 0.02
        )
    }

    private func validEmbedding(
        chunkIndex: Int = 0,
        embedding256: [Float] = [Float](repeating: 0, count: 256),
        rho128: [Double] = [Double](repeating: 0, count: 128)
    ) -> TimedEmbedding {
        TimedEmbedding(
            chunkIndex: chunkIndex,
            speakerIndex: 0,
            startFrame: 0,
            endFrame: 0,
            frameWeights: [1],
            startTime: 0,
            endTime: 0.02,
            embedding256: embedding256,
            rho128: rho128
        )
    }

    private enum ModelLoaderError: Error {
        case unexpectedInvocation
    }

    private actor ModelLoaderProbe {
        private(set) var directories: [URL] = []
        let error: any Error & Sendable

        init(error: any Error & Sendable = ModelLoaderError.unexpectedInvocation) {
            self.error = error
        }

        var invocationCount: Int {
            directories.count
        }

        func load(directory: URL) throws -> OfflineDiarizerModels {
            directories.append(directory.standardizedFileURL)
            throw error
        }
    }

    private actor WorkerFailureGate {
        enum Failure: Error {
            case embeddingFailed
        }

        private var segmentationBlocked = false
        private var blockedObserver: CheckedContinuation<Void, Never>?
        private(set) var segmentationWasCancelled = false

        func blockSegmentationWorker() async throws {
            segmentationBlocked = true
            blockedObserver?.resume()
            blockedObserver = nil

            do {
                try await Task.sleep(for: .milliseconds(500))
            } catch is CancellationError {
                segmentationWasCancelled = true
                throw CancellationError()
            }
        }

        func failEmbeddingAfterSegmentationBlocks() async throws {
            if !segmentationBlocked {
                await withCheckedContinuation { continuation in
                    blockedObserver = continuation
                }
            }
            throw Failure.embeddingFailed
        }
    }

    private actor PrewarmCancellationGate {
        private(set) var embeddingStageStarted = false

        func recordEmbeddingStage() {
            embeddingStageStarted = true
        }
    }

    private enum CoordinatorRaceFailure: Error {
        case workerFailed
    }

    private actor CoordinatorEntryGate {
        private var continuation: CheckedContinuation<Void, Never>?
        private var isReleased = false

        func wait() async {
            guard !isReleased else { return }
            await withCheckedContinuation { continuation in
                self.continuation = continuation
            }
        }

        func release() {
            isReleased = true
            continuation?.resume()
            continuation = nil
        }
    }

}
