import Accelerate
@preconcurrency import CoreML
import Foundation
import OSLog

@available(macOS 14.0, iOS 17.0, *)
struct OfflineDiarizerWorkerHooks: Sendable {
    let beforeSegmentation: @Sendable () async throws -> Void
    let beforeEmbedding: @Sendable () async throws -> Void

    static let none = OfflineDiarizerWorkerHooks(
        beforeSegmentation: {},
        beforeEmbedding: {}
    )
}

@available(macOS 14.0, iOS 17.0, *)
struct OfflineDiarizerPrewarmHooks: Sendable {
    let beforeSegmentation: @Sendable () async throws -> Void
    let beforeEmbedding: @Sendable () async throws -> Void

    static let none = OfflineDiarizerPrewarmHooks(
        beforeSegmentation: {},
        beforeEmbedding: {}
    )
}

@available(macOS 14.0, iOS 17.0, *)
public final class OfflineDiarizerManager {
    private let logger = AppLogger(category: "OfflineDiarizer")
    private let config: OfflineDiarizerConfig
    private let modelLoader: (URL, MLModelConfiguration?) async throws -> OfflineDiarizerModels
    private let now: () -> Date
    private let modelsDirectory: URL
    private let workerHooks: OfflineDiarizerWorkerHooks
    private let prewarmHooks: OfflineDiarizerPrewarmHooks

    // CoreML models are not Sendable but are used read-only after initialization.
    // We manage the safety ourselves by only writing during initialization.
    nonisolated(unsafe) private var models: OfflineDiarizerModels?

    public init(config: OfflineDiarizerConfig = .default) {
        self.config = config
        self.modelLoader = { directory, configuration in
            try await OfflineDiarizerModels.load(from: directory, configuration: configuration)
        }
        self.now = { Date() }
        self.modelsDirectory = OfflineDiarizerModels.defaultModelsDirectory().standardizedFileURL
        self.workerHooks = .none
        self.prewarmHooks = .none
    }

    internal init(
        config: OfflineDiarizerConfig = .default,
        modelLoader: @escaping (URL, MLModelConfiguration?) async throws -> OfflineDiarizerModels,
        now: @escaping () -> Date,
        modelsDirectory: URL = OfflineDiarizerModels.defaultModelsDirectory(),
        workerHooks: OfflineDiarizerWorkerHooks = .none,
        prewarmHooks: OfflineDiarizerPrewarmHooks = .none
    ) {
        self.config = config
        self.modelLoader = modelLoader
        self.now = now
        self.modelsDirectory = modelsDirectory.standardizedFileURL
        self.workerHooks = workerHooks
        self.prewarmHooks = prewarmHooks
    }

    public func initialize(models: OfflineDiarizerModels) {
        self.models = models
        logger.info("Offline diarizer models initialized")
    }

    /// Ensure offline diarizer models are available, downloading and compiling them when needed.
    /// - Parameters:
    ///   - directory: Custom cache directory. Defaults to `OfflineDiarizerModels.defaultModelsDirectory()`.
    ///   - configuration: Optional CoreML configuration to use during compilation.
    ///   - forceRedownload: When `true`, the cached repo is deleted before attempting to load.
    public func prepareModels(
        directory: URL? = nil,
        configuration: MLModelConfiguration? = nil,
        forceRedownload: Bool = false
    ) async throws {
        try Task.checkCancellation()

        if !forceRedownload, models != nil {
            logger.debug("Offline diarizer models already prepared; skipping load")
            return
        }

        let targetDirectory =
            directory?.standardizedFileURL
            ?? modelsDirectory

        if forceRedownload {
            do {
                try purgeDiarizerRepo(at: targetDirectory)
            } catch {
                logger.warning(
                    "Failed to purge diarizer cache during forced reload: \(error.localizedDescription)")
            }
        }

        do {
            let loadedModels = try await modelLoader(targetDirectory, configuration)
            try Task.checkCancellation()
            initialize(models: loadedModels)
            try await prewarmModelsIfNeeded(loadedModels)
            try Task.checkCancellation()
            logger.info("Offline diarizer models loaded from \(targetDirectory.path)")
        } catch {
            if error is CancellationError || Task.isCancelled {
                throw CancellationError()
            }

            logger.error(
                "Initial offline diarizer model load failed: \(error.localizedDescription)")
            logger.info("Attempting fallback download and compilation")

            do {
                try purgeDiarizerRepo(at: targetDirectory)
            } catch {
                logger.warning(
                    "Failed to remove cached diarizer repo before fallback: \(error.localizedDescription)")
            }

            do {
                try Task.checkCancellation()
                let reloadedModels = try await modelLoader(targetDirectory, configuration)
                try Task.checkCancellation()
                initialize(models: reloadedModels)
                try await prewarmModelsIfNeeded(reloadedModels)
                try Task.checkCancellation()

                let durationText = String(format: "%.2f", reloadedModels.compilationDuration)
                logger.info(
                    "Fallback download + compile completed in \(durationText)s at \(targetDirectory.path)")
            } catch {
                if error is CancellationError || Task.isCancelled {
                    throw CancellationError()
                }

                logger.error(
                    "Fallback offline diarizer model load failed: \(error.localizedDescription)")
                throw error
            }
        }
    }

    public func process(audio: [Float]) async throws -> DiarizationResult {
        try await process(
            audioSource: ArrayAudioSampleSource(samples: audio),
            audioLoadingSeconds: 0
        )
    }

    /// Process audio from a file URL using memory-mapped streaming for efficiency.
    /// Automatically converts the audio to the target sample rate and processes in chunks.
    /// - Parameter url: Path to the audio file
    /// - Returns: Diarization result with speaker segments
    public func process(_ url: URL) async throws -> DiarizationResult {
        try Task.checkCancellation()

        let factory = AudioSourceFactory()
        let (source, loadDuration) = try factory.makeDiskBackedSource(
            from: url,
            targetSampleRate: config.segmentation.sampleRate
        )
        defer { source.cleanup() }

        return try await process(
            audioSource: source,
            audioLoadingSeconds: loadDuration
        )
    }

    public func process(
        audioSource: AudioSampleSource,
        audioLoadingSeconds: TimeInterval
    ) async throws -> DiarizationResult {
        try Task.checkCancellation()
        try validateTiming(audioLoadingSeconds, name: "audioLoadingSeconds")
        try config.validate()
        if models == nil {
            try await prepareModels()
        }
        try Task.checkCancellation()

        let totalStart = now()
        let extraction = try await runExtractEmbeddings(audioSource: audioSource)
        let clustering = try await runClusterFromEmbeddings(
            segmentation: extraction.segmentation,
            embeddings: extraction.embeddings,
            numSpeakers: nil
        )
        let totalProcessing = now().timeIntervalSince(totalStart)
        let timings = PipelineTimings(
            modelCompilationSeconds: extraction.modelCompilationSeconds,
            audioLoadingSeconds: audioLoadingSeconds,
            segmentationSeconds: extraction.segmentationSeconds,
            embeddingExtractionSeconds: extraction.embeddingExtractionSeconds,
            speakerClusteringSeconds: clustering.speakerClusteringSeconds,
            postProcessingSeconds: max(
                0,
                totalProcessing
                    - extraction.segmentationSeconds
                    - extraction.embeddingExtractionSeconds
                    - clustering.speakerClusteringSeconds
            )
        )
        return DiarizationResult(
            segments: clustering.segments,
            speakerDatabase: clustering.speakerDatabase,
            timings: timings
        )
    }

    /// Run segmentation and embedding extraction, returning a read-only staged result.
    /// Callers can inspect this result between extraction and clustering (for example, to
    /// estimate a speaker count) before invoking ``clusterFromEmbeddings(extraction:numSpeakers:)``.
    public func extractEmbeddings(
        audioSource: AudioSampleSource,
        audioLoadingSeconds: TimeInterval = 0
    ) async throws -> OfflineDiarizerEmbeddingResult {
        try Task.checkCancellation()
        try validateTiming(audioLoadingSeconds, name: "audioLoadingSeconds")
        let extraction = try await runExtractEmbeddings(audioSource: audioSource)
        return OfflineDiarizerEmbeddingResult(
            segmentation: extraction.segmentation,
            embeddings: extraction.embeddings,
            timings: PipelineTimings(
                modelCompilationSeconds: extraction.modelCompilationSeconds,
                audioLoadingSeconds: audioLoadingSeconds,
                segmentationSeconds: extraction.segmentationSeconds,
                embeddingExtractionSeconds: extraction.embeddingExtractionSeconds
            )
        )
    }

    /// Cluster a read-only extraction result into speaker segments. When `numSpeakers`
    /// is non-nil it overrides any speaker-count constraint set on the manager's config
    /// for this call only (the underlying config is not mutated).
    public func clusterFromEmbeddings(
        extraction: OfflineDiarizerEmbeddingResult,
        numSpeakers: Int? = nil
    ) async throws -> DiarizationResult {
        try Task.checkCancellation()
        try config.validate()
        try validateExtractionResult(extraction)
        try validateSpeakerCountOverride(numSpeakers, embeddingCount: extraction.embeddings.count)

        let requiresPreparation = models == nil
        if requiresPreparation {
            try await prepareModels()
        }
        try Task.checkCancellation()

        let additionalModelCompilation =
            requiresPreparation
            ? models?.compilationDuration ?? 0
            : 0
        let totalStart = now()
        let clustering = try await runClusterFromEmbeddings(
            segmentation: extraction.segmentation,
            embeddings: extraction.embeddings,
            numSpeakers: numSpeakers
        )
        let totalProcessing = now().timeIntervalSince(totalStart)
        let priorTimings = extraction.timings
        let timings = PipelineTimings(
            modelCompilationSeconds: priorTimings.modelCompilationSeconds + additionalModelCompilation,
            audioLoadingSeconds: priorTimings.audioLoadingSeconds,
            segmentationSeconds: priorTimings.segmentationSeconds,
            embeddingExtractionSeconds: priorTimings.embeddingExtractionSeconds,
            speakerClusteringSeconds: priorTimings.speakerClusteringSeconds + clustering.speakerClusteringSeconds,
            postProcessingSeconds: priorTimings.postProcessingSeconds
                + max(0, totalProcessing - clustering.speakerClusteringSeconds)
        )
        return DiarizationResult(
            segments: clustering.segments,
            speakerDatabase: clustering.speakerDatabase,
            timings: timings
        )
    }

    /// Internal result of the segmentation + embedding extraction stages, including the
    /// per-stage wall-clock timings needed to reconstruct ``PipelineTimings`` in `process()`.
    private struct EmbeddingExtractionResult: Sendable {
        let segmentation: SegmentationOutput
        let embeddings: [TimedEmbedding]
        let segmentationSeconds: TimeInterval
        let embeddingExtractionSeconds: TimeInterval
        let modelCompilationSeconds: TimeInterval
    }

    /// Internal result of the clustering + reconstruction stages.
    private struct ClusterFromEmbeddingsResult: Sendable {
        let segments: [TimedSpeakerSegment]
        let speakerDatabase: [String: [Float]]
        let speakerClusteringSeconds: TimeInterval
    }

    private func runExtractEmbeddings(
        audioSource: AudioSampleSource
    ) async throws -> EmbeddingExtractionResult {
        try Task.checkCancellation()
        try config.validate()
        if models == nil {
            try await prepareModels()
        }
        try Task.checkCancellation()

        guard let models else {
            throw OfflineDiarizationError.modelNotLoaded("offline-diarizer")
        }

        let streamPair = AsyncThrowingStream<SegmentationChunk, Error>.makeStream()
        let chunkStream = streamPair.stream
        let chunkContinuation = streamPair.continuation

        // Capture models for concurrent tasks
        let capturedModels = models
        let capturedConfig = config
        let capturedWorkerHooks = workerHooks

        let segmentationTask = Task(priority: .userInitiated) {
            [capturedModels, capturedConfig, capturedWorkerHooks] () throws -> (SegmentationOutput, TimeInterval) in
            try await capturedWorkerHooks.beforeSegmentation()
            let processor = OfflineSegmentationProcessor()
            let start = Date()
            do {
                let segmentation = try await processor.process(
                    audioSource: audioSource,
                    segmentationModel: capturedModels.segmentationModel,
                    config: capturedConfig,
                    chunkHandler: { chunk in
                        switch chunkContinuation.yield(chunk) {
                        case .enqueued, .dropped:
                            return .continue
                        case .terminated:
                            return .stop
                        @unknown default:
                            return .stop
                        }
                    }
                )
                chunkContinuation.finish()
                return (segmentation, Date().timeIntervalSince(start))
            } catch {
                chunkContinuation.finish(throwing: error)
                throw error
            }
        }

        let embeddingTask = Task(priority: .userInitiated) {
            [capturedModels, capturedConfig, capturedWorkerHooks] () throws -> ([TimedEmbedding], TimeInterval) in
            try await capturedWorkerHooks.beforeEmbedding()
            let extractor = OfflineEmbeddingExtractor(
                fbankModel: capturedModels.fbankModel,
                embeddingModel: capturedModels.embeddingModel,
                pldaTransform: PLDATransform(pldaRhoModel: capturedModels.pldaRhoModel, psi: capturedModels.pldaPsi),
                config: capturedConfig
            )
            let start = Date()
            let embeddings = try await extractor.extractEmbeddings(
                audioSource: audioSource,
                segmentationStream: chunkStream
            )
            return (embeddings, Date().timeIntervalSince(start))
        }

        let (segmentationResult, embeddingResult) =
            try await OfflineDiarizerWorkerCoordinator.awaitResults(
                segmentationTask: segmentationTask,
                embeddingTask: embeddingTask,
                terminateStream: { error in
                    chunkContinuation.finish(throwing: error)
                }
            )

        try Task.checkCancellation()

        let (segmentation, segmentationTime) = segmentationResult
        logger.debug("Segmentation completed in \(segmentationTime)s (async)")

        let (timedEmbeddings, embeddingTime) = embeddingResult
        logger.debug("Embedding extraction produced \(timedEmbeddings.count) vectors in \(embeddingTime)s (async)")

        return EmbeddingExtractionResult(
            segmentation: segmentation,
            embeddings: timedEmbeddings,
            segmentationSeconds: segmentationTime,
            embeddingExtractionSeconds: embeddingTime,
            modelCompilationSeconds: models.compilationDuration
        )
    }

    private func runClusterFromEmbeddings(
        segmentation: SegmentationOutput,
        embeddings timedEmbeddings: [TimedEmbedding],
        numSpeakers: Int?
    ) async throws -> ClusterFromEmbeddingsResult {
        try Task.checkCancellation()
        try config.validate()
        try validateStagedInputs(segmentation: segmentation, embeddings: timedEmbeddings)
        try validateSpeakerCountOverride(numSpeakers, embeddingCount: timedEmbeddings.count)

        guard let models else {
            throw OfflineDiarizationError.modelNotLoaded("offline-diarizer")
        }

        let pldaTransform = PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi)

        guard !timedEmbeddings.isEmpty else {
            throw OfflineDiarizationError.noSpeechDetected
        }

        let embeddingFeatures = timedEmbeddings.map { $0.embedding256.map { Double($0) } }
        let rhoFeatures = timedEmbeddings.map { $0.rho128 }

        let clusteringStart = Date()
        let trainingIndices = selectTrainingEmbeddings(
            timedEmbeddings: timedEmbeddings
        )

        let trainingEmbeddings = trainingIndices.map { embeddingFeatures[$0] }
        let trainingRho = trainingIndices.map { rhoFeatures[$0] }

        logger.debug(
            "Clustering will use \(trainingEmbeddings.count)/\(timedEmbeddings.count) embeddings (NaN filtered)"
        )

        let initialClusters: [Int]
        if trainingEmbeddings.count >= 2 {
            initialClusters = AHCClustering().cluster(
                embeddingFeatures: trainingEmbeddings,
                threshold: config.clusteringThreshold
            )
        } else {
            initialClusters = Array(repeating: 0, count: trainingEmbeddings.count)
        }
        try Task.checkCancellation()

        let effectiveNumSpeakers = numSpeakers ?? config.clustering.numSpeakers

        let vbxOutput: VBxOutput
        if !trainingRho.isEmpty, !initialClusters.isEmpty {
            let hasConstraints =
                effectiveNumSpeakers != nil
                || config.clustering.minSpeakers != nil
                || config.clustering.maxSpeakers != nil

            let constraints: SpeakerCountConstraints? =
                hasConstraints
                ? SpeakerCountConstraints.resolve(
                    numEmbeddings: trainingEmbeddings.count,
                    numSpeakers: effectiveNumSpeakers,
                    minSpeakers: config.clustering.minSpeakers,
                    maxSpeakers: config.clustering.maxSpeakers
                )
                : nil

            vbxOutput = VBxClustering(config: config, pldaTransform: pldaTransform).refineWithConstraints(
                rhoFeatures: trainingRho,
                trainingEmbeddings: trainingEmbeddings,
                initialClusters: initialClusters,
                constraints: constraints
            )
        } else {
            vbxOutput = VBxOutput(
                gamma: [],
                pi: [],
                hardClusters: [initialClusters],
                centroids: [],
                numClusters: initialClusters.max().map { $0 + 1 } ?? 0,
                elbos: []
            )
        }
        try Task.checkCancellation()

        let centroidComputation = computeCentroids(
            trainingEmbeddings: trainingEmbeddings,
            vbxOutput: vbxOutput,
            initialClusters: initialClusters
        )
        var centroids = centroidComputation.centroids
        if centroids.isEmpty {
            centroids = computeFallbackCentroids(from: embeddingFeatures)
        }
        let assignments = assignEmbeddings(
            embeddingFeatures: embeddingFeatures,
            centroids: centroids
        )
        try Task.checkCancellation()

        let chunkAssignments = buildChunkAssignments(
            segmentation: segmentation,
            timedEmbeddings: timedEmbeddings,
            assignments: assignments,
            clusterCount: centroids.count
        )
        try Task.checkCancellation()

        let clusteringTime = Date().timeIntervalSince(clusteringStart)
        if !assignments.isEmpty {
            let histogram = assignments.reduce(into: [:]) { partialResult, cluster in
                partialResult[cluster, default: 0] += 1
            }
            logger.debug(
                "Clustering completed in \(clusteringTime)s with \(centroids.count) centroids (assignment histogram: \(histogram))"
            )
        } else {
            logger.debug("Clustering completed in \(clusteringTime)s with no assignments")
        }

        let reconstruction = OfflineReconstruction(config: config)
        let segments = reconstruction.buildSegments(
            segmentation: segmentation,
            hardClusters: chunkAssignments,
            centroids: centroids
        )

        let speakerDatabase = reconstruction.buildSpeakerDatabase(segments: segments)
        try Task.checkCancellation()

        if let exportPath = config.embeddingExportPath {
            try exportEmbeddings(
                embeddings: timedEmbeddings,
                assignments: assignments,
                path: exportPath
            )
        }
        try Task.checkCancellation()

        return ClusterFromEmbeddingsResult(
            segments: segments,
            speakerDatabase: speakerDatabase,
            speakerClusteringSeconds: clusteringTime
        )
    }

    private func validateExtractionResult(_ extraction: OfflineDiarizerEmbeddingResult) throws {
        try validateStagedInputs(
            segmentation: extraction.segmentation,
            embeddings: extraction.embeddings
        )

        let timingValues: [(name: String, value: TimeInterval)] = [
            ("modelCompilationSeconds", extraction.timings.modelCompilationSeconds),
            ("audioLoadingSeconds", extraction.timings.audioLoadingSeconds),
            ("segmentationSeconds", extraction.timings.segmentationSeconds),
            ("embeddingExtractionSeconds", extraction.timings.embeddingExtractionSeconds),
            ("speakerClusteringSeconds", extraction.timings.speakerClusteringSeconds),
            ("postProcessingSeconds", extraction.timings.postProcessingSeconds),
            ("totalInferenceSeconds", extraction.timings.totalInferenceSeconds),
            ("totalProcessingSeconds", extraction.timings.totalProcessingSeconds),
        ]
        for timing in timingValues where !timing.value.isFinite || timing.value < 0 {
            throw OfflineDiarizationError.processingFailed(
                "extraction timings.\(timing.name) must be finite and nonnegative"
            )
        }
    }

    private func validateTiming(_ value: TimeInterval, name: String) throws {
        guard value.isFinite, value >= 0 else {
            throw OfflineDiarizationError.processingFailed(
                "\(name) must be finite and nonnegative"
            )
        }
    }

    private func validateSpeakerCountOverride(_ numSpeakers: Int?, embeddingCount: Int) throws {
        guard let numSpeakers else { return }
        guard numSpeakers > 0, numSpeakers <= embeddingCount else {
            throw OfflineDiarizationError.invalidConfiguration(
                "numSpeakers must be within 1...\(embeddingCount), got \(numSpeakers)"
            )
        }
    }

    private func validateStagedInputs(
        segmentation: SegmentationOutput,
        embeddings: [TimedEmbedding]
    ) throws {
        guard segmentation.numChunks > 0 else {
            throw OfflineDiarizationError.processingFailed("segmentation numChunks must be positive")
        }
        guard segmentation.numFrames > 0 else {
            throw OfflineDiarizationError.processingFailed("segmentation numFrames must be positive")
        }
        guard segmentation.numSpeakers > 0 else {
            throw OfflineDiarizationError.processingFailed("segmentation numSpeakers must be positive")
        }
        guard segmentation.frameDuration.isFinite, segmentation.frameDuration > 0 else {
            throw OfflineDiarizationError.processingFailed(
                "segmentation frameDuration must be finite and positive"
            )
        }
        guard segmentation.logProbs.count == segmentation.numChunks else {
            throw OfflineDiarizationError.processingFailed(
                "segmentation logProbs count must equal numChunks"
            )
        }
        guard segmentation.speakerWeights.count == segmentation.numChunks else {
            throw OfflineDiarizationError.processingFailed(
                "segmentation speakerWeights count must equal numChunks"
            )
        }
        guard segmentation.chunkOffsets.count == segmentation.numChunks else {
            throw OfflineDiarizationError.processingFailed(
                "segmentation chunkOffsets count must equal numChunks"
            )
        }

        var previousOffset = -Double.infinity
        for offset in segmentation.chunkOffsets {
            guard offset.isFinite, offset >= 0, offset >= previousOffset else {
                throw OfflineDiarizationError.processingFailed(
                    "segmentation chunkOffsets must be finite, nonnegative, and nondecreasing"
                )
            }
            previousOffset = offset
        }

        let maximumEnd =
            (segmentation.chunkOffsets.last ?? 0)
            + Double(segmentation.numFrames) * segmentation.frameDuration
        let reconstructedFrameCount = ceil(maximumEnd / segmentation.frameDuration)
        guard reconstructedFrameCount.isFinite,
            reconstructedFrameCount >= 0,
            reconstructedFrameCount < Double(Int.max)
        else {
            throw OfflineDiarizationError.processingFailed(
                "segmentation timing metadata exceeds the supported frame range"
            )
        }

        var logProbabilityDimension: Int?
        for chunkIndex in 0..<segmentation.numChunks {
            let logProbabilityFrames = segmentation.logProbs[chunkIndex]
            let weightFrames = segmentation.speakerWeights[chunkIndex]
            guard logProbabilityFrames.count == segmentation.numFrames else {
                throw OfflineDiarizationError.processingFailed(
                    "segmentation logProbs chunk \(chunkIndex) must contain numFrames rows"
                )
            }
            guard weightFrames.count == segmentation.numFrames else {
                throw OfflineDiarizationError.processingFailed(
                    "segmentation speakerWeights chunk \(chunkIndex) must contain numFrames rows"
                )
            }

            for frameIndex in 0..<segmentation.numFrames {
                let probabilities = logProbabilityFrames[frameIndex]
                if logProbabilityDimension == nil {
                    logProbabilityDimension = probabilities.count
                }
                guard !probabilities.isEmpty, probabilities.count == logProbabilityDimension else {
                    throw OfflineDiarizationError.processingFailed(
                        "segmentation logProbs must be nonempty and rectangular"
                    )
                }
                guard probabilities.allSatisfy(\.isFinite) else {
                    throw OfflineDiarizationError.processingFailed(
                        "segmentation logProbs values must be finite"
                    )
                }

                let weights = weightFrames[frameIndex]
                guard weights.count == segmentation.numSpeakers else {
                    throw OfflineDiarizationError.processingFailed(
                        "segmentation speakerWeights rows must contain numSpeakers values"
                    )
                }
                guard weights.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 1 }) else {
                    throw OfflineDiarizationError.processingFailed(
                        "segmentation speakerWeights values must be finite and within 0...1"
                    )
                }
            }
        }

        for (index, embedding) in embeddings.enumerated() {
            guard embedding.chunkIndex >= 0, embedding.chunkIndex < segmentation.numChunks else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) chunkIndex is outside segmentation bounds"
                )
            }
            guard embedding.speakerIndex >= 0, embedding.speakerIndex < segmentation.numSpeakers else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) speakerIndex is outside segmentation bounds"
                )
            }
            guard embedding.startFrame >= 0,
                embedding.startFrame <= embedding.endFrame,
                embedding.endFrame < segmentation.numFrames
            else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) frame indices are outside segmentation bounds"
                )
            }
            guard embedding.frameWeights.count == segmentation.numFrames else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) frameWeights must contain numFrames values"
                )
            }
            guard embedding.frameWeights.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 1 }) else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) frameWeights values must be finite and within 0...1"
                )
            }
            guard embedding.startTime.isFinite,
                embedding.endTime.isFinite,
                embedding.startTime >= 0,
                embedding.endTime > embedding.startTime
            else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) times must be finite, nonnegative, and increasing"
                )
            }
            guard embedding.embedding256.count == 256 else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) must contain exactly 256 embedding values"
                )
            }
            guard embedding.embedding256.allSatisfy(\.isFinite) else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) values must be finite"
                )
            }
            guard embedding.rho128.count == 128 else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) must contain exactly 128 rho values"
                )
            }
            guard embedding.rho128.allSatisfy(\.isFinite) else {
                throw OfflineDiarizationError.processingFailed(
                    "embedding \(index) rho values must be finite"
                )
            }
        }
    }

    private func purgeDiarizerRepo(at baseDirectory: URL) throws {
        let repoDirectory = baseDirectory.appendingPathComponent(
            Repo.diarizer.folderName,
            isDirectory: true
        )
        if FileManager.default.fileExists(atPath: repoDirectory.path) {
            try FileManager.default.removeItem(at: repoDirectory)
        }
    }

    private func prewarmModelsIfNeeded(_ models: OfflineDiarizerModels) async throws {
        try Task.checkCancellation()

        do {
            try await prewarmHooks.beforeSegmentation()
            let start = Date()
            try await prewarmSegmentationModel(models.segmentationModel)
            let elapsed = Date().timeIntervalSince(start)
            let elapsedString = String(format: "%.3f", elapsed)
            logger.debug("Segmentation model prewarmed in \(elapsedString)s")
        } catch {
            if error is CancellationError || Task.isCancelled {
                throw CancellationError()
            }
            logger.debug("Segmentation prewarm skipped: \(error.localizedDescription)")
        }

        try Task.checkCancellation()

        do {
            try await prewarmHooks.beforeEmbedding()
            let start = Date()
            try await prewarmEmbeddingStack(models: models)
            let elapsed = Date().timeIntervalSince(start)
            let elapsedString = String(format: "%.3f", elapsed)
            logger.debug("Embedding stack prewarmed in \(elapsedString)s")
        } catch {
            if error is CancellationError || Task.isCancelled {
                throw CancellationError()
            }
            logger.debug("Embedding prewarm skipped: \(error.localizedDescription)")
        }

        try Task.checkCancellation()
    }

    /// Prewarm the segmentation model using Core ML's async prediction API.
    ///
    /// The original implementation invoked `MLModel.prediction(from:options:)` synchronously,
    /// which blocks the current thread while waiting for compute units on the Neural Engine.
    /// When the ANE is contended (for example after model compilation), the synchronous call
    /// can hang indefinitely because there is no way to specify a timeout. iOS 17 introduces
    /// an asynchronous prediction API that integrates with Swift concurrency. By marking
    /// this method `async throws` and awaiting the prediction, we let the task yield while
    /// Core ML schedules the work, avoid deadlocks, and allow cancellation if the caller
    /// decides to abort prewarming.
    private func prewarmSegmentationModel(_ model: MLModel) async throws {
        let shape: [NSNumber] = [
            1,
            1,
            NSNumber(value: config.samplesPerWindow),
        ]
        let array = try MLMultiArray(shape: shape, dataType: .float32)
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(pointer, 1, vDSP_Length(array.count))

        let provider = ZeroCopyDiarizerFeatureProvider(
            features: ["audio": MLFeatureValue(multiArray: array)]
        )
        let options = MLPredictionOptions()
        array.prefetchToNeuralEngine()
        _ = try await model.prediction(from: provider, options: options)
    }

    private func prewarmEmbeddingStack(models: OfflineDiarizerModels) async throws {
        let extractor = OfflineEmbeddingExtractor(
            fbankModel: models.fbankModel,
            embeddingModel: models.embeddingModel,
            pldaTransform: PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi),
            config: config
        )

        let dummyAudio = [Float](repeating: 0, count: config.samplesPerWindow)
        let dummySegmentation = SegmentationOutput(
            logProbs: [[[0]]],
            speakerWeights: [[[1.0]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [0],
            frameDuration: max(1e-3, config.windowDuration)
        )

        _ = try await extractor.extractEmbeddings(
            audio: dummyAudio,
            segmentation: dummySegmentation
        )
    }

    private func selectTrainingEmbeddings(
        timedEmbeddings: [TimedEmbedding]
    ) -> [Int] {
        var selected: [Int] = []
        selected.reserveCapacity(timedEmbeddings.count)

        for (index, embedding) in timedEmbeddings.enumerated() {
            let hasNaN = embedding.embedding256.contains { $0.isNaN || $0.isInfinite }
            if hasNaN {
                continue
            }

            selected.append(index)
        }

        if selected.isEmpty {
            return Array(timedEmbeddings.indices)
        }

        return selected
    }

    private func computeCentroids(
        trainingEmbeddings: [[Double]],
        vbxOutput: VBxOutput,
        initialClusters: [Int]
    ) -> (centroids: [[Double]], mapping: [Int: Int]) {
        guard let dimension = trainingEmbeddings.first?.count else {
            return ([], [:])
        }

        // When K-Means was applied due to speaker count constraints,
        // use the K-Means centroids directly instead of computing from gamma/pi
        if vbxOutput.wasAdjusted, !vbxOutput.centroids.isEmpty {
            let mapping = Dictionary(
                uniqueKeysWithValues: (0..<vbxOutput.centroids.count).map { ($0, $0) }
            )
            return (vbxOutput.centroids, mapping)
        }

        let epsilon = 1e-7
        let gamma = vbxOutput.gamma
        let pi = vbxOutput.pi

        if !gamma.isEmpty, !pi.isEmpty {
            let activeSpeakers = pi.enumerated().filter { $0.element > epsilon }
            if !activeSpeakers.isEmpty {
                var centroids: [[Double]] = []
                centroids.reserveCapacity(activeSpeakers.count)
                var mapping: [Int: Int] = [:]

                for (index, speaker) in activeSpeakers.enumerated() {
                    let speakerIdx = speaker.offset
                    mapping[speakerIdx] = index
                    var numerator = [Double](repeating: 0, count: dimension)
                    var denominator = 0.0
                    let frameLimit = min(gamma.count, trainingEmbeddings.count)

                    for frameIdx in 0..<frameLimit {
                        let weight = gamma[frameIdx][speakerIdx]
                        guard weight > 0 else { continue }
                        denominator += weight
                        let embedding = trainingEmbeddings[frameIdx]
                        precondition(
                            embedding.count == dimension,
                            "Jagged training embeddings are not supported"
                        )
                        embedding.withUnsafeBufferPointer { sourcePointer in
                            numerator.withUnsafeMutableBufferPointer { destinationPointer in
                                guard
                                    let sourceBase = sourcePointer.baseAddress,
                                    let destinationBase = destinationPointer.baseAddress
                                else { return }
                                cblas_daxpy(
                                    Int32(dimension),
                                    weight,
                                    sourceBase,
                                    1,
                                    destinationBase,
                                    1
                                )
                            }
                        }
                    }

                    if denominator > 0 {
                        centroids.append(numerator.map { $0 / denominator })
                    } else {
                        centroids.append([Double](repeating: 0, count: dimension))
                    }
                }

                return (centroids, mapping)
            }
        }

        return computeCentroidsFromClusters(
            embeddings: trainingEmbeddings,
            clusters: initialClusters
        )
    }

    private func computeCentroidsFromClusters(
        embeddings: [[Double]],
        clusters: [Int]
    ) -> (centroids: [[Double]], mapping: [Int: Int]) {
        guard !embeddings.isEmpty, embeddings.count == clusters.count else {
            return ([], [:])
        }

        var grouped: [Int: (sum: [Double], count: Int)] = [:]
        for (embedding, cluster) in zip(embeddings, clusters) {
            if grouped[cluster] == nil {
                grouped[cluster] = (sum: [Double](repeating: 0, count: embedding.count), count: 0)
            }
            precondition(
                embedding.count == grouped[cluster]!.sum.count,
                "Jagged training embeddings are not supported"
            )
            var entry = grouped[cluster]!
            embedding.withUnsafeBufferPointer { sourcePointer in
                entry.sum.withUnsafeMutableBufferPointer { destinationPointer in
                    guard
                        let sourceBase = sourcePointer.baseAddress,
                        let destinationBase = destinationPointer.baseAddress
                    else { return }
                    cblas_daxpy(
                        Int32(embedding.count),
                        1.0,
                        sourceBase,
                        1,
                        destinationBase,
                        1
                    )
                }
            }
            entry.count += 1
            grouped[cluster] = entry
        }

        let sortedKeys = grouped.keys.sorted()
        var centroids: [[Double]] = []
        var mapping: [Int: Int] = [:]

        for (newIndex, key) in sortedKeys.enumerated() {
            mapping[key] = newIndex
            let entry = grouped[key]!
            if entry.count > 0 {
                centroids.append(entry.sum.map { $0 / Double(entry.count) })
            } else {
                centroids.append(entry.sum)
            }
        }

        return (centroids, mapping)
    }

    private func computeFallbackCentroids(from embeddings: [[Double]]) -> [[Double]] {
        guard let first = embeddings.first else { return [] }
        var accumulator = [Double](repeating: 0, count: first.count)
        for vector in embeddings {
            precondition(
                vector.count == first.count,
                "Jagged training embeddings are not supported"
            )
            vector.withUnsafeBufferPointer { sourcePointer in
                accumulator.withUnsafeMutableBufferPointer { destinationPointer in
                    guard
                        let sourceBase = sourcePointer.baseAddress,
                        let destinationBase = destinationPointer.baseAddress
                    else { return }
                    cblas_daxpy(
                        Int32(first.count),
                        1.0,
                        sourceBase,
                        1,
                        destinationBase,
                        1
                    )
                }
            }
        }
        var scale = 1.0 / Double(embeddings.count)
        accumulator.withUnsafeMutableBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            vDSP_vsmulD(
                baseAddress,
                1,
                &scale,
                baseAddress,
                1,
                vDSP_Length(first.count)
            )
        }
        return [accumulator]
    }

    private func assignEmbeddings(
        embeddingFeatures: [[Double]],
        centroids: [[Double]]
    ) -> [Int] {
        guard !embeddingFeatures.isEmpty else { return [] }
        guard !centroids.isEmpty else {
            return Array(repeating: 0, count: embeddingFeatures.count)
        }

        let normalizedCentroids = centroids.map(normalize)
        return embeddingFeatures.map { embedding in
            let normalizedEmbedding = normalize(embedding)
            var bestIndex = 0
            var bestScore = -Double.infinity
            for (index, centroid) in normalizedCentroids.enumerated() {
                let score = dot(normalizedEmbedding, centroid)
                if score > bestScore {
                    bestScore = score
                    bestIndex = index
                }
            }
            return bestIndex
        }
    }

    private func normalize(_ vector: [Double]) -> [Double] {
        guard !vector.isEmpty else { return vector }
        var sumSquares = 0.0
        vector.withUnsafeBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            vDSP_dotprD(
                baseAddress,
                1,
                baseAddress,
                1,
                &sumSquares,
                vDSP_Length(vector.count)
            )
        }
        if sumSquares <= 0 {
            return vector
        }
        var scale = 1.0 / sqrt(sumSquares)
        var normalized = [Double](repeating: 0, count: vector.count)
        vector.withUnsafeBufferPointer { sourcePointer in
            normalized.withUnsafeMutableBufferPointer { destinationPointer in
                guard
                    let sourceBase = sourcePointer.baseAddress,
                    let destinationBase = destinationPointer.baseAddress
                else { return }
                vDSP_vsmulD(
                    sourceBase,
                    1,
                    &scale,
                    destinationBase,
                    1,
                    vDSP_Length(vector.count)
                )
            }
        }
        return normalized
    }

    private func dot(_ lhs: [Double], _ rhs: [Double]) -> Double {
        guard lhs.count == rhs.count else { return 0 }
        if lhs.isEmpty { return 0 }
        var result = 0.0
        lhs.withUnsafeBufferPointer { lhsPointer in
            rhs.withUnsafeBufferPointer { rhsPointer in
                guard
                    let lhsBase = lhsPointer.baseAddress,
                    let rhsBase = rhsPointer.baseAddress
                else { return }
                vDSP_dotprD(
                    lhsBase,
                    1,
                    rhsBase,
                    1,
                    &result,
                    vDSP_Length(lhs.count)
                )
            }
        }
        return result
    }

    private func buildChunkAssignments(
        segmentation: SegmentationOutput,
        timedEmbeddings: [TimedEmbedding],
        assignments: [Int],
        clusterCount: Int
    ) -> [[Int]] {
        var matrix = Array(
            repeating: Array(repeating: -2, count: segmentation.numSpeakers),
            count: segmentation.numChunks
        )

        for (embedding, cluster) in zip(timedEmbeddings, assignments) {
            guard
                embedding.chunkIndex >= 0,
                embedding.chunkIndex < matrix.count,
                embedding.speakerIndex >= 0,
                embedding.speakerIndex < matrix[embedding.chunkIndex].count,
                cluster >= 0,
                cluster < clusterCount
            else {
                continue
            }
            matrix[embedding.chunkIndex][embedding.speakerIndex] = cluster
        }

        return matrix
    }

    private func exportEmbeddings(
        embeddings: [TimedEmbedding],
        assignments: [Int],
        path: String
    ) throws {
        struct ExportPayload: Codable {
            let chunkIndex: Int
            let speakerIndex: Int
            let startFrame: Int
            let endFrame: Int
            let startTime: Double
            let endTime: Double
            let embedding256: [Float]
            let rho128: [Double]
            let cluster: Int
        }

        var payload: [ExportPayload] = []
        payload.reserveCapacity(embeddings.count)
        for (index, embedding) in embeddings.enumerated() {
            let cluster =
                assignments.indices.contains(index)
                ? assignments[index] : -1
            payload.append(
                ExportPayload(
                    chunkIndex: embedding.chunkIndex,
                    speakerIndex: embedding.speakerIndex,
                    startFrame: embedding.startFrame,
                    endFrame: embedding.endFrame,
                    startTime: embedding.startTime,
                    endTime: embedding.endTime,
                    embedding256: embedding.embedding256,
                    rho128: embedding.rho128,
                    cluster: cluster
                )
            )
        }

        let data = try JSONEncoder().encode(payload)
        let url = URL(fileURLWithPath: path)
        try data.write(to: url)
        logger.info("Exported \(payload.count) embeddings to \(path)")
    }
}
