import XCTest

@testable import FluidAudio

@available(macOS 14.0, *)
final class OfflineDiarizerManagerStagedAPITests: XCTestCase {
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
}
