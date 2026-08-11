import FluidAudio
import XCTest

/// Compiles as an ordinary package consumer rather than through `@testable`.
/// These closures guard the public staged API Friend needs between preparation
/// and clustering without requiring model inference in this unit test.
@available(macOS 14.0, iOS 17.0, *)
final class FriendStagedDiarizationAPITests: XCTestCase {
    func testPreparedEmbeddingsAndSpeakerOverrideArePublic() {
        let embeddingsAccessor: (PreparedDiarization) -> [TimedEmbedding] = {
            $0.timedEmbeddings
        }
        let clusterWithOverride: (OfflineDiarizerManager, PreparedDiarization, Int?) throws -> DiarizationResult =
            { manager, prepared, speakerCount in
                try manager.cluster(prepared, numSpeakers: speakerCount)
            }

        _ = embeddingsAccessor
        _ = clusterWithOverride
    }
}
