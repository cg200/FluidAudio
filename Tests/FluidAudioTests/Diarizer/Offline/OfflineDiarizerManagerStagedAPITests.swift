import XCTest

@testable import FluidAudio

@available(macOS 14.0, *)
final class OfflineDiarizerManagerStagedAPITests: XCTestCase {
    func testProcessExcludesModelPreparationFromPostProcessing() async throws {
        var preparationFinished = false
        var clockReadCount = 0

        let (value, duration) = try await OfflineDiarizerTimingBoundary.measure(
            prepare: {
                preparationFinished = true
            },
            work: {
                "processed"
            },
            now: {
                XCTAssertTrue(preparationFinished, "Timing must begin after preparation")
                defer { clockReadCount += 1 }
                return Date(timeIntervalSinceReferenceDate: clockReadCount == 0 ? 100 : 103)
            }
        )

        XCTAssertEqual(value, "processed")
        XCTAssertEqual(duration, 3)
    }
}
