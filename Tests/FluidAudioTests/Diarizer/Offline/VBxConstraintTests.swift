import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class VBxConstraintTests: XCTestCase {

    func testVBxOutputReportsAdjustedFlag() {
        let output = VBxOutput(
            gamma: [],
            pi: [],
            hardClusters: [],
            centroids: [],
            numClusters: 3,
            elbos: [],
            wasAdjusted: true,
            originalClusterCount: 5
        )
        XCTAssertTrue(output.wasAdjusted)
        XCTAssertEqual(output.originalClusterCount, 5)
    }

    func testVBxOutputDefaultsToNotAdjusted() {
        let output = VBxOutput(
            gamma: [],
            pi: [],
            hardClusters: [],
            centroids: [],
            numClusters: 3,
            elbos: []
        )
        XCTAssertFalse(output.wasAdjusted)
        XCTAssertNil(output.originalClusterCount)
    }

    func testVBxOutputTracksOriginalClusterCount() {
        let output = VBxOutput(
            gamma: [],
            pi: [],
            hardClusters: [],
            centroids: [],
            numClusters: 2,
            elbos: [],
            wasAdjusted: true,
            originalClusterCount: 8
        )
        XCTAssertEqual(output.numClusters, 2)
        XCTAssertEqual(output.originalClusterCount, 8)
    }

    /// Regression for Friend #950: VBx can retain two metadata clusters while
    /// assigning every embedding to one speaker. Constraints must observe the
    /// assignments that will actually feed reconstruction.
    func testConstraintCountUsesDistinctFinalHardAssignments() {
        let output = VBxOutput(
            gamma: [[1, 0], [1, 0]],
            pi: [0.5, 0.5],
            hardClusters: [[0, 0]],
            centroids: [],
            numClusters: 2,
            elbos: []
        )

        XCTAssertEqual(VBxClustering.constraintObservedClusterCount(output), 1)
    }
}
