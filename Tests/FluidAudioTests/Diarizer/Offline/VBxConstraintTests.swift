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

    func testConstraintFallbackRepairsCollapsedOutputDeterministically() {
        let collapsed = VBxOutput(
            gamma: [[1, 0], [1, 0], [1, 0], [1, 0]],
            pi: [0.5, 0.5],
            hardClusters: [[0, 0, 0, 0]],
            centroids: [],
            numClusters: 2,
            elbos: [1.0]
        )
        let embeddings: [[Double]] = [
            [1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9],
        ]
        let constraints = SpeakerCountConstraints.resolve(
            numEmbeddings: embeddings.count,
            numSpeakers: 2,
            minSpeakers: nil,
            maxSpeakers: nil
        )

        let first = VBxClustering.enforceConstraints(
            on: collapsed,
            trainingEmbeddings: embeddings,
            constraints: constraints
        )
        let second = VBxClustering.enforceConstraints(
            on: collapsed,
            trainingEmbeddings: embeddings,
            constraints: constraints
        )

        XCTAssertTrue(first.wasAdjusted)
        XCTAssertEqual(first.originalClusterCount, 1)
        XCTAssertEqual(first.numClusters, 2)
        XCTAssertEqual(first.centroids.count, 2)
        XCTAssertEqual(Set(first.hardClusters.flatMap { $0 }), Set(0..<2))
        XCTAssertEqual(first.hardClusters, second.hardClusters)
        XCTAssertEqual(first.centroids, second.centroids)
    }

    func testConstraintFallbackKeepsExactLabelsForDegenerateEmbeddings() {
        let collapsed = VBxOutput(
            gamma: [],
            pi: [],
            hardClusters: [[0, 0, 0, 0, 0]],
            centroids: [],
            numClusters: 3,
            elbos: []
        )
        let embeddings = [[Double]](repeating: [1, 0], count: 5)
        let constraints = SpeakerCountConstraints.resolve(
            numEmbeddings: embeddings.count,
            numSpeakers: 3,
            minSpeakers: nil,
            maxSpeakers: nil
        )

        let adjusted = VBxClustering.enforceConstraints(
            on: collapsed,
            trainingEmbeddings: embeddings,
            constraints: constraints
        )

        XCTAssertEqual(adjusted.numClusters, 3)
        XCTAssertEqual(adjusted.centroids.count, 3)
        XCTAssertEqual(Set(adjusted.hardClusters.flatMap { $0 }), Set(0..<3))
    }
}
