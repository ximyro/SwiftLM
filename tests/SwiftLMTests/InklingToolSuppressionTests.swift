import MLX
import MLXLMCommon
import Metal
import XCTest
@testable import SwiftLM

final class InklingToolSuppressionTests: XCTestCase {
    func testOnlyToolFreeInklingSelectsTheToolFrameToken() {
        let tokenID = { (marker: String) -> Int? in
            XCTAssertEqual(marker, "<|content_invoke_tool_json|>")
            return 1
        }
        XCTAssertNil(inklingToolTokenToSuppress(.inkling, toolsAreOffered: true, tokenID: tokenID))
        XCTAssertNil(inklingToolTokenToSuppress(.gemma4, toolsAreOffered: false, tokenID: tokenID))
        XCTAssertNil(inklingToolTokenToSuppress(.inkling, toolsAreOffered: false, tokenID: { _ in nil }))
        XCTAssertEqual(inklingToolTokenToSuppress(.inkling, toolsAreOffered: false, tokenID: tokenID), 1)
    }

    func testToolFrameTokenLogitIsMasked() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device unavailable")
        let token = try XCTUnwrap(
            inklingToolTokenToSuppress(.inkling, toolsAreOffered: false, tokenID: { _ in 1 }))
        let processor = try XCTUnwrap(SuppressTokensProcessor(tokenIds: [token]))
        let logits = processor.process(logits: MLXArray([Float(2), 10, 3]).reshaped(1, 3))
        XCTAssertEqual(logits.asArray(Float.self), [2, -.infinity, 3])
    }
}
