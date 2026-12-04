import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Tokenizers
import XCTest
@testable import SwiftLM

final class Inkling2LoadingTests: XCTestCase {
    func testTextFactoryRecognizesLoopCheckpoint() async {
        let registered = await LLMTypeRegistry.shared.contains("inkling2_loop")
        XCTAssertTrue(registered)
    }

    func testCheckpointToolTemplateRendersHistory() async throws {
        guard let path = ProcessInfo.processInfo.environment["SWIFTLM_INKLING2_CHECKPOINT"] else {
            throw XCTSkip("Set SWIFTLM_INKLING2_CHECKPOINT to the local oQ model directory.")
        }
        let tokenizer = try await TransformersTokenizerLoader().load(
            from: URL(fileURLWithPath: path, isDirectory: true))
        let call = ToolCall(function: .init(name: "multiply", arguments: ["a": .int(23)]), id: "call_1")
        let messages = DefaultMessageGenerator().generate(messages: [
            .user("Multiply."), .assistant("", toolCalls: [call]), .tool("391", id: "call_1"),
        ])
        let tools: [[String: any Sendable]] = [
            ["type": "function", "function": ["name": "multiply"]],
        ]
        let ids = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: ["reasoning_effort": "none"])
        let text = tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
        XCTAssertTrue(text.contains("tool_declare<|content_xml|>"))
        XCTAssertTrue(text.contains("<|message_model|>multiply<|content_invoke_tool_json|>"))
        XCTAssertTrue(text.contains("<|message_tool|>multiply<|content_text|>391"))
        XCTAssertTrue(text.contains("Thinking effort level: 0<|end_message|>"))

        let generated = [
            "<|message_model|><|content_thinking|>private<|end_message|>",
            "<|message_model|><|message_model|><|content_text|>answer<|end_message|>",
            #"<|message_model|>other<|content_invoke_tool_json|>{"name":"other","args":{}}<|end_message|>"#,
            #"<|message_model|>multiply<|content_invoke_tool_json|>{"name":"multiply","args":{"a":23,"b":17}}<|end_message|>"#,
            "<|content_model_end_sampling|>",
        ].joined()
        var handler = TextToolTokenLoopHandler(
            tokenizer: tokenizer, format: .inkling, tools: tools)
        var visible = ""
        var reasoning = ""
        var calls: [ToolCall] = []
        var rejected: [RejectedToolCall.Reason] = []
        func record(_ event: Generation) -> Bool {
            switch event {
            case .chunk(let text, _): visible += text
            case .reasoning(let text): reasoning += text
            case .toolCall(let call): calls.append(call)
            case .rejectedToolCall(let call): rejected.append(call.reason)
            case .info: break
            }
            return true
        }
        var stopped = false
        for token in tokenizer.encode(text: generated, addSpecialTokens: false) {
            if case .stop = handler.onToken(token, logProbabilities: nil, emit: record) {
                stopped = true
                break
            }
        }
        _ = handler.onGenerationEnd(emit: record)
        XCTAssertTrue(stopped)
        XCTAssertEqual(visible, "answer")
        XCTAssertEqual(reasoning, "private")
        XCTAssertEqual(calls.map(\.function.name), ["multiply"])
        XCTAssertEqual(calls.first?.function.arguments, ["a": .int(23), "b": .int(17)])
        XCTAssertEqual(rejected, [.undeclaredTool])
    }

    func testConvertedCheckpointPrefillAndDecode() async throws {
        guard let path = ProcessInfo.processInfo.environment["SWIFTLM_INKLING2_CHECKPOINT"] else {
            throw XCTSkip("Set SWIFTLM_INKLING2_CHECKPOINT to the local oQ model directory.")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: config)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: config, modelType: base.modelType)
        try await loadWeights(
            modelDirectory: directory, model: model,
            perLayerQuantization: base.perLayerQuantization)

        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let rendered = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "What is 2 + 2?"]],
            tools: nil, additionalContext: ["reasoning_effort": "none"])
        let prompt = Array(rendered.prefix(2))
        let contextSize = 81_920
        let cache = try model.newCache(parameters: GenerateParameters(maxKVSize: contextSize))
        XCTAssertEqual(prompt.count, 2)
        XCTAssertTrue(cache.contains { $0.maxSize == contextSize })
        let logits = model(MLXArray(prompt).reshaped(1, -1), cache: cache)
        let token = argMax(logits[0, -1, 0...]).item(Int.self)
        let decoded = model(MLXArray([token]).reshaped(1, 1), cache: cache)
        XCTAssertTrue(decoded[0, 0, token].item(Float.self).isFinite)
        let attentionCaches = cache.filter { $0 is KVCacheSimple || $0 is RotatingKVCache }
        XCTAssertEqual(attentionCaches.count, cache.count / 2)
        XCTAssertTrue(attentionCaches.allSatisfy { $0.offset == prompt.count + 1 })
    }

}
