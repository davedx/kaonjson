import XCTest
import Foundation
@testable import KaonJSON

final class KaonJSONTests: XCTestCase {
    func testSyncRoundtripAndDOM() throws {
        let json = #"{"city":"Montréal","coords":[-73.5673,45.5017],"active":true,"count":42}"#
        let doc = try KJDocument(string: json)
        XCTAssertEqual(doc.root["city"]?.stringValue, "Montréal")
        XCTAssertEqual(doc.root["active"]?.boolValue, true)
        XCTAssertEqual(doc.root["count"]?.int64Value, 42)
        let coords = doc.root["coords"]?.arrayElements() ?? []
        XCTAssertEqual(coords.count, 2)
        XCTAssertEqual(coords[0].doubleValue, -73.5673, accuracy: 1e-12)
        XCTAssertEqual(coords[1].doubleValue, 45.5017, accuracy: 1e-12)

        let outData = try doc.serialize()
        let outStr = String(decoding: outData, as: UTF8.self)
        XCTAssertEqual(outStr, json)
    }

    func testStreamingWriter() throws {
        var collected = Data()
        let sw = KJStreamWriter { chunk in
            collected.append(contentsOf: chunk)
            return true
        }
        try sw.beginObject()
        try sw.key("nums")
        try sw.writeDoubleArray([1.25, -3.5, 0.0])
        try sw.key("ok")
        try sw.bool(true)
        try sw.endObject()
        try sw.flush()

        XCTAssertEqual(String(decoding: collected, as: UTF8.self), #"{"nums":[1.25,-3.5,0.0],"ok":true}"#)
    }

    func testStrictRejection() {
        XCTAssertThrowsError(try KJDocument(string: "[01]"))
        XCTAssertThrowsError(try KJDocument(string: "{\"a\":1,}"))
        XCTAssertThrowsError(try KJDocument(string: "\"unterminated"))
    }
}
