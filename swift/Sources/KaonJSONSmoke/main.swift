import Foundation
import KaonJSON

@main
struct SmokeRunner {
    static func assertTrue(_ cond: Bool, _ msg: String) {
        if !cond {
            fputs("SWIFT TEST FAIL: \(msg)\n", stderr)
            exit(1)
        }
    }

    static func main() throws {
        print("Swift KaonJSON | arch=\(KaonJSONInfo.architecture) | P-cores=\(KaonJSONInfo.performanceCoreCount)")

        // 1. Sync roundtrip & DOM
        let json = #"{"city":"Montréal","coords":[-73.5673,45.5017],"active":true,"count":42}"#
        let doc = try KJDocument(string: json)
        assertTrue(doc.root["city"]?.stringValue == "Montréal", "UTF-8 city")
        assertTrue(doc.root["active"]?.boolValue == true, "active bool")
        assertTrue(doc.root["count"]?.int64Value == 42, "count int64")
        let coords = doc.root["coords"]?.arrayElements() ?? []
        assertTrue(coords.count == 2 && abs(coords[0].doubleValue - (-73.5673)) < 1e-12, "coords double")
        let outStr = String(decoding: try doc.serialize(), as: UTF8.self)
        assertTrue(outStr == json, "sync roundtrip exact match")

        // 2. Streaming writer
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
        assertTrue(String(decoding: collected, as: UTF8.self) == #"{"nums":[1.25,-3.5,0.0],"ok":true}"#, "streaming writer")

        // 3. Strict RFC 8259 rejection
        for bad in ["[01]", "{\"a\":1,}", "\"unterminated"] {
            var threw = false
            do { _ = try KJDocument(string: bad) } catch { threw = true }
            assertTrue(threw, "rejected invalid JSON: \(bad)")
        }

        print("ALL SWIFT BINDING TESTS PASSED!")
    }
}
