// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "KaonJSON",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
        .tvOS(.v16),
        .watchOS(.v9)
    ],
    products: [
        .library(name: "KaonJSON", targets: ["KaonJSON"]),
        .library(name: "CKaonJson", targets: ["CKaonJson"]),
    ],
    targets: [
        .target(
            name: "CKaonJson",
            path: ".",
            exclude: [
                "benchmarks",
                "build",
                "docs",
                "swift",
                "tests",
                "third_party",
                "CMakeLists.txt",
                "README.md",
                "Package.swift"
            ],
            sources: [
                "src/core/kj_pool.c",
                "src/core/kj_number.c",
                "src/core/kj_str.c",
                "src/core/kj_read.c",
                "src/core/kj_write.c",
                "src/core/kj_stream_read.c",
                "src/core/kj_stream_write.c",
            ],
            publicHeadersPath: "include",
            cSettings: [
                .headerSearchPath("include"),
                .headerSearchPath("src/core"),
                .unsafeFlags(["-O3"])
            ]
        ),
        .target(
            name: "KaonJSON",
            dependencies: ["CKaonJson"],
            path: "swift/Sources/KaonJSON"
        ),
        .executableTarget(
            name: "KaonJSONSmoke",
            dependencies: ["KaonJSON"],
            path: "swift/Sources/KaonJSONSmoke"
        ),
        .testTarget(
            name: "KaonJSONTests",
            dependencies: ["KaonJSON"],
            path: "swift/Tests/KaonJSONTests"
        ),
    ]
)
