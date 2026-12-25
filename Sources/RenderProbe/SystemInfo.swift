import Foundation
import Metal
import Darwin

// MARK: - JSON value helpers

/// ISO-8601 timestamp in UTC with millisecond precision.
func iso8601String(_ date: Date = Date()) -> String {
    let formatter = ISO8601DateFormatter()
    formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    formatter.timeZone = TimeZone(secondsFromGMT: 0)
    return formatter.string(from: date)
}

enum Sysctl {
    static func string(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(cString: buffer)
    }

    static func uint64(_ name: String) -> UInt64? {
        var value: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return value
    }

    static func int(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
    }
}

// MARK: - Build / system / device metadata

struct BuildInfo: Codable {
    var product: String
    var version: String
    var sceneVersion: String
    var buildConfiguration: String
    var executablePath: String
    var executableModifiedAt: String
    var shaderSourceSha256: String
}

struct DeviceInfo: Codable {
    var name: String
    var registryId: UInt64
    var recommendedMaxWorkingSetSizeBytes: UInt64
    var hasUnifiedMemory: Bool
    var maxBufferLengthBytes: UInt64
}

struct SystemInfo: Codable {
    var osVersion: String
    var osBuild: String
    var hostModel: String
    var cpuBrand: String
    var physicalMemoryBytes: UInt64
    var logicalCpuCount: Int
    var activeCpuCount: Int?
    var architecture: String
    var hostName: String
    var timeZone: String
    var machTimebaseNumer: UInt32
    var machTimebaseDenom: UInt32
    var swiftVersion: String?
    var swiftTarget: String?
    var loadAverage: [Double]
    var capturedAt: String
}

enum SystemFacts {
    static func buildInfo(shaderSourceSha256: String) -> BuildInfo {
        #if DEBUG
        let configuration = "debug"
        #else
        let configuration = "release"
        #endif
        let executable = Bundle.main.executablePath ?? CommandLine.arguments.first ?? "render-probe"
        let resolved = URL(fileURLWithPath: executable).resolvingSymlinksInPath().path
        var modified = "unknown"
        if let attrs = try? FileManager.default.attributesOfItem(atPath: resolved),
           let date = attrs[.modificationDate] as? Date {
            modified = iso8601String(date)
        }
        return BuildInfo(
            product: "render-probe",
            version: RenderProbeVersion.version,
            sceneVersion: RenderProbeVersion.sceneVersion,
            buildConfiguration: configuration,
            executablePath: resolved,
            executableModifiedAt: modified,
            shaderSourceSha256: shaderSourceSha256
        )
    }

    static func deviceInfo(_ device: MTLDevice) -> DeviceInfo {
        DeviceInfo(
            name: device.name,
            registryId: device.registryID,
            recommendedMaxWorkingSetSizeBytes: UInt64(device.recommendedMaxWorkingSetSize),
            hasUnifiedMemory: device.hasUnifiedMemory,
            maxBufferLengthBytes: UInt64(device.maxBufferLength)
        )
    }

    static func systemInfo() -> SystemInfo {
        let processInfo = ProcessInfo.processInfo
        let osBuild = Sysctl.string("kern.osversion") ?? "unknown"
        let osProduct = Sysctl.string("kern.osproductversion")
        let osVersion: String
        if let product = osProduct {
            osVersion = "macOS \(product) (build \(osBuild))"
        } else {
            osVersion = processInfo.operatingSystemVersionString
        }
        let cpu = Sysctl.string("machdep.cpu.brand_string") ?? "unknown"
        let model = Sysctl.string("hw.model") ?? "unknown"
        let memory = Sysctl.uint64("hw.memsize") ?? processInfo.physicalMemory
        let active = Sysctl.int("hw.activecpu")

        var loads = [Double](repeating: 0.0, count: 3)
        let loadCount = getloadavg(&loads, 3)
        let loadAverage = loadCount > 0 ? Array(loads.prefix(Int(loadCount))) : []

        let (swiftVersion, swiftTarget) = swiftVersionInfo()
        return SystemInfo(
            osVersion: osVersion,
            osBuild: osBuild,
            hostModel: model,
            cpuBrand: cpu,
            physicalMemoryBytes: memory,
            logicalCpuCount: processInfo.processorCount,
            activeCpuCount: active,
            architecture: architectureName(),
            hostName: processInfo.hostName,
            timeZone: TimeZone.current.identifier,
            machTimebaseNumer: MachClock.timebase.numer,
            machTimebaseDenom: MachClock.timebase.denom,
            swiftVersion: swiftVersion,
            swiftTarget: swiftTarget,
            loadAverage: loadAverage,
            capturedAt: iso8601String()
        )
    }

    private static func architectureName() -> String {
        #if arch(arm64)
        return "arm64"
        #elseif arch(x86_64)
        return "x86_64"
        #else
        return "unknown"
        #endif
    }

    /// Records the compiler used to build this binary. Best effort: the probe
    /// works even if `swift` is not on PATH.
    private static func swiftVersionInfo() -> (String?, String?) {
        guard FileManager.default.isExecutableFile(atPath: "/usr/bin/swift") else { return (nil, nil) }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/swift")
        process.arguments = ["--version"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do {
            try process.run()
        } catch {
            return (nil, nil)
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let output = String(decoding: data, as: UTF8.self)
        var version: String?
        var target: String?
        for line in output.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            if version == nil {
                version = trimmed
            } else if trimmed.lowercased().hasPrefix("target:") {
                target = trimmed
            }
        }
        return (version, target)
    }
}

/// Gathers process memory counters without touching system settings.
enum ProcessMemory {
    struct Snapshot {
        var residentBytes: UInt64
        var physicalFootprintBytes: UInt64
    }

    static func snapshot() -> Snapshot {
        var vmInfo = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &vmInfo) { pointer -> kern_return_t in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rebound, &count)
            }
        }
        if result == KERN_SUCCESS {
            return Snapshot(
                residentBytes: UInt64(vmInfo.resident_size),
                physicalFootprintBytes: UInt64(vmInfo.phys_footprint)
            )
        }
        return Snapshot(residentBytes: 0, physicalFootprintBytes: 0)
    }
}
