import Darwin
import Foundation

public enum ProcessMemory {
  /// Resident set size in bytes (task_basic_info.resident_size).
  public static func residentBytes() -> UInt64? {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(
      MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
    let result: kern_return_t = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
        task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), intPointer, &count)
      }
    }
    return result == KERN_SUCCESS ? UInt64(info.resident_size) : nil
  }

  public static func residentMB() -> Double? {
    residentBytes().map { Double($0) / 1_048_576.0 }
  }

  public static func footprintMB() -> Double? {
    var info = task_vm_info_data_t()
    let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
    var count = mach_msg_type_number_t(capacity)
    let result = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return result == KERN_SUCCESS && info.phys_footprint > 0
      ? Double(info.phys_footprint) / 1_048_576.0 : nil
  }

  public static var thermalState: String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
  }
}

/// Periodically samples RSS while a request is running so a long single-chunk generation
/// still reports a peak. All access is lock-protected and safe from the emit callback.
public final class PeakRSSSampler: @unchecked Sendable {
  private let lock = NSLock()
  private var peakMB: Double = 0
  private var stopped = false
  private var task: Task<Void, Never>?

  public init() {}

  public func start() {
    sample()
    task = Task.detached { [weak self] in
      while !Task.isCancelled {
        try? await Task.sleep(nanoseconds: 50_000_000)
        guard let self = self else { break }
        self.sample()
        if self.isStopped { break }
      }
    }
  }

  public func sample() {
    let value = ProcessMemory.residentMB() ?? 0
    lock.lock()
    if value > peakMB { peakMB = value }
    lock.unlock()
  }

  public func stop() -> Double {
    lock.lock()
    stopped = true
    let value = peakMB
    lock.unlock()
    task?.cancel()
    task = nil
    return value
  }

  private var isStopped: Bool {
    lock.lock()
    defer { lock.unlock() }
    return stopped
  }
}
