import Foundation
import Darwin

/// Conversions between mach absolute time ticks and wall-clock units.
///
/// On the calibration host the timebase is 125/3 (ticks are ~41.67 ns), so the
/// timebase must never be assumed to be 1/1. All conversions go through this
/// helper and the timebase is recorded in the config/summary.
enum MachClock {
    struct Timebase {
        let numer: UInt32
        let denom: UInt32
    }

    static let timebase: Timebase = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        let numer = info.numer == 0 ? 1 : info.numer
        let denom = info.denom == 0 ? 1 : info.denom
        return Timebase(numer: numer, denom: denom)
    }()

    static func now() -> UInt64 {
        mach_absolute_time()
    }

    static func ticksToMilliseconds(_ ticks: UInt64) -> Double {
        Double(ticks) * Double(timebase.numer) / Double(timebase.denom) / 1_000_000.0
    }

    static func ticksToSeconds(_ ticks: UInt64) -> Double {
        ticksToMilliseconds(ticks) / 1000.0
    }

    static func millisecondsToTicks(_ ms: Double) -> UInt64 {
        let ticks = ms * 1_000_000.0 * Double(timebase.denom) / Double(timebase.numer)
        return UInt64(max(0.0, ticks.rounded()))
    }

    /// Sleeps until an absolute mach deadline. `mach_wait_until` can be
    /// interrupted; retry until the deadline has actually passed.
    ///
    /// With a positive `spinMarginMs` the thread sleeps until shortly before
    /// the deadline and busy-spins the last fraction of a millisecond. This
    /// keeps 60 Hz frame starts close to their tick even when other CPU work is
    /// running; the margin is small (0.35 ms = ~2% of one core at 60 fps).
    static func sleepUntil(_ deadline: UInt64, spinMarginMs: Double = 0.0) {
        let margin = spinMarginMs > 0 ? min(millisecondsToTicks(spinMarginMs), deadline) : 0
        let sleepDeadline = deadline - margin
        while true {
            let current = mach_absolute_time()
            if current >= sleepDeadline { break }
            let result = mach_wait_until(sleepDeadline)
            if result != KERN_SUCCESS {
                // KERN_ABORTED (usually a signal): let the caller retry.
                usleep(100)
            }
        }
        if margin > 0 {
            while mach_absolute_time() < deadline {
                // Short busy-wait for tick precision (documented in summary/README).
            }
        }
    }
}
