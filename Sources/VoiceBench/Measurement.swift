import Foundation
import CryptoKit

/// Pure measurement functions. No backend, filesystem, or clock access so they can be tested
/// with hand-computed samples and chunk arrival timelines.
public enum SpeechMeasurement {
    /// Onset threshold from the benchmark protocol: 10 ms RMS windows, three consecutive
    /// windows above -50 dBFS; the onset sample is the start of the first window.
    public static let windowSeconds: Double = 0.010
    public static let thresholdDBFS: Double = -50.0
    public static let consecutiveWindows: Int = 3
    public static let bufferSeconds: Double = 0.200

    public static func onsetSampleIndex(samples: [Float], sampleRate: Int) -> Int? {
        guard sampleRate > 0 else { return nil }
        let windowLength = Int((Double(sampleRate) * windowSeconds).rounded())
        guard windowLength > 0, samples.count >= windowLength * consecutiveWindows else { return nil }
        let threshold = pow(10.0, thresholdDBFS / 20.0)
        var run = 0
        var firstWindowOfRun = 0
        let windowCount = samples.count / windowLength
        for w in 0..<windowCount {
            var sum = 0.0
            let start = w * windowLength
            for i in start..<(start + windowLength) {
                let v = Double(samples[i])
                sum += v * v
            }
            let rms = sqrt(sum / Double(windowLength))
            if rms > threshold {
                if run == 0 { firstWindowOfRun = w }
                run += 1
                if run >= consecutiveWindows {
                    return firstWindowOfRun * windowLength
                }
            } else {
                run = 0
            }
        }
        return nil
    }

    public static func firstNonEmptyChunkMs(chunks: [ChunkEvent]) -> Double? {
        chunks.first(where: { $0.samples > 0 })?.arrivalMs
    }

    public static func firstSpeechBlockMs(chunks: [ChunkEvent], onsetIndex: Int) -> Double? {
        let sorted = chunks.sorted { $0.arrivalMs < $1.arrivalMs }
        for c in sorted where c.cumulativeSamples > onsetIndex {
            return c.arrivalMs
        }
        return nil
    }

    /// Arrival time of the chunk after which at least `bufferSeconds` of samples from the
    /// speech onset are available. Leading silence does not count toward the buffer.
    public static func bufferReadyMs(chunks: [ChunkEvent], onsetIndex: Int, sampleRate: Int) -> Double? {
        guard sampleRate > 0 else { return nil }
        let needed = Int((Double(sampleRate) * bufferSeconds).rounded())
        let target = onsetIndex + needed
        let sorted = chunks.sorted { $0.arrivalMs < $1.arrivalMs }
        for c in sorted where c.cumulativeSamples >= target {
            return c.arrivalMs
        }
        return nil
    }

    /// Simulate playing from the speech onset at 1x using the real chunk arrival timeline.
    /// Playback starts at bufferReadyMs with at least 200 ms of audio buffered. Every time
    /// the buffer empties before the next chunk arrives counts as one underrun; playback then
    /// resumes when more audio arrives. Returns nil when the model is not a streaming case.
    public static func simulateUnderruns(chunks: [ChunkEvent], onsetIndex: Int, totalSamples: Int,
                                         sampleRate: Int, bufferReadyMs: Double) -> Int? {
        guard sampleRate > 0, totalSamples > onsetIndex else { return nil }
        let events = chunks.sorted { $0.arrivalMs < $1.arrivalMs }
        guard !events.isEmpty else { return nil }
        let sr = Double(sampleRate)
        var underruns = 0
        // Available samples after onset delivered up to and including time t.
        func cumulativeAt(_ t: Double) -> Int {
            var cum = 0
            for e in events where e.arrivalMs <= t + 1e-9 {
                cum = max(cum, e.cumulativeSamples)
            }
            return cum
        }
        let totalAfter = totalSamples - onsetIndex
        var available = max(0, cumulativeAt(bufferReadyMs) - onsetIndex)
        var played = 0
        var t = bufferReadyMs
        for e in events where e.arrivalMs > bufferReadyMs + 1e-9 {
            let te = e.arrivalMs
            let capacity = (te - t) / 1000.0 * sr
            if Double(played) + capacity >= Double(available) - 1e-9 {
                // Playback consumes everything currently available before the arrival.
                let consumedDurationMs = Double(available - played) / sr * 1000.0
                let emptyAt = t + consumedDurationMs
                if te > emptyAt + 1e-6 {
                    // The buffer was empty for a positive amount of time.
                    underruns += 1
                }
                played = available
                t = te
                available = max(available, e.cumulativeSamples - onsetIndex)
            } else {
                played += Int(capacity)
                t = te
                available = max(available, e.cumulativeSamples - onsetIndex)
            }
            if played >= totalAfter { break }
        }
        return underruns
    }

    public static func analyze(samples: [Float], chunks: [ChunkEvent], totalMs: Double,
                               streamRequested: Bool) -> MeasurementResult {
        let nonEmpty = chunks.filter { $0.samples > 0 }
        var notes: [String] = []
        guard !samples.isEmpty else {
            return MeasurementResult(status: "empty", samples: 0, sampleRate: 0, channels: 1,
                                     totalMs: totalMs, rtf: nil, chunkCount: nonEmpty.count,
                                     notes: ["no samples emitted"])
        }
        let rates = Set(nonEmpty.map { $0.sampleRate })
        guard rates.count == 1, let sr = rates.first, sr > 0 else {
            return MeasurementResult(status: "invalid_sample_rate", samples: samples.count,
                                     sampleRate: nonEmpty.first?.sampleRate ?? 0, channels: 1,
                                     totalMs: totalMs, rtf: nil, chunkCount: nonEmpty.count,
                                     notes: ["sample rates changed or invalid: \(rates.sorted())"])
        }
        let durationSeconds = Double(samples.count) / Double(sr)
        let rtf = durationSeconds > 0 ? (totalMs / 1000.0) / durationSeconds : nil
        let firstChunk = firstNonEmptyChunkMs(chunks: nonEmpty)
        guard let onset = onsetSampleIndex(samples: samples, sampleRate: sr) else {
            return MeasurementResult(status: "no_onset", firstChunkMs: firstChunk,
                                     samples: samples.count, sampleRate: sr, channels: 1,
                                     totalMs: totalMs, rtf: rtf, chunkCount: nonEmpty.count,
                                     notes: ["no 3x10ms window above -50 dBFS found; needs human review"])
        }
        let onsetMs = Double(onset) / Double(sr) * 1000.0
        let firstSpeech = firstSpeechBlockMs(chunks: nonEmpty, onsetIndex: onset)
        let ready = bufferReadyMs(chunks: nonEmpty, onsetIndex: onset, sampleRate: sr)
        let streamingApplicable = streamRequested && nonEmpty.count > 1
        var underruns: Int?
        if streamingApplicable, let readyMs = ready {
            underruns = simulateUnderruns(chunks: nonEmpty, onsetIndex: onset, totalSamples: samples.count,
                                         sampleRate: sr, bufferReadyMs: readyMs)
        } else if streamRequested && nonEmpty.count > 1 && ready == nil {
            notes.append("buffer never reached 200 ms after onset")
        }
        if streamingApplicable && ready != nil && underruns == nil {
            notes.append("underrun simulation unavailable")
        }
        return MeasurementResult(status: "ok", firstChunkMs: firstChunk, firstSpeechBlockMs: firstSpeech,
                                 speechOnsetMs: onsetMs, leadingSilenceMs: onsetMs,
                                 bufferReadyMs: ready, samples: samples.count, sampleRate: sr,
                                 channels: 1, totalMs: totalMs, rtf: rtf, streamingApplicable: streamingApplicable,
                                 underruns: underruns, chunkCount: nonEmpty.count, notes: notes)
    }
}

public enum StableSeed {
    public static func digest(_ text: String) -> UInt64 {
        // CryptoKit is available on macOS 14+ / iOS 17+.
        let hash = SHA256.hash(data: Data(text.utf8))
        var value: UInt64 = 0
        for byte in hash.prefix(8) {
            value = (value << 8) | UInt64(byte)
        }
        return value
    }

    public static func derive(sampleID: String, round: Int, seedGroup: String, explicit: UInt64?) -> UInt64 {
        switch seedGroup {
        case "variable":
            return digest("var-v1|\(round)|\(sampleID)")
        case "explicit":
            return explicit ?? digest("corpus-v1|\(sampleID)")
        default:
            return digest("corpus-v1|\(sampleID)")
        }
    }
}
