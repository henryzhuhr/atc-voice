import Foundation

public enum WAVWriter {
    /// Writes native-rate mono 16-bit PCM WAV. Use this for human listening and archival.
    public static func write(samples: [Float], sampleRate: Int, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try wavData(samples: samples, sampleRate: sampleRate).write(to: url, options: .atomic)
    }

    public static func wavData(samples: [Float], sampleRate: Int) -> Data {
        var pcm = [Int16](repeating: 0, count: samples.count)
        for (i, s) in samples.enumerated() {
            let clamped = max(-1.0, min(1.0, s))
            // Symmetric scaling avoids a full-scale positive overflow.
            pcm[i] = Int16((clamped * 32767.0).rounded())
        }
        let dataBytes = pcm.count * 2
        var data = Data(capacity: 44 + dataBytes)
        appendASCII("RIFF", to: &data)
        appendUInt32(UInt32(36 + dataBytes), to: &data)
        appendASCII("WAVE", to: &data)
        appendASCII("fmt ", to: &data)
        appendUInt32(16, to: &data)            // PCM fmt chunk size
        appendUInt16(1, to: &data)             // format = PCM
        appendUInt16(1, to: &data)             // channels = mono
        appendUInt32(UInt32(sampleRate), to: &data)
        appendUInt32(UInt32(sampleRate * 2), to: &data) // byte rate
        appendUInt16(2, to: &data)             // block align
        appendUInt16(16, to: &data)            // bits per sample
        appendASCII("data", to: &data)
        appendUInt32(UInt32(dataBytes), to: &data)
        pcm.withUnsafeBytes { raw in
            data.append(contentsOf: raw)
        }
        return data
    }

    private static func appendASCII(_ s: String, to data: inout Data) {
        data.append(contentsOf: Array(s.utf8))
    }

    private static func appendUInt16(_ v: UInt16, to data: inout Data) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendUInt32(_ v: UInt32, to data: inout Data) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
