import Foundation

public struct GroupSummary: Codable, Sendable {
    public let phase: String
    public let loadCondition: String
    public let round: Int
    public let lang: String
    public let group: String
    public let streaming: Bool
    public let total: Int
    public let ok: Int
    public let failed: Int
    public let p50TotalMs: Double?
    public let p95TotalMs: Double?
    public let maxTotalMs: Double?
    public let rtfP50: Double?
    public let rtfP95: Double?
    public let rtfMax: Double?
    public let firstSpeechBlockP95Ms: Double?
    public let underrunTotal: Int
}

public enum Summary {
    /// Nearest-rank percentile: the k-th value where k = ceil(p * n) (1-based).
    /// For n = 25 and p = 0.95 this returns the 24th smallest value, as benchmark.md specifies.
    public static func percentile(_ values: [Double], _ p: Double) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let rank = Int(ceil(p * Double(sorted.count)))
        let index = max(0, min(sorted.count - 1, rank - 1))
        return sorted[index]
    }

    private struct Key: Hashable {
        let phase: String
        let loadCondition: String
        let round: Int
        let lang: String
        let group: String
        let streaming: Bool
    }

    public static func summarize(_ records: [RunRecord]) -> [GroupSummary] {
        var buckets: [Key: [RunRecord]] = [:]
        for r in records {
            let key = Key(phase: r.phase, loadCondition: r.loadCondition, round: r.round,
                          lang: r.lang, group: r.group, streaming: r.streaming)
            buckets[key, default: []].append(r)
        }
        var out: [GroupSummary] = []
        for (key, rows) in buckets {
            let ok = rows.filter { $0.status == "ok" }
            let totals = ok.map { $0.totalMs }
            let rtfs = ok.compactMap { $0.rtf }
            let firstSpeech = ok.compactMap { $0.firstSpeechBlockMs }
            let underruns = ok.compactMap { $0.underruns }.reduce(0, +)
            out.append(GroupSummary(
                phase: key.phase, loadCondition: key.loadCondition, round: key.round,
                lang: key.lang, group: key.group, streaming: key.streaming,
                total: rows.count, ok: ok.count, failed: rows.count - ok.count,
                p50TotalMs: percentile(totals, 0.50), p95TotalMs: percentile(totals, 0.95),
                maxTotalMs: totals.max(),
                rtfP50: percentile(rtfs, 0.50), rtfP95: percentile(rtfs, 0.95), rtfMax: rtfs.max(),
                firstSpeechBlockP95Ms: percentile(firstSpeech, 0.95),
                underrunTotal: underruns))
        }
        out.sort {
            if $0.phase != $1.phase { return $0.phase < $1.phase }
            if $0.round != $1.round { return $0.round < $1.round }
            if $0.loadCondition != $1.loadCondition { return $0.loadCondition < $1.loadCondition }
            if $0.lang != $1.lang { return $0.lang < $1.lang }
            if $0.group != $1.group { return $0.group < $1.group }
            return $0.streaming && !$1.streaming
        }
        return out
    }

    private static func optionalDouble(_ s: String) -> Double? {
        s.isEmpty ? nil : Double(s)
    }

    public static func records(fromCSV url: URL) throws -> [RunRecord] {
        let rows = try CSV.read(url)
        guard let header = rows.first else { return [] }
        var index: [String: Int] = [:]
        for (i, h) in header.enumerated() { index[h] = i }
        func field(_ row: [String], _ name: String) -> String {
            guard let i = index[name], i < row.count else { return "" }
            return row[i]
        }
        var records: [RunRecord] = []
        for row in rows.dropFirst() where !row.isEmpty {
            guard let totalMs = Double(field(row, "total_ms")) else { continue }
            var r = RunRecord(
                runID: field(row, "run_id"), configID: field(row, "config_id"),
                backend: field(row, "backend"), modelID: field(row, "model_id"),
                modelRevision: field(row, "model_revision"), voice: field(row, "voice"),
                lang: field(row, "lang"), group: field(row, "group"), phase: field(row, "phase"),
                loadCondition: field(row, "load_condition"), round: Int(field(row, "round")) ?? 0,
                attempt: Int(field(row, "attempt")) ?? 1, seedGroup: field(row, "seed_group"),
                seed: UInt64(field(row, "seed")) ?? 0, sampleID: field(row, "sample_id"),
                status: field(row, "status"), streaming: field(row, "streaming") == "true",
                totalMs: totalMs, samples: Int(field(row, "samples")) ?? 0,
                sampleRate: Int(field(row, "sample_rate")) ?? 0,
                channels: Int(field(row, "channels")) ?? 1,
                rtf: optionalDouble(field(row, "rtf")), chunkCount: Int(field(row, "chunk_count")) ?? 0,
                audioPath: field(row, "audio_path"), chunksPath: field(row, "chunks_path"))
            r.firstChunkMs = optionalDouble(field(row, "first_chunk_ms"))
            r.firstSpeechBlockMs = optionalDouble(field(row, "first_speech_block_ms"))
            r.speechOnsetMs = optionalDouble(field(row, "speech_onset_ms"))
            r.leadingSilenceMs = optionalDouble(field(row, "leading_silence_ms"))
            r.bufferReadyMs = optionalDouble(field(row, "buffer_ready_ms"))
            if let u = Int(field(row, "underruns")) { r.underruns = u }
            r.rssMB = optionalDouble(field(row, "rss_mb"))
            r.peakRSSMB = optionalDouble(field(row, "peak_rss_mb"))
            let err = field(row, "error")
            r.error = err.isEmpty ? nil : err
            records.append(r)
        }
        return records
    }
}
