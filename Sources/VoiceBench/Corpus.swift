import Foundation

public enum CorpusError: Error, LocalizedError {
    case message(String)
    public var errorDescription: String? {
        switch self {
        case .message(let m): return m
        }
    }
}

public struct Corpus {
    public let file: CorpusFile

    public init(file: CorpusFile) {
        self.file = file
    }

    public static func load(path: String) throws -> Corpus {
        let url = URL(fileURLWithPath: path)
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw CorpusError.message("cannot read corpus at \(path): \(error)")
        }
        let file: CorpusFile
        do {
            file = try JSONDecoder().decode(CorpusFile.self, from: data)
        } catch {
            throw CorpusError.message("cannot decode corpus at \(path): \(error)")
        }
        try validate(file)
        return Corpus(file: file)
    }

    private static let requiredIDs: [String] = [
        "Z1", "Z2", "Z3", "Z4", "Z5",
        "E1", "E2", "E3", "E4", "E5",
        "C1", "C2", "C3", "C4", "C5",
        "A1", "A2", "A3", "A4", "A5"
    ]

    public static func validate(_ file: CorpusFile) throws {
        if file.version.isEmpty {
            throw CorpusError.message("corpus version is empty")
        }
        var seen = Set<String>()
        for e in file.entries {
            if e.id.isEmpty || e.text.isEmpty || e.lang.isEmpty || e.group.isEmpty {
                throw CorpusError.message("corpus entry has empty field: \(e.id)")
            }
            if !seen.insert(e.id).inserted {
                throw CorpusError.message("duplicate corpus id: \(e.id)")
            }
        }
        let ids = Set(file.entries.map { $0.id })
        let missing = requiredIDs.filter { !ids.contains($0) }
        if !missing.isEmpty {
            throw CorpusError.message("corpus is missing ids: \(missing.joined(separator: ","))")
        }
        let extra = ids.subtracting(requiredIDs)
        if !extra.isEmpty {
            throw CorpusError.message("corpus has unexpected ids: \(extra.sorted().joined(separator: ","))")
        }
        // The canonical corpus has exactly 20 rows in table order.
        if file.entries.count != requiredIDs.count {
            throw CorpusError.message("corpus must have 20 entries, got \(file.entries.count)")
        }
        let orders = file.entries.map { $0.order }
        if Set(orders).count != orders.count || orders.contains(where: { $0 < 1 }) {
            throw CorpusError.message("corpus order values are not unique positive integers")
        }
        for id in file.prescreen ?? [] where !ids.contains(id) {
            throw CorpusError.message("prescreen references unknown id \(id)")
        }
        for id in file.alternatingOrder ?? [] where !ids.contains(id) {
            throw CorpusError.message("alternatingOrder references unknown id \(id)")
        }
    }

    /// If ids is nil, returns entries sorted by order. Otherwise the order of `ids` is preserved
    /// so alternating rounds can be run exactly in the requested sequence.
    public func select(ids: [String]?) throws -> [CorpusEntry] {
        let sorted = file.entries.sorted { $0.order < $1.order }
        guard let ids = ids else { return sorted }
        var byID: [String: CorpusEntry] = [:]
        for e in sorted { byID[e.id] = e }
        var out: [CorpusEntry] = []
        for id in ids {
            guard let entry = byID[id] else {
                throw CorpusError.message("unknown sample id \(id)")
            }
            out.append(entry)
        }
        return out
    }
}
