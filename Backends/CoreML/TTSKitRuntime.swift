import Foundation
import TTSKit

// MARK: - Request-seeded TTSKit

/// `TTSKit` subclass that makes `Request.seed` authoritative per request.
///
/// Why this exists: upstream `TTSKit` stores the seed in an immutable `public let seed`
/// captured from `TTSKitConfig.seed` at init, and `createTask()` derives the sampler seed as
/// `seed ^ taskCounter` with a private counter. That means a seed supplied through config
/// cannot change between requests, and the first request would already be offset by the
/// task counter. Every generation task is created through the `open` `createTask()` hook,
/// so overriding it lets the adapter pass the exact `Request.seed` to
/// `GreedyTokenSampler(seed:)` for every task created during one request (primary task,
/// prompt-cache task and any chunk tasks), with no XOR offset.
///
/// The backend serialises `generate` calls and sets the seed immediately before calling
/// `TTSKit.generate`, then clears it afterwards. `GreedyTokenSampler(seed:)` drives both
/// codec-0 sampling and multi-code-head sampling (and the in-graph Gumbel noise used by the
/// fused multi-code decoder), so the seed covers every random draw in a request.
final class RequestSeededTTSKit: TTSKit, @unchecked Sendable {
    private let seedLock = NSLock()
    private var requestSeed: UInt64?

    func setRequestSeed(_ seed: UInt64?) {
        seedLock.lock()
        requestSeed = seed
        seedLock.unlock()
    }

    var currentRequestSeed: UInt64? {
        seedLock.lock()
        defer { seedLock.unlock() }
        return requestSeed
    }

    /// Mirrors `TTSKit.createTask(progress:)` exactly, except that the sampler is seeded
    /// with the current request seed instead of `config.seed ^ taskCounter`.
    override func createTask(progress: Progress? = nil) throws -> any SpeechGenerating {
        guard let tokenizer else {
            throw TTSError.tokenizerUnavailable(
                "Tokenizer is not loaded. Call loadModels() before generating speech.")
        }
        let seed = currentRequestSeed
        return try setupGenerateTask(
            currentTimings: currentTimings,
            progress: progress ?? Progress(),
            tokenizer: tokenizer,
            sampler: GreedyTokenSampler(seed: seed)
        )
    }
}

// MARK: - Async mutex

/// Minimal FIFO async mutex. `SpeechBackend` is called serially by `Benchmark.execute`, but
/// the seed/prompt-cache state on `RequestSeededTTSKit` is mutated per request, so the
/// backend explicitly serialises `generate` calls rather than relying on the caller.
final class AsyncMutex: @unchecked Sendable {
    private let lock = NSLock()
    private var isLocked = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func withLock<T>(_ body: () async throws -> T) async throws -> T {
        try await acquire()
        do {
            let result = try await body()
            release()
            return result
        } catch {
            release()
            throw error
        }
    }

    private func acquire() async throws {
        if Task.isCancelled { throw CancellationError() }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            lock.lock()
            if !isLocked {
                isLocked = true
                lock.unlock()
                continuation.resume()
            } else {
                waiters.append(continuation)
                lock.unlock()
            }
        }
        // A cancelled waiter is resumed by `release()`; hand the lock back and report cancellation.
        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func release() {
        lock.lock()
        if waiters.isEmpty {
            isLocked = false
            lock.unlock()
        } else {
            let next = waiters.removeFirst()
            lock.unlock()
            next.resume()
        }
    }
}
