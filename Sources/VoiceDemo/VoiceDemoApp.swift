import Darwin
import Foundation

// MARK: - CLI Options

struct ServerOptions {
  var host: String = "127.0.0.1"
  var port: UInt16 = 8765
  var model: String = ["kokoro-v11-zh", "kokoro-82m", "qwen3-0.6b"].first {
    findModel($0)?.isDownloaded == true
  } ?? "kokoro-82m"
  var voice: String = ""
  var streamingInterval: Double = 0.16
  var webRoot: String = "tools/web-demo"
  var warmup: Bool = false
}

func parseOptions(_ args: [String]) -> ServerOptions {
  var opts = ServerOptions()
  var i = 1
  while i < args.count {
    let arg = args[i]
    switch arg {
    case "--host":
      if i + 1 < args.count {
        opts.host = args[i + 1]
        i += 1
      }
    case "--port":
      if i + 1 < args.count, let p = UInt16(args[i + 1]) {
        opts.port = p
        i += 1
      }
    case "--model":
      if i + 1 < args.count {
        opts.model = args[i + 1]
        i += 1
      }
    case "--voice":
      if i + 1 < args.count {
        opts.voice = args[i + 1]
        i += 1
      }
    case "--streaming-interval":
      if i + 1 < args.count, let v = Double(args[i + 1]), v > 0 {
        opts.streamingInterval = v
        i += 1
      }
    case "--web-root":
      if i + 1 < args.count {
        opts.webRoot = args[i + 1]
        i += 1
      }
    case "--no-warmup":
      opts.warmup = false
    case "--help", "-h":
      print(
        """
        voice-demo — Local multi-model streaming TTS HTTP server (MLX Swift)

        USAGE
          voice-demo [--host 127.0.0.1] [--port 8765] [--model qwen3-0.6b]
                     [--voice Dylan] [--streaming-interval 0.16]
                     [--web-root tools/web-demo] [--no-warmup]
        """)
      exit(0)
    default:
      break
    }
    i += 1
  }
  return opts
}

func log(_ msg: String) {
  let data = Data("[voice-demo] \(msg)\n".utf8)
  FileHandle.standardError.write(data)
}

@main
struct VoiceDemoApp {
  static func main() async {
    signal(SIGPIPE, SIG_IGN)
    let opts = parseOptions(CommandLine.arguments)
    let webRootURL = URL(fileURLWithPath: opts.webRoot, isDirectory: true)
    let indexURL = webRootURL.appendingPathComponent("index.html")

    let coordinator = GenerationCoordinator(streamingInterval: opts.streamingInterval)
    do {
      _ = try await coordinator.loadModel(
        id: opts.model, preferredVoice: opts.voice, warmup: opts.warmup)
    } catch {
      log("failed to load initial model '\(opts.model)': \(error)")
      exit(1)
    }

    let listenFD = createListenSocket(host: opts.host, port: opts.port)
    let urlString = "http://\(opts.host):\(opts.port)"
    log("READY \(urlString)")
    print("READY \(urlString)")
    fflush(stdout)

    let acceptQueue = DispatchQueue(label: "voice-demo.accept")
    while true {
      let clientFD = await withCheckedContinuation { (cont: CheckedContinuation<Int32, Never>) in
        acceptQueue.async {
          var clientAddr = sockaddr()
          var len = socklen_t(MemoryLayout<sockaddr>.size)
          let fd = Darwin.accept(listenFD, &clientAddr, &len)
          cont.resume(returning: fd)
        }
      }
      if clientFD < 0 { continue }

      var noSigPipe: Int32 = 1
      setsockopt(
        clientFD, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

      Task.detached {
        defer { Darwin.close(clientFD) }
        guard let req = readHTTPRequest(fd: clientFD) else { return }

        switch (req.method, req.path) {
        case ("OPTIONS", _):
          let header = [
            "HTTP/1.1 204 No Content",
            "Access-Control-Allow-Origin: *",
            "Access-Control-Allow-Methods: GET, POST, OPTIONS",
            "Access-Control-Allow-Headers: Content-Type",
            "Connection: close",
            "",
            "",
          ].joined(separator: "\r\n")
          _ = writeData(fd: clientFD, Data(header.utf8))

        case ("GET", "/"), ("GET", "/index.html"):
          do {
            let html = try Data(contentsOf: indexURL)
            sendResponse(
              fd: clientFD, status: "200 OK",
              contentType: "text/html; charset=utf-8", body: html)
          } catch {
            sendResponse(
              fd: clientFD, status: "500 Internal Server Error",
              contentType: "text/plain; charset=utf-8",
              body: Data("Missing index.html at \(indexURL.path)".utf8))
          }

        case ("GET", "/api/info"):
          let activeID = await coordinator.currentModelID
          let sr = await coordinator.currentSampleRate
          sendJSON(
            fd: clientFD,
            [
              "status": "ready",
              "backend": "mlx-swift",
              "activeModel": activeID,
              "sampleRate": sr,
              "streamingInterval": opts.streamingInterval,
            ])

        case ("GET", "/api/models"):
          let activeID = await coordinator.currentModelID
          let sr = await coordinator.currentSampleRate
          sendJSON(
            fd: clientFD,
            [
              "activeModel": activeID,
              "sampleRate": sr,
              "models": modelCatalog.filter(\.isDownloaded).map { $0.toJSON() },
            ])

        case ("POST", "/api/model/load"):
          guard let json = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any],
            let modelID = json["model"] as? String
          else {
            sendJSON(
              fd: clientFD, status: "400 Bad Request", ["error": "missing JSON field 'model'"])
            return
          }
          let voice = json["voice"] as? String
          do {
            let res = try await coordinator.loadModel(
              id: modelID, preferredVoice: voice, warmup: false)
            sendJSON(
              fd: clientFD,
              [
                "status": "ready",
                "activeModel": modelID,
                "sampleRate": res.sampleRate,
                "loadMs": res.loadMs,
              ])
          } catch {
            let error = error as NSError
            let status = error.domain == "VoiceDemo" && error.code == 404
              ? "404 Not Found" : "500 Internal Server Error"
            sendJSON(fd: clientFD, status: status, ["error": error.localizedDescription])
          }

        case ("POST", "/api/tts/stream"):
          guard let json = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any],
            let rawText = json["text"] as? String
          else {
            sendJSON(
              fd: clientFD, status: "400 Bad Request", ["error": "missing JSON field 'text'"])
            return
          }
          let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
          guard !text.isEmpty else {
            sendJSON(fd: clientFD, status: "400 Bad Request", ["error": "text must not be empty"])
            return
          }
          let lang = detectLanguage(text, requested: json["lang"] as? String)
          let stream = (json["stream"] as? Bool) ?? true
          let seed: UInt64 = (json["seed"] as? NSNumber)?.uint64Value ?? 42
          let modelID = json["model"] as? String
          let voice = json["voice"] as? String
          let style = json["style"] as? String
          await coordinator.run(
            fd: clientFD,
            modelID: modelID,
            voice: voice,
            style: style,
            text: text,
            lang: lang,
            stream: stream,
            seed: seed
          )

        default:
          sendJSON(fd: clientFD, status: "404 Not Found", ["error": "not found"])
        }
      }
    }
  }
}
