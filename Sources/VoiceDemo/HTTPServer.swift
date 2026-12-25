import Darwin
import Foundation

// MARK: - Socket I/O Helpers

func writeAll(fd: Int32, bytes: UnsafeRawPointer, count: Int) -> Bool {
  var written = 0
  while written < count {
    let n = Darwin.write(fd, bytes.advanced(by: written), count - written)
    if n > 0 {
      written += n
    } else if n < 0 && errno == EINTR {
      continue
    } else {
      return false
    }
  }
  return true
}

func writeData(fd: Int32, _ data: Data) -> Bool {
  data.withUnsafeBytes { raw in
    guard let base = raw.baseAddress else { return true }
    return writeAll(fd: fd, bytes: base, count: raw.count)
  }
}

func writeChunk(fd: Int32, samples: [Float]) -> Bool {
  let byteCount = samples.count * MemoryLayout<Float>.stride
  guard byteCount > 0 else { return true }
  let header = Data(String(format: "%x\r\n", byteCount).utf8)
  guard writeData(fd: fd, header) else { return false }
  let ok = samples.withUnsafeBytes { raw in
    guard let base = raw.baseAddress else { return true }
    return writeAll(fd: fd, bytes: base, count: raw.count)
  }
  guard ok else { return false }
  return writeData(fd: fd, Data("\r\n".utf8))
}

func sendResponse(fd: Int32, status: String, contentType: String, body: Data) {
  let header = [
    "HTTP/1.1 \(status)",
    "Content-Type: \(contentType)",
    "Content-Length: \(body.count)",
    "Cache-Control: no-store",
    "Connection: close",
    "",
    "",
  ].joined(separator: "\r\n")
  _ = writeData(fd: fd, Data(header.utf8))
  if !body.isEmpty {
    _ = writeData(fd: fd, body)
  }
}

func sendJSON(fd: Int32, status: String = "200 OK", _ obj: [String: Any]) {
  let data =
    (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
  sendResponse(fd: fd, status: status, contentType: "application/json; charset=utf-8", body: data)
}

struct HTTPRequest {
  let method: String
  let path: String
  let body: Data
}

func readHTTPRequest(fd: Int32) -> HTTPRequest? {
  var buffer = Data()
  var temp = [UInt8](repeating: 0, count: 4096)
  let delimiter = Data("\r\n\r\n".utf8)
  var headerEnd: Range<Data.Index>? = nil

  while headerEnd == nil {
    let n = Darwin.read(fd, &temp, temp.count)
    if n <= 0 { return nil }
    buffer.append(temp, count: n)
    if buffer.count > 65536 { return nil }
    headerEnd = buffer.range(of: delimiter)
  }

  guard let sep = headerEnd,
    let headerText = String(data: buffer[..<sep.lowerBound], encoding: .utf8)
  else {
    return nil
  }
  let lines = headerText.components(separatedBy: "\r\n")
  guard let requestLine = lines.first else { return nil }
  let parts = requestLine.split(separator: " ")
  guard parts.count >= 2 else { return nil }
  let method = String(parts[0]).uppercased()
  let rawPath = String(parts[1])
  let path = rawPath.split(separator: "?", maxSplits: 1).first.map(String.init) ?? rawPath

  var contentLength = 0
  for line in lines.dropFirst() {
    let lower = line.lowercased()
    if lower.hasPrefix("content-length:") {
      let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
      contentLength = Int(val) ?? 0
    }
  }
  if contentLength > 1_048_576 { return nil }

  var body = Data(buffer[sep.upperBound...])
  while body.count < contentLength {
    let n = Darwin.read(fd, &temp, min(temp.count, contentLength - body.count))
    if n <= 0 { break }
    body.append(temp, count: n)
  }
  if body.count > contentLength {
    body = body.prefix(contentLength)
  }
  return HTTPRequest(method: method, path: path, body: body)
}

// MARK: - Server Entry

func createListenSocket(host: String, port: UInt16) -> Int32 {
  let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
  guard fd >= 0 else {
    log("socket() failed: \(errno)")
    exit(1)
  }
  var reuse: Int32 = 1
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

  var addr = sockaddr_in()
  addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
  addr.sin_family = sa_family_t(AF_INET)
  addr.sin_port = port.bigEndian
  if inet_pton(AF_INET, host, &addr.sin_addr) != 1 {
    log("invalid host IPv4 address: \(host)")
    exit(1)
  }

  let bindResult = withUnsafePointer(to: &addr) {
    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
      Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
    }
  }
  guard bindResult == 0 else {
    log("bind(\(host):\(port)) failed: \(String(cString: strerror(errno)))")
    exit(1)
  }
  guard Darwin.listen(fd, 16) == 0 else {
    log("listen() failed: \(String(cString: strerror(errno)))")
    exit(1)
  }
  return fd
}
