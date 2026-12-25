import Foundation
import Darwin

do {
    try RenderProbeCLI.run(arguments: CommandLine.arguments)
} catch let error as RenderProbeError {
    FileHandle.standardError.write(Data("render-probe: \(error.description)\n".utf8))
    exit(1)
} catch {
    FileHandle.standardError.write(Data("render-probe: \(error.localizedDescription)\n".utf8))
    exit(1)
}
