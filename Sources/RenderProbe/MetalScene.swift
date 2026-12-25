import Foundation
import Metal
import simd
import CryptoKit

// MARK: - MSL source (compiled at runtime; no build rule needed)

enum RenderProbeShader {
    static let source: String = """
    #include <metal_stdlib>
    using namespace metal;

    struct FrameUniforms {
        float4x4 viewProjection;
        float4 params;   // x=shadeIterations, y=phase, z=renderWidth, w=renderHeight
        float4 extra;    // x=seed, y=instanceCount, z=frameIndex, w=0
    };

    struct SimParams {
        float4 params;   // x=instanceCount, y=gridWidth, z=phase, w=seed
        float4 params2;  // x=computeIterations
    };

    struct CubeInstance {
        float4 positionScale;  // xyz=center, w=height
        float4 colorPhase;     // rgb=tint, w=rotation
    };

    struct CubeVertex {
        float4 position;
        float4 normal;
    };

    struct SkyOut {
        float4 position [[position]];
    };

    struct GeoOut {
        float4 position [[position]];
        float3 normal;
        float3 color;
        float3 worldPos;
        float2 local;
    };

    static inline float hash21(float2 p) {
        p = fract(p * float2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
    }

    // ---- compute loop: deterministic per-frame instance simulation ----
    kernel void simulateInstances(device CubeInstance *instances [[buffer(0)]],
                                  constant SimParams &sim [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
        uint count = uint(sim.params.x);
        if (gid >= count) return;
        uint cols = max(uint(sim.params.y), 1u);
        uint rows = max(count / cols, 1u);
        float2 cell = float2(float(gid % cols), float(gid / cols));
        float2 centered = cell - float2(float(cols - 1) * 0.5, float(rows - 1) * 0.5);
        float2 base = centered * 1.55;
        float phase = sim.params.z;
        float seed = sim.params.w;
        float h1 = hash21(float2(float(gid) * 0.731 + 3.0, seed));
        float h2 = hash21(float2(float(gid) * 1.117 + 13.0, seed + 7.0));
        float h3 = hash21(float2(float(gid) * 0.513 + 31.0, seed + 19.0));
        float2 orbit = float2(cos(phase + h1 * 6.2831853), sin(phase + h1 * 6.2831853)) * (0.25 + 0.45 * h2);
        float2 pos = base + orbit;
        float height = 0.55 + 2.35 * h3 * h3;
        uint loops = uint(sim.params2.x);
        float acc = 0.0;
        for (uint i = 0; i < loops; ++i) {
            float t = float(i) * 0.031 + phase + h1 * 6.2831853;
            acc += sin(t + pos.x * 0.37) * cos(t * 1.13 + pos.y * 0.29);
        }
        float bob = (loops > 0) ? 0.10 * acc / float(loops) : 0.0;
        instances[gid].positionScale = float4(pos.x, height * 0.5 + bob, pos.y, height);
        instances[gid].colorPhase = float4(0.35 + 0.5 * h1, 0.35 + 0.45 * h2, 0.55 + 0.4 * h3, phase * 0.35 + h1 * 6.2831853);
    }

    // ---- render pass: full-screen procedural sky ----
    vertex SkyOut skyVertex(uint vid [[vertex_id]]) {
        float2 p = float2(float((vid << 1) & 2), float(vid & 2));
        SkyOut out;
        out.position = float4(p * 2.0 - 1.0, 1.0, 1.0);
        return out;
    }

    fragment float4 skyFragment(SkyOut in [[stage_in]], constant FrameUniforms &u [[buffer(0)]]) {
        float2 p = (in.position.xy / u.params.zw) * 2.0 - 1.0;
        float phase = u.params.y;
        float2 q = p * 1.35 + float2(cos(phase), sin(phase)) * 0.45;
        float3 acc = float3(0.0);
        uint iters = uint(u.params.x);
        for (uint i = 0; i < iters; ++i) {
            float fi = float(i);
            q = float2(q.x * 0.86 - q.y * 0.5, q.x * 0.5 + q.y * 0.86) * 0.985 + p * 0.012 + float2(0.011, -0.009) * fi;
            float d = 1.0 / (1.0 + dot(q, q));
            acc += float3(0.55 + 0.45 * q.x, 0.45 + 0.35 * q.y, 0.6 + 0.4 * (q.x - q.y)) * d;
        }
        float3 col = acc / float(max(iters, 1u));
        col = float3(0.5 + 0.5 * sin(col.x * 3.1 + phase),
                     0.5 + 0.5 * sin(col.y * 2.7 + 1.3 + phase * 0.5),
                     0.5 + 0.5 * sin(col.z * 2.3 + 2.1));
        col = col * float3(0.36, 0.46, 0.68) + float3(0.012, 0.014, 0.02);
        return float4(col, 1.0);
    }

    // ---- render pass: instanced monolith cubes ----
    vertex GeoOut geoVertex(uint vid [[vertex_id]],
                            uint iid [[instance_id]],
                            const device CubeVertex *verts [[buffer(0)]],
                            const device CubeInstance *insts [[buffer(1)]],
                            constant FrameUniforms &u [[buffer(2)]]) {
        CubeVertex v = verts[vid];
        CubeInstance inst = insts[iid];
        float height = inst.positionScale.w;
        float width = 0.45 + 0.22 * height;
        float3 p = v.position.xyz;
        float3 lp = float3(p.x * width, p.y * height, p.z * width);
        float a = inst.colorPhase.w;
        float c = cos(a);
        float s = sin(a);
        float3 rp = float3(c * lp.x + s * lp.z, lp.y, -s * lp.x + c * lp.z);
        float3 world = inst.positionScale.xyz + rp;
        float3 n = v.normal.xyz;
        float3 rn = float3(c * n.x + s * n.z, n.y, -s * n.x + c * n.z);
        GeoOut out;
        out.position = u.viewProjection * float4(world, 1.0);
        out.normal = rn;
        out.color = inst.colorPhase.xyz;
        out.worldPos = world;
        out.local = p.xy + p.zy;
        return out;
    }

    fragment float4 geoFragment(GeoOut in [[stage_in]], constant FrameUniforms &u [[buffer(0)]]) {
        float3 n = normalize(in.normal);
        float3 base = in.color;
        float3 l1 = normalize(float3(0.35, 0.8, 0.4));
        float3 l2 = normalize(float3(-0.55, 0.25, -0.6));
        float d1 = max(dot(n, l1), 0.0);
        float d2 = max(dot(n, l2), 0.0);
        float r = 1.0 - abs(n.y);
        float rim = r * r * r * 0.28;
        float band = 0.5 + 0.5 * sin(in.worldPos.y * 1.9 + u.params.y * 3.0);
        float3 col = base * (0.16 + 0.72 * d1 + 0.22 * d2 + 0.18 * band) + float3(0.25, 0.35, 0.5) * rim;
        return float4(col, 1.0);
    }
    """

    static let sha256: String = {
        let digest = SHA256.hash(data: Data(source.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }()
}

// MARK: - Swift-side structs matching MSL layout

struct FrameUniforms {
    var viewProjection: simd_float4x4
    var params: SIMD4<Float>
    var extra: SIMD4<Float>
}

struct SimParams {
    var params: SIMD4<Float>
    var params2: SIMD4<Float>
}

struct CubeInstance {
    var positionScale: SIMD4<Float>
    var colorPhase: SIMD4<Float>
}

struct CubeVertex {
    var position: SIMD4<Float>
    var normal: SIMD4<Float>
}

struct FrameTiming {
    var gpuMs: Double
    var gpuStartTime: Double
    var gpuEndTime: Double
}

// MARK: - Renderer

final class MetalScene {
    let device: MTLDevice
    let params: SceneParams
    let queue: MTLCommandQueue
    let colorTargets: [MTLTexture]
    let depthTexture: MTLTexture
    let instanceBuffer: MTLBuffer
    let vertexBuffer: MTLBuffer
    let skyPipeline: MTLRenderPipelineState
    let geoPipeline: MTLRenderPipelineState
    let skyDepthState: MTLDepthStencilState
    let geoDepthState: MTLDepthStencilState
    let computePipeline: MTLComputePipelineState

    let allocatedBeforeBytes: UInt64
    let allocatedAfterAllocationBytes: UInt64
    let processFootprintAfterAllocationBytes: UInt64
    let recommendedMaxWorkingSetBytes: UInt64
    let theoreticalColorTargetRingBytes: UInt64

    let instanceThreadsPerThreadgroup = 64
    let cubeVerticesPerInstance = 36

    init(params: SceneParams, device: MTLDevice? = nil) throws {
        let validated = try params.validated()
        self.params = validated
        guard let metalDevice = device ?? MTLCreateSystemDefaultDevice() else {
            throw RenderProbeError.metalUnavailable
        }
        self.device = metalDevice
        let before = UInt64(metalDevice.currentAllocatedSize)
        self.allocatedBeforeBytes = before
        self.recommendedMaxWorkingSetBytes = UInt64(metalDevice.recommendedMaxWorkingSetSize)
        self.theoreticalColorTargetRingBytes = UInt64(validated.resourcePoolTextures) * UInt64(validated.renderWidth) * UInt64(validated.renderHeight) * 8

        guard let commandQueue = metalDevice.makeCommandQueue() else {
            throw RenderProbeError.metalFailure("makeCommandQueue returned nil")
        }
        self.queue = commandQueue

        // Runtime-compile MSL; no extra build rule and no dependency.
        let library: MTLLibrary
        do {
            library = try metalDevice.makeLibrary(source: RenderProbeShader.source, options: nil)
        } catch {
            throw RenderProbeError.metalFailure("runtime MSL compilation failed: \(error.localizedDescription)")
        }
        guard let skyVertex = library.makeFunction(name: "skyVertex"),
              let skyFragment = library.makeFunction(name: "skyFragment"),
              let geoVertex = library.makeFunction(name: "geoVertex"),
              let geoFragment = library.makeFunction(name: "geoFragment"),
              let simulate = library.makeFunction(name: "simulateInstances") else {
            throw RenderProbeError.metalFailure("runtime MSL library is missing an expected function")
        }

        func makeRenderPipeline(vertex: MTLFunction, fragment: MTLFunction, label: String) throws -> MTLRenderPipelineState {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = label
            descriptor.vertexFunction = vertex
            descriptor.fragmentFunction = fragment
            descriptor.rasterSampleCount = 1
            descriptor.colorAttachments[0].pixelFormat = .rgba16Float
            descriptor.colorAttachments[0].isBlendingEnabled = false
            descriptor.depthAttachmentPixelFormat = .depth32Float
            do {
                return try metalDevice.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                throw RenderProbeError.metalFailure("makeRenderPipelineState(\(label)) failed: \(error.localizedDescription)")
            }
        }
        self.skyPipeline = try makeRenderPipeline(vertex: skyVertex, fragment: skyFragment, label: "sky")
        self.geoPipeline = try makeRenderPipeline(vertex: geoVertex, fragment: geoFragment, label: "geometry")

        do {
            self.computePipeline = try metalDevice.makeComputePipelineState(function: simulate)
        } catch {
            throw RenderProbeError.metalFailure("makeComputePipelineState failed: \(error.localizedDescription)")
        }

        func makeDepthState(write: Bool, compare: MTLCompareFunction, label: String) throws -> MTLDepthStencilState {
            let descriptor = MTLDepthStencilDescriptor()
            descriptor.label = label
            descriptor.isDepthWriteEnabled = write
            descriptor.depthCompareFunction = compare
            guard let state = metalDevice.makeDepthStencilState(descriptor: descriptor) else {
                throw RenderProbeError.metalFailure("makeDepthStencilState(\(label)) returned nil")
            }
            return state
        }
        self.skyDepthState = try makeDepthState(write: false, compare: .always, label: "sky-no-depth")
        self.geoDepthState = try makeDepthState(write: true, compare: .less, label: "geometry-depth")

        // Large offscreen render-target ring (the bulk of the ~1-2 GiB resource footprint).
        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: validated.renderWidth,
            height: validated.renderHeight,
            mipmapped: false
        )
        colorDescriptor.usage = [.renderTarget]
        colorDescriptor.storageMode = .private
        var targets: [MTLTexture] = []
        targets.reserveCapacity(validated.resourcePoolTextures)
        for index in 0..<validated.resourcePoolTextures {
            guard let texture = metalDevice.makeTexture(descriptor: colorDescriptor) else {
                throw RenderProbeError.metalFailure("makeTexture(color target \(index)) returned nil")
            }
            texture.label = "color-ring-\(index)"
            targets.append(texture)
        }
        self.colorTargets = targets

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: validated.renderWidth,
            height: validated.renderHeight,
            mipmapped: false
        )
        depthDescriptor.usage = [.renderTarget]
        depthDescriptor.storageMode = .private
        guard let depth = metalDevice.makeTexture(descriptor: depthDescriptor) else {
            throw RenderProbeError.metalFailure("makeTexture(depth) returned nil")
        }
        depth.label = "depth"
        self.depthTexture = depth

        // Instanced cube vertex data (36 vertices: 6 faces x 2 triangles x 3).
        var vertices: [CubeVertex] = []
        vertices.reserveCapacity(36)
        let s: Float = 0.5
        let faces: [(normal: SIMD3<Float>, corners: [SIMD3<Float>])] = [
            (SIMD3(1, 0, 0), [SIMD3(s, -s, -s), SIMD3(s, s, -s), SIMD3(s, s, s), SIMD3(s, -s, s)]),
            (SIMD3(-1, 0, 0), [SIMD3(-s, -s, s), SIMD3(-s, s, s), SIMD3(-s, s, -s), SIMD3(-s, -s, -s)]),
            (SIMD3(0, 1, 0), [SIMD3(-s, s, -s), SIMD3(-s, s, s), SIMD3(s, s, s), SIMD3(s, s, -s)]),
            (SIMD3(0, -1, 0), [SIMD3(-s, -s, s), SIMD3(-s, -s, -s), SIMD3(s, -s, -s), SIMD3(s, -s, s)]),
            (SIMD3(0, 0, 1), [SIMD3(s, -s, s), SIMD3(s, s, s), SIMD3(-s, s, s), SIMD3(-s, -s, s)]),
            (SIMD3(0, 0, -1), [SIMD3(-s, -s, -s), SIMD3(-s, s, -s), SIMD3(s, s, -s), SIMD3(s, -s, -s)])
        ]
        for face in faces {
            let c = face.corners
            let order = [0, 1, 2, 0, 2, 3]
            for cornerIndex in order {
                vertices.append(CubeVertex(
                    position: SIMD4<Float>(c[cornerIndex], 1.0),
                    normal: SIMD4<Float>(face.normal, 0.0)
                ))
            }
        }
        guard vertices.count == cubeVerticesPerInstance else {
            throw RenderProbeError.metalFailure("internal error: cube vertex count \(vertices.count)")
        }
        guard let vertexBuffer = metalDevice.makeBuffer(
            bytes: vertices,
            length: MemoryLayout<CubeVertex>.stride * vertices.count,
            options: .storageModeShared
        ) else {
            throw RenderProbeError.metalFailure("makeBuffer(cube vertices) returned nil")
        }
        vertexBuffer.label = "cube-vertices"
        self.vertexBuffer = vertexBuffer

        let instanceCapacity = max(1, validated.instanceCount)
        guard let instanceBuffer = metalDevice.makeBuffer(
            length: MemoryLayout<CubeInstance>.stride * instanceCapacity,
            options: .storageModePrivate
        ) else {
            throw RenderProbeError.metalFailure("makeBuffer(instance data) returned nil")
        }
        instanceBuffer.label = "cube-instances"
        self.instanceBuffer = instanceBuffer

        self.allocatedAfterAllocationBytes = UInt64(metalDevice.currentAllocatedSize)
        self.processFootprintAfterAllocationBytes = ProcessMemory.snapshot().physicalFootprintBytes
    }

    var allocatedBytes: UInt64 { UInt64(device.currentAllocatedSize) }

    var allocatedGiB: Double {
        Double(allocatedAfterAllocationBytes) / 1_073_741_824.0
    }

    // MARK: Camera loop

    private func phase(forFrameIndex frameIndex: Int) -> Double {
        let period = params.cameraLoopFrames
        let wrapped = ((frameIndex % period) + period) % period
        return 2.0 * Double.pi * Double(wrapped) / Double(period)
    }

    private static func perspective(fovYDegrees: Double, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let fovY = Float(fovYDegrees * Double.pi / 180.0)
        let ys = 1.0 / tan(fovY * 0.5)
        let xs = ys / aspect
        let zs = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zs * near, 0)
        ))
    }

    private static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let z = simd_normalize(eye - target)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return simd_float4x4(columns: (
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        ))
    }

    private func cameraMatrices(frameIndex: Int, phase: Double) -> (viewProjection: simd_float4x4, phase: Float) {
        let p = Float(phase)
        let eye = SIMD3<Float>(
            Float(params.cameraRadius * cos(phase)),
            Float(params.cameraHeight + params.cameraHeightBob * sin(2.0 * phase + 0.6)),
            Float(params.cameraRadius * sin(phase))
        )
        let target = SIMD3<Float>(
            Float(params.cameraTargetX + params.cameraTargetBob * sin(3.0 * phase)),
            Float(params.cameraTargetY + 0.5 * params.cameraTargetBob * sin(2.0 * phase + 1.1)),
            Float(params.cameraTargetZ + params.cameraTargetBob * cos(2.0 * phase))
        )
        let aspect = Float(params.renderWidth) / Float(params.renderHeight)
        let projection = MetalScene.perspective(fovYDegrees: params.cameraFovDegrees, aspect: aspect, near: 0.1, far: 500.0)
        let view = MetalScene.lookAt(eye: eye, target: target, up: SIMD3<Float>(0, 1, 0))
        return (projection * view, p)
    }

    // MARK: Frame rendering

    /// Encodes and submits one frame (compute + render in one command buffer),
    /// waits for completion, and returns `gpuEndTime - gpuStartTime` in ms.
    /// `shadeIterationsOverride` lets calibration vary the shader loop without
    /// rebuilding the scene or reallocating resources.
    @discardableResult
    func renderFrame(frameIndex: Int, shadeIterationsOverride: Int? = nil) throws -> FrameTiming {
        let phase = phase(forFrameIndex: frameIndex)
        let (viewProjection, phaseFloat) = cameraMatrices(frameIndex: frameIndex, phase: phase)
        let shadeIterations = shadeIterationsOverride ?? params.shadeIterations

        var uniforms = FrameUniforms(
            viewProjection: viewProjection,
            params: SIMD4<Float>(Float(shadeIterations), phaseFloat, Float(params.renderWidth), Float(params.renderHeight)),
            extra: SIMD4<Float>(Float(params.seed), Float(params.instanceCount), Float(frameIndex), 0)
        )
        var sim = SimParams(
            params: SIMD4<Float>(Float(params.instanceCount), Float(params.instanceGridWidth), phaseFloat, Float(params.seed)),
            params2: SIMD4<Float>(Float(params.computeIterations), 0, 0, 0)
        )

        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw RenderProbeError.metalFailure("makeCommandBuffer returned nil")
        }
        commandBuffer.label = "frame-\(frameIndex)"

        if params.instanceCount > 0 {
            guard let computeEncoder = commandBuffer.makeComputeCommandEncoder() else {
                throw RenderProbeError.metalFailure("makeComputeCommandEncoder returned nil")
            }
            computeEncoder.label = "simulateInstances"
            computeEncoder.setComputePipelineState(computePipeline)
            computeEncoder.setBuffer(instanceBuffer, offset: 0, index: 0)
            computeEncoder.setBytes(&sim, length: MemoryLayout<SimParams>.stride, index: 1)
            let threadsPerGroup = MTLSize(width: instanceThreadsPerThreadgroup, height: 1, depth: 1)
            let groups = MTLSize(width: (params.instanceCount + instanceThreadsPerThreadgroup - 1) / instanceThreadsPerThreadgroup, height: 1, depth: 1)
            computeEncoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerGroup)
            computeEncoder.endEncoding()
        }

        let targetIndex = ((frameIndex % colorTargets.count) + colorTargets.count) % colorTargets.count
        let renderPass = MTLRenderPassDescriptor()
        renderPass.colorAttachments[0].texture = colorTargets[targetIndex]
        renderPass.colorAttachments[0].loadAction = .clear
        renderPass.colorAttachments[0].storeAction = .store
        renderPass.colorAttachments[0].clearColor = MTLClearColorMake(0.012, 0.014, 0.022, 1.0)
        renderPass.depthAttachment.texture = depthTexture
        renderPass.depthAttachment.loadAction = .clear
        renderPass.depthAttachment.storeAction = .dontCare
        renderPass.depthAttachment.clearDepth = 1.0

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) else {
            throw RenderProbeError.metalFailure("makeRenderCommandEncoder returned nil")
        }
        encoder.label = "render"
        // Sky: full-screen procedural pass, no depth write.
        encoder.setRenderPipelineState(skyPipeline)
        encoder.setDepthStencilState(skyDepthState)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<FrameUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

        // Geometry: instanced monoliths fed by the compute pass.
        if params.instanceCount > 0 {
            encoder.setRenderPipelineState(geoPipeline)
            encoder.setDepthStencilState(geoDepthState)
            encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
            encoder.setVertexBuffer(instanceBuffer, offset: 0, index: 1)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<FrameUniforms>.stride, index: 2)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<FrameUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: cubeVerticesPerInstance, instanceCount: params.instanceCount)
        }
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        guard commandBuffer.status == .completed else {
            let detail = commandBuffer.error?.localizedDescription ?? "status \(commandBuffer.status.rawValue)"
            throw RenderProbeError.metalFailure("command buffer did not complete: \(detail)")
        }
        let gpuStart = commandBuffer.gpuStartTime
        let gpuEnd = commandBuffer.gpuEndTime
        guard gpuEnd > 0, gpuEnd >= gpuStart, gpuStart > 0 else {
            throw RenderProbeError.metalFailure("MTLCommandBuffer GPU timestamps are unavailable (gpuStartTime=\(gpuStart), gpuEndTime=\(gpuEnd))")
        }
        return FrameTiming(gpuMs: (gpuEnd - gpuStart) * 1000.0, gpuStartTime: gpuStart, gpuEndTime: gpuEnd)
    }
}
