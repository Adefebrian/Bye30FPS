// Shared by every shader file: Gpu::new compiles them all as one library, with this file first.
#include <metal_stdlib>
using namespace metal;

// Copies one plane of a frame unchanged. Works for luma (r8) and chroma (rg8).
kernel void copy_plane(texture2d<float, access::read> source [[texture(0)]],
                       texture2d<float, access::write> target [[texture(1)]],
                       uint2 at [[thread_position_in_grid]]) {
    target.write(source.read(at), at);
}
