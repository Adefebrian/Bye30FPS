// Pictures for Apple's engines and back. The low latency interpolation takes frames as they are, luma and chroma in video
// range. The frame rate conversion takes red, green and blue in half floats, 0 to 1 as they are shown.

constexpr sampler apple_linear(coord::normalized, filter::linear, address::clamp_to_edge);

// BT.709. Values beyond the range are kept, so that nothing is lost on the way back.
static float3 rgb_of(float luma, float2 chroma) {
    float y = (luma * 255.0 - 16.0) / 219.0;
    float2 c = (chroma * 255.0 - 128.0) / 224.0;
    return float3(y + 1.5748 * c.y, y - 0.187324 * c.x - 0.468124 * c.y, y + 1.8556 * c.x);
}

static float luma_of(float3 rgb) {
    return (16.0 + 219.0 * dot(rgb, float3(0.2126, 0.7152, 0.0722))) / 255.0;
}

static float2 chroma_of(float3 rgb) {
    float y = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    return (128.0 + 224.0 * float2((rgb.b - y) / 1.8556, (rgb.r - y) / 1.5748)) / 255.0;
}

// Luma and chroma of a pixel as the engines see it: the picture goes on over the margin and over what stands still.
static float3 seen(uint2 at,
                   texture2d<float, access::read> luma,
                   texture2d<float, access::read> chroma,
                   texture2d<float, access::read> keep,
                   constant Inside &inside) {
    uint2 p = continued(at, inside);
    if (keep.read(p / 2).r > 0.0) return beside_still(p, luma, chroma, keep, inside);
    return float3(luma.read(p).r, chroma.read(p / 2).rg);
}

// A frame for the interpolation. One thread per chroma sample, so four pixels.
kernel void apple_copy(texture2d<float, access::read> luma [[texture(0)]],
                       texture2d<float, access::read> chroma [[texture(1)]],
                       texture2d<float, access::read> keep [[texture(2)]],
                       texture2d<float, access::write> to_luma [[texture(3)]],
                       texture2d<float, access::write> to_chroma [[texture(4)]],
                       constant Inside &inside [[buffer(0)]],
                       uint2 at [[thread_position_in_grid]]) {
    float2 colour = 0.0;
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        float3 place = seen(p, luma, chroma, keep, inside);
        to_luma.write(float4(place.x), p);
        colour += place.yz / 4.0;
    }
    to_chroma.write(float4(colour, 0.0, 0.0), at);
}

// A picture for the conversion, pixel for pixel. Four pixels share one colour, as they do in the frame, so that a place that does
// not change comes back exactly as it was.
kernel void apple_picture(texture2d<float, access::read> luma [[texture(0)]],
                          texture2d<float, access::read> chroma [[texture(1)]],
                          texture2d<float, access::read> keep [[texture(2)]],
                          texture2d<float, access::write> picture [[texture(3)]],
                          constant Inside &inside [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    float3 place = seen(at, luma, chroma, keep, inside);
    picture.write(float4(rgb_of(place.x, place.yz), 1.0), at);
}

// The same smaller, to look for motion. Linear samples cover the pixels that make one.
kernel void apple_small_picture(texture2d<float> luma [[texture(0)]],
                                texture2d<float> chroma [[texture(1)]],
                                texture2d<float> keep [[texture(2)]],
                                texture2d<float, access::write> picture [[texture(3)]],
                                constant Inside &inside [[buffer(0)]],
                                uint2 at [[thread_position_in_grid]]) {
    float2 full = float2(luma.get_width(), luma.get_height());
    float2 step = full / float2(picture.get_width(), picture.get_height());
    int2 taps = max(int2(ceil(step / 2.0)), 1);
    // What stands still counts only where there is nothing else.
    float light = 0.0;
    float2 colour = 0.0;
    float weights = 0.0;
    for (int y = 0; y < taps.y; y++) {
        for (int x = 0; x < taps.x; x++) {
            float2 p = continued((float2(at) + (float2(x, y) + 0.5) / float2(taps)) * step, inside);
            float weight = keep.sample(apple_linear, p / full).r > 0.0 ? 0.001 : 1.0;
            light += weight * luma.sample(apple_linear, p / full).r;
            colour += weight * chroma.sample(apple_linear, p / full).rg;
            weights += weight;
        }
    }
    picture.write(float4(rgb_of(light / weights, colour / weights), 1.0), at);
}

// Vectors for a grid of another size. They count in cells, so they grow and shrink with it.
kernel void apple_vectors(texture2d<float> from [[texture(0)]],
                          texture2d<float, access::write> to [[texture(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(to.get_width(), to.get_height());
    float2 scale = size / float2(from.get_width(), from.get_height());
    float2 v = from.sample(apple_linear, (float2(at) + 0.5) / size).rg;
    to.write(float4(v * scale, 0.0, 0.0), at);
}

// What the conversion made, as luma and chroma. One thread per chroma sample, so four pixels.
kernel void apple_planes(texture2d<float, access::read> picture [[texture(0)]],
                         texture2d<float, access::write> luma [[texture(1)]],
                         texture2d<float, access::write> chroma [[texture(2)]],
                         uint2 at [[thread_position_in_grid]]) {
    float3 sum = 0.0;
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        float3 rgb = picture.read(p).rgb;
        sum += rgb;
        luma.write(float4(luma_of(rgb)), p);
    }
    chroma.write(float4(chroma_of(sum / 4.0), 0.0, 0.0), at);
}
