// Light above white: the sun, lamps and glints of a game get more light than the white of the desktop, on a display that has room
// for it. A map says for each place how far. See glow.rs, and tools of the same name for how the numbers were found.

// Matches `Uniforms` in glow.rs.
struct Glow {
    // To the colours as the console meant them, without the sliders: contrast must not make a lamp of a wall in the sun.
    float luma_gain;
    float luma_offset;
    float chroma_gain;
    // The most light, in times of white.
    float cap;
    // Samples across and down for each cell of the map.
    uint taps;
};

// Up to here a colour stays as it is.
constant float GLOW_KNEE = 0.75;
// So much further than its own place on the curve a pixel follows the smooth map, so that noise is not made steeper.
constant float GLOW_MARGIN = 0.0625;
// What is left of a bright place when thin things are smoothed away, as a share: up to the first it is a stroke of a letter, from
// the second on it counts in full.
constant float2 GLOW_WIDE = float2(0.2, 0.7);
// Share of the picture that is bright: from the first on the light goes down, at the second it is that of a white screen.
constant float2 GLOW_WHITE = float2(0.08, 0.35);
constant float GLOW_WHITE_SCREEN = 1.3;
// One cell counts up to this many.
constant float GLOW_COUNT = 4095;
// Bell curves of 1 and of 1.4 cells: 2.5 and 3.5 pixels of a picture that is 1080 high.
constant float GLOW_NEAR[] = {0.39905, 0.24204, 0.05400, 0.00443};
constant float GLOW_FAR[] = {0.28525, 0.22102, 0.10282, 0.02872, 0.00482};

// How bright a colour looks. Half of it is the largest channel, or a blue lamp would be none. With it alone red paint would be one.
static float glow_value(float luma, float2 chroma, constant Glow &glow) {
    const float y = luma * glow.luma_gain + glow.luma_offset;
    const float2 c = (chroma - 128.0 / 255.0) * glow.chroma_gain;
    const float3 rgb = saturate(float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x));
    return 0.5 * (max3(rgb.r, rgb.g, rgb.b) + dot(rgb, float3(0.2126, 0.7152, 0.0722)));
}

static float glow_above(float value) {
    return saturate((value - GLOW_KNEE) / (1 - GLOW_KNEE));
}

// Low for a long time: a wall in the sun is at 0.9 of white, and a lamp at 1.
static float glow_curve(float above) {
    return above * above * above;
}

kernel void glow_start(device atomic_uint *white [[buffer(1)]]) {
    atomic_store_explicit(white, 0, memory_order_relaxed);
}

// The mean brightness of each cell, and how much of the picture is bright.
kernel void glow_cells(constant Glow &glow [[buffer(0)]], device atomic_uint *white [[buffer(1)]],
                       texture2d<float> luma [[texture(0)]], texture2d<float> chroma [[texture(1)]],
                       texture2d<float, access::write> cells [[texture(2)]], uint2 at [[thread_position_in_grid]],
                       uint2 size [[threads_per_grid]]) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const float2 step = 1 / float2(size * glow.taps);
    float value = 0, above = 0;
    for (uint y = 0; y < glow.taps; y++) {
        for (uint x = 0; x < glow.taps; x++) {
            const float2 uv = (float2(at * glow.taps + uint2(x, y)) + 0.5) * step;
            const float v = glow_value(luma.sample(smooth, uv).r, chroma.sample(smooth, uv).rg, glow);
            value += v;
            above += glow_above(v);
        }
    }
    const float share = 1.0 / (glow.taps * glow.taps);
    cells.write(value * share, at);
    // One sum for many threads: they would all wait for the same place.
    const uint sum = simd_sum(uint(above * share * GLOW_COUNT + 0.5));
    if (simd_is_first()) {
        atomic_fetch_add_explicit(white, sum, memory_order_relaxed);
    }
}

// Red: the curve of a cell, green: its square. The square divided by the curve is how bright the bright part of a place is, so
// that a dark roof beside a sky does not count.
static float2 glow_parts(float value) {
    const float c = glow_curve(glow_above(value));
    return float2(c, c * c);
}

static float glow_level(float2 parts) {
    return parts.g / max(parts.r, 1e-5);
}

kernel void glow_near_across(texture2d<float, access::read> cells [[texture(0)]],
                             texture2d<float, access::write> target [[texture(1)]], uint2 at [[thread_position_in_grid]]) {
    float3 sum = 0;
    for (int i = -3; i <= 3; i++) {
        const float v = cells.read(uint2(clamp(int(at.x) + i, 0, int(cells.get_width()) - 1), at.y)).r;
        sum += GLOW_NEAR[abs(i)] * float3(glow_parts(v), v);
    }
    target.write(float4(sum, 0), at);
}

// Blue: how bright the bright part around a cell is. Red and green: the parts of what is left once thin things are smoothed away.
kernel void glow_near_down(texture2d<float, access::read> source [[texture(0)]],
                           texture2d<float, access::write> target [[texture(1)]], uint2 at [[thread_position_in_grid]]) {
    float3 sum = 0;
    for (int i = -3; i <= 3; i++) {
        sum += GLOW_NEAR[abs(i)] * source.read(uint2(at.x, clamp(int(at.y) + i, 0, int(source.get_height()) - 1))).rgb;
    }
    target.write(float4(glow_parts(sum.b), glow_level(sum.rg), 0), at);
}

kernel void glow_far_across(texture2d<float, access::read> source [[texture(0)]],
                            texture2d<float, access::write> target [[texture(1)]], uint2 at [[thread_position_in_grid]]) {
    float2 sum = 0;
    for (int i = -4; i <= 4; i++) {
        sum += GLOW_FAR[abs(i)] * source.read(uint2(clamp(int(at.x) + i, 0, int(source.get_width()) - 1), at.y)).rg;
    }
    target.write(float4(sum, source.read(at).b, 0), at);
}

// The map. Up to its edge a wide thing keeps most of its light, a letter keeps none.
kernel void glow_far_down(texture2d<float, access::read> source [[texture(0)]],
                          texture2d<float, access::write> map [[texture(1)]], uint2 at [[thread_position_in_grid]]) {
    float2 sum = 0;
    for (int i = -4; i <= 4; i++) {
        sum += GLOW_FAR[abs(i)] * source.read(uint2(at.x, clamp(int(at.y) + i, 0, int(source.get_height()) - 1))).rg;
    }
    const float level = source.read(at).b;
    map.write(level * smoothstep(GLOW_WIDE.x, GLOW_WIDE.y, glow_level(sum) / max(level, 1e-5)), at);
}

// The map between its cells, as a cubic B-spline by four samples. A linear one would show its facets in a sky.
static float glow_map(texture2d<float> map, float2 uv) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const float2 size = float2(map.get_width(), map.get_height());
    const float2 at = uv * size - 0.5;
    const float2 corner = floor(at), t = at - corner, r = 1 - t;
    const float2 first = r * r * r / 6, last = t * t * t / 6;
    const float2 second = ((3 * t - 6) * t * t + 4) / 6;
    const float2 low = first + second, high = 1 - low;
    const float2 from = (corner - 0.5 + second / low) / size, to = (corner + 1.5 + last / high) / size;
    return (map.sample(smooth, from).r * low.x + map.sample(smooth, float2(to.x, from.y)).r * high.x) * low.y
         + (map.sample(smooth, float2(from.x, to.y)).r * low.x + map.sample(smooth, to).r * high.x) * high.y;
}

// How many times the light of a pixel grows, by its own luma and chroma as they came.
static float glow_gain(float luma, float2 chroma, float2 uv, constant Glow &glow, uint white, texture2d<float> map) {
    if (glow.cap <= 1) {
        return 1;
    }
    const float above = glow_above(glow_value(luma, chroma, glow));
    if (above <= 0) {
        return 1;
    }
    const float bright = float(white) / (GLOW_COUNT * map.get_width() * map.get_height());
    const float most = mix(glow.cap, min(glow.cap, GLOW_WHITE_SCREEN), smoothstep(GLOW_WHITE.x, GLOW_WHITE.y, bright));
    return 1 + (most - 1) * min(glow_map(map, uv), glow_curve(min(above + GLOW_MARGIN, 1.0f)));
}

// `gain` times the light of a colour that is encoded as sRGB. The lowest part of that curve is straight, and to have a single
// power for all three channels it is taken as straight here as well, which no eye sees in a lamp.
static float3 glow_brighter(float3 rgb, float gain) {
    if (gain <= 1) {
        return rgb;
    }
    const float turn = 0.04045, k = pow(gain, 1 / 2.4);
    return select((rgb + 0.055) * k - 0.055, rgb * (((turn + 0.055) * k - 0.055) / turn), rgb <= turn);
}
