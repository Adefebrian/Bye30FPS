// The last step of AI Upscale: puts the enlarged tiles together, fits them to the target, and mixes them with the
// frame as a neutral filter enlarges it. Nothing gets brighter or darker than the four pixels of the frame around it:
// both engines sharpen so much that text and edges would have halos. Compiled on its own, see `Fitter`.
#include <metal_stdlib>
using namespace metal;

// Matches `Tiles` in upscale.rs.
struct Tiles {
    // Where each column and row of tiles starts, in enlarged pixels.
    float4 left;
    float4 top;
    // The middle of the overlap after each column and row. Far outside the picture where there is none.
    float4 seam_x;
    float4 seam_y;
    // Enlarged pixels per pixel of the target.
    float2 scale;
    // Pixels of the frame per pixel of the target.
    float2 source_scale;
    // One over the width over which one tile fades into the next.
    float fade;
    // How much of the tiles to use, from 0 to 1. The rest is the frame through a neutral filter.
    float share;
    // How much the fast engine sharpens: what each pixel loses to each of its neighbours in a row and in a column.
    float sharpening;
    uint columns;
};

constexpr sampler pixels(coord::pixel, address::clamp_to_edge, filter::nearest);

// The shares of the pixels at -2 to 3 for a place `t` after the one at 0, in pairs: a soft cubic filter over pixels that
// were sharpened first. Their sum is one.
//
// A filter of four pixels that is sharp by itself, such as Catmull-Rom, is so where a pixel of the target falls on one
// of the frame, and soft between them, so the picture shimmers when it moves slowly. This one is nearly a B-spline
// (B 0.85, C 0.075 of Mitchell and Netravali), which is about equally soft everywhere, and the sharpening makes up for
// that equally everywhere.
static float3x2 shares(float t, float sharpening) {
    const float r = 1 - t;
    const float4 soft = float4((1.3 * r - 0.45) * r * r, (3.9 * t - 7.35) * t * t + 4.3,
                               (3.9 * r - 7.35) * r * r + 4.3, (1.3 * t - 0.45) * t * t) / 6;
    const float keep = 1 + 2 * sharpening;
    return float3x2(float2(0, keep * soft.x) - sharpening * soft.xy,
                    keep * soft.yz - sharpening * (soft.xy + soft.zw),
                    float2(keep * soft.w, 0) - sharpening * soft.zw);
}

struct Enlarged {
    // The luma at a place.
    half value;
    // The least and the most of the four pixels around it. Nothing leaves this range, or edges would have halos.
    half least;
    half most;
};

// `there` is in pixels of the frame with centres at whole numbers. The six by six pixels come in blocks of four, which
// is much faster than one by one. Metal gives each block as below left, below right, above right, above left.
static Enlarged enlarged(texture2d<half, access::sample> luma, float2 there, float sharpening) {
    const float2 corner = floor(there);
    const float3x2 across = shares(there.x - corner.x, sharpening);
    const float3x2 down = shares(there.y - corner.y, sharpening);
    Enlarged result;
    half value = 0;
    for (int y = 0; y < 3; y++) {
        half2 rows = 0;
        for (int x = 0; x < 3; x++) {
            const half4 block = luma.gather(pixels, corner + float2(2 * x - 1, 2 * y - 1));
            rows += block.wx * half(across[x].x) + block.zy * half(across[x].y);
            if (x == 1 && y == 1) {
                result.least = min(min(block.x, block.y), min(block.z, block.w));
                result.most = max(max(block.x, block.y), max(block.z, block.w));
            }
        }
        value += dot(rows, half2(down[y]));
    }
    result.value = clamp(value, result.least, result.most);
    return result;
}

// The fast engine.
kernel void enlarge_luma(texture2d<half, access::write> target [[texture(0)]],
                         texture2d<half, access::sample> source [[texture(1)]],
                         constant Tiles &t [[buffer(0)]],
                         uint2 id [[thread_position_in_grid]]) {
    target.write(enlarged(source, (float2(id) + 0.5) * t.source_scale - 0.5, t.sharpening).value, id);
}

// Catmull-Rom.
static float weight(float t) {
    t = abs(t);
    return t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0;
}

// The plane around `at`, in pixels with centres at one half, seen through a filter that is `stretch` times as wide as
// Catmull-Rom. `Taps` pixels across and down have to be enough: more than four times `stretch`.
template <int Taps>
static float4 filtered(texture2d<float, access::read> plane, float2 at, float2 stretch) {
    const int2 last = int2(plane.get_width(), plane.get_height()) - 1;
    const int2 from = int2(floor(at - 0.5 - 2 * stretch)) + 1;
    const float2 offset = float2(from) + 0.5 - at;
    float across[Taps];
    float total = 0;
    for (int i = 0; i < Taps; i++) {
        across[i] = weight((offset.x + i) / stretch.x);
        total += across[i];
    }
    float4 sum = 0;
    float rows = 0;
    for (int y = 0; y < Taps; y++) {
        float4 row = 0;
        for (int x = 0; x < Taps; x++) {
            row += across[x] * plane.read(uint2(clamp(from + int2(x, y), 0, last)));
        }
        const float down = weight((offset.y + y) / stretch.y);
        sum += down * row;
        rows += down;
    }
    return sum / (rows * total);
}

// Four by four pixels of one channel, in four blocks, which is much faster than one by one. Metal gives each block as
// below left, below right, above right, above left.
struct Blocks {
    float4 a;
    float4 b;
    float4 c;
    float4 d;
};

// `corner` is the one that the four pixels of the first block share.
static Blocks red(texture2d<float, access::sample> plane, float2 corner) {
    return {plane.gather(pixels, corner, int2(0), component::x),
            plane.gather(pixels, corner + float2(2, 0), int2(0), component::x),
            plane.gather(pixels, corner + float2(0, 2), int2(0), component::x),
            plane.gather(pixels, corner + 2, int2(0), component::x)};
}

static Blocks green(texture2d<float, access::sample> plane, float2 corner) {
    return {plane.gather(pixels, corner, int2(0), component::y),
            plane.gather(pixels, corner + float2(2, 0), int2(0), component::y),
            plane.gather(pixels, corner + float2(0, 2), int2(0), component::y),
            plane.gather(pixels, corner + 2, int2(0), component::y)};
}

// The shares in Catmull-Rom of the pixels at -1, 0, 1 and 2, for a place `t` after the one at 0. Their sum is one.
static float4 weights(float t) {
    return float4(((-0.5 * t + 1) * t - 0.5) * t,
                  (1.5 * t - 2.5) * t * t + 1,
                  ((-1.5 * t + 2) * t + 0.5) * t,
                  (0.5 * t - 0.5) * t * t);
}

// The middle of the blocks through Catmull-Rom, and the least and the most of the four pixels around it.
struct Neutral {
    float value;
    float least;
    float most;

    Neutral(Blocks p, float2 t) {
        const float4 across = weights(t.x);
        const float4 rows(dot(across, float4(p.a.wz, p.b.wz)), dot(across, float4(p.a.xy, p.b.xy)),
                          dot(across, float4(p.c.wz, p.d.wz)), dot(across, float4(p.c.xy, p.d.xy)));
        value = dot(weights(t.y), rows);
        const float4 around(p.a.y, p.b.x, p.c.z, p.d.w);
        least = min(min(around.x, around.y), min(around.z, around.w));
        most = max(max(around.x, around.y), max(around.z, around.w));
    }
};

kernel void fit_luma(texture2d<float, access::write> target [[texture(0)]],
                     texture2d<float, access::sample> source [[texture(1)]],
                     array<texture2d<float, access::read>, 16> tiles [[texture(2)]],
                     constant Tiles &t [[buffer(0)]],
                     uint2 id [[thread_position_in_grid]]) {
    const float2 centre = float2(id) + 0.5;
    const float2 at = centre * t.scale;
    // How many seams have been crossed. The fraction is how far into the next one.
    const float2 crossed = float2(dot(saturate((at.x - t.seam_x) * t.fade + 0.5), 1),
                                  dot(saturate((at.y - t.seam_y) * t.fade + 0.5), 1));
    const uint2 first = uint2(crossed);
    const float2 next = fract(crossed);
    float made = 0;
    for (uint row = 0; row < 2; row++) {
        const float down = row ? next.y : 1 - next.y;
        for (uint column = 0; column < 2; column++) {
            const float share = down * (column ? next.x : 1 - next.x);
            if (share > 0) {
                const uint2 place = first + uint2(column, row);
                const float2 inside = at - float2(t.left[place.x], t.top[place.y]);
                const texture2d<float, access::read> tile = tiles[place.y * t.columns + place.x];
                made += share * (all(t.scale == 1) ? tile.read(uint2(inside)).r
                                                   : filtered<6>(tile, inside, max(t.scale, 1)).r);
            }
        }
    }
    const float2 there = centre * t.source_scale - 0.5;
    const Neutral plain(red(source, floor(there)), fract(there));
    const float2 both = clamp(float2(plain.value, made), plain.least, plain.most);
    target.write(mix(both.x, both.y, t.share), id);
}

// The engines do nothing for the chroma: Fast is given only the luma, and Neural resizes chroma with a plain filter.
kernel void fit_chroma(texture2d<float, access::write> target [[texture(0)]],
                       texture2d<float, access::sample> source [[texture(1)]],
                       constant Tiles &t [[buffer(0)]],
                       uint2 id [[thread_position_in_grid]]) {
    const float2 there = (float2(id) + 0.5) * t.source_scale - 0.5;
    const Neutral cb(red(source, floor(there)), fract(there));
    const Neutral cr(green(source, floor(there)), fract(there));
    target.write(float4(clamp(cb.value, cb.least, cb.most), clamp(cr.value, cr.least, cr.most), 0, 0), id);
}
