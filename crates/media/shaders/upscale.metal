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

// ---- The engine Detail: a network says how the luma at twice the size differs from Catmull-Rom, and the limits below say
// how much of that is believed. Luma is counted in the levels of the console here, 255 for one, whatever the card did.

// Matches `Detail` in detail.rs.
struct Detail {
    // Pixels of the frame, and pixels of the restored luma, per pixel of the target.
    float2 source_scale;
    float2 restored_scale;
    // How much of the restored luma to use, from 0 to 1. The rest is the base.
    float share;
    // How much the base is sharpened, if it is the filter of the fast engine.
    float sharpening;
    // The level of the console is `stretch` times that of the frame, plus `offset`.
    float stretch;
    float offset;
    // The places of the network, across and down, each of `fold` by `fold` pixels of the frame.
    uint2 places;
    uint fold;
    // How many numbers further the next line of the input and of the output begins.
    uint input_row;
    uint output_row;
};

// Past the darkest and the brightest of the 5 by 5 pixels around, the network may go by this share of what lies between
// them. At an edge that is a halo, which below 7 % hardly anyone sees.
constant float OVERSHOOT = 0.07;
// A pixel that is darker or brighter than those on both sides of it is a line or a dot, which the console's scaler has made
// pale. It may stand out by this much more. With the limit for halos alone, a third of what makes wires and windows clear
// would be lost.
constant float LINE = 0.6;
// Where the pixels around span less than the first nothing is changed, from the second on everything is. The console
// itself adds noise of about one level, different in every frame.
constant float2 FLAT = float2(3, 9) / 255;
// The variance of that noise. Texture that is not stronger is not put back.
constant float NOISE = 1.4 * 0.83 * 0.83 / (255.0 * 255.0);

// One number for each pixel of the frame, in channels: line by line within a place, one channel below the other.
static uint number_at(uint2 pixel, uint fold, uint height, uint row) {
    const uint2 place = pixel / fold, inside = pixel % fold;
    return ((inside.y * fold + inside.x) * height + place.y) * row + place.x;
}

// Each pixel of the frame, for the network and for the next frame.
kernel void fold_luma(texture2d<float, access::read> luma [[texture(0)]],
                      texture2d<float, access::write> kept [[texture(1)]],
                      device half *input [[buffer(1)]],
                      constant Detail &d [[buffer(0)]],
                      uint2 id [[thread_position_in_grid]]) {
    const float level = luma.read(id).r * d.stretch + d.offset;
    input[number_at(id, d.fold, d.places.y, d.input_row)] = half(level);
    kept.write(level, id);
}

// What the network changes at each pixel of the frame: the mean of the four that it makes of it.
kernel void mean_change(texture2d<half, access::write> mean [[texture(0)]],
                        device const half *output [[buffer(2)]],
                        constant Detail &d [[buffer(0)]],
                        uint2 id [[thread_position_in_grid]]) {
    half sum = 0;
    for (uint i = 0; i < 4; i++) {
        sum += output[number_at(2 * id + uint2(i % 2, i / 2), 2 * d.fold, d.places.y, d.output_row)];
    }
    mean.write(sum / 4, id);
}

// Pixels of the frame, across and down, whose mean change is taken as one number.
constant int BROAD = 16;

constexpr sampler smooth(coord::normalized, address::clamp_to_edge, filter::linear);

// What the network changes over BROAD by BROAD pixels. How bright a place is as a whole is not for it to say: the picture
// would pump with every mistake.
kernel void broad_change(texture2d<half, access::write> broad [[texture(0)]],
                         texture2d<half, access::sample> mean [[texture(1)]],
                         uint2 id [[thread_position_in_grid]]) {
    const float2 size(mean.get_width(), mean.get_height());
    half sum = 0;
    // Between four pixels each. What lies outside of the picture is as its edge.
    for (int y = 1; y < BROAD; y += 2) {
        for (int x = 1; x < BROAD; x += 2) {
            sum += mean.sample(smooth, (float2(id) * BROAD + float2(x, y)) / size).r;
        }
    }
    broad.write(sum / (BROAD * BROAD / 4), id);
}

// The 6 by 6 pixels at -2 to 3 around a pixel, line by line. Metal gives each block of four as below left, below right,
// above right, above left.
struct Around {
    float p[6][6];

    Around(texture2d<float, access::sample> plane, uint2 id) {
        for (int y = 0; y < 3; y++) {
            for (int x = 0; x < 3; x++) {
                const float4 block = plane.gather(pixels, float2(id) + float2(2 * x - 1, 2 * y - 1));
                p[2 * y][2 * x] = block.w;
                p[2 * y][2 * x + 1] = block.z;
                p[2 * y + 1][2 * x] = block.x;
                p[2 * y + 1][2 * x + 1] = block.y;
            }
        }
    }
};

// For each pixel of the frame the four of twice the size, as the network wants them and the limits allow. `trust` says how
// much of them to use there, nothing in flat places.
kernel void restore_luma(texture2d<float, access::write> restored [[texture(0)]],
                         texture2d<float, access::write> trust [[texture(1)]],
                         texture2d<float, access::sample> luma [[texture(2)]],
                         texture2d<float, access::sample> change [[texture(3)]],
                         texture2d<float, access::sample> broad [[texture(4)]],
                         device const half *output [[buffer(2)]],
                         constant Detail &d [[buffer(0)]],
                         uint2 id [[thread_position_in_grid]]) {
    Around own(luma, id);
    const Around changed(change, id);
    const float middle = own.p[2][2];
    // Counted from the middle: the differences are small, and their squares have to be exact.
    float least = 0, most = 0, sum = 0, change_sum = 0, squares = 0, products = 0;
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            const float value = (own.p[y][x] - middle) * d.stretch;
            own.p[y][x] = value;
            least = min(least, value);
            most = max(most, value);
            sum += value;
            change_sum += changed.p[y][x];
            squares += value * value;
            products += value * changed.p[y][x];
        }
    }
    const float mean = sum / 25, variance = squares / 25 - mean * mean;
    const float with_change = products / 25 - mean * change_sum / 25;
    // How much the pixel stands out on both sides of it, in the direction where it does most.
    float dark = 0, light = 0;
    const float4 before(own.p[2][0], own.p[0][2], own.p[0][0], own.p[4][0]);
    const float4 after(own.p[2][4], own.p[4][2], own.p[4][4], own.p[0][4]);
    const float4 lower = min(before, after), upper = -max(before, after);
    dark = max(0.0, max(max(lower.x, lower.y), max(lower.z, lower.w)));
    light = max(0.0, max(max(upper.x, upper.y), max(upper.z, upper.w)));
    const float range = most - least;
    least -= OVERSHOOT * range + LINE * dark;
    most += OVERSHOOT * range + LINE * light;
    // Where the change takes contrast away from what is there, as networks do with the grain of a road or of cloth, that
    // much of it is put back.
    const float grain = max(-with_change, 0.0) / (variance + 0.1 / (255.0 * 255.0)) * max(0.0, 1 - NOISE / max(variance, 1e-9));
    // The shares of Catmull-Rom for a quarter of a pixel before the middle, for the pixels at -2 to 1. After it, the same in reverse.
    const float4 quarter(-0.0234375, 0.2265625, 0.8671875, -0.0703125);
    float2 rows[5];
    for (int y = 0; y < 5; y++) {
        rows[y] = float2(dot(quarter, float4(own.p[y][0], own.p[y][1], own.p[y][2], own.p[y][3])),
                         dot(quarter, float4(own.p[y][4], own.p[y][3], own.p[y][2], own.p[y][1])));
    }
    const float2 above = quarter.x * rows[0] + quarter.y * rows[1] + quarter.z * rows[2] + quarter.w * rows[3];
    const float2 below = quarter.x * rows[4] + quarter.y * rows[3] + quarter.z * rows[2] + quarter.w * rows[1];
    const float4 plain(above, below);
    const float2 cells(broad.get_width(), broad.get_height());
    const float whole = broad.sample(smooth, (float2(id) + 0.5) / BROAD / cells).r;
    for (uint i = 0; i < 4; i++) {
        const uint2 to = 2 * id + uint2(i % 2, i / 2);
        const float changed_by = output[number_at(to, 2 * d.fold, d.places.y, d.output_row)] - whole;
        const float wanted = plain[i] + changed_by + grain * (plain[i] - mean);
        restored.write(middle + clamp(wanted, least, most) / d.stretch, to);
    }
    trust.write(smoothstep(FLAT.x, FLAT.y, range), id);
}

// The luma of twice the size at a place in its pixels, through Catmull-Rom, which gets as wide as the target needs if that is
// smaller. Nothing leaves the range of the four pixels around.
static float resized(texture2d<float, access::sample> plane, float2 there, float2 scale) {
    const float2 corner = floor(there), t = there - corner, stretch = max(scale, 1);
    // For a target that is hardly smaller, as in a window of 3600 by 2024, the pixels further out count for nothing.
    if (all(scale < 1.1)) {
        const Neutral around(red(plane, corner), t);
        return clamp(around.value, around.least, around.most);
    }
    float across[6], down[6], columns = 0, rows = 0;
    for (int i = 0; i < 6; i++) {
        across[i] = weight((i - 2 - t.x) / stretch.x);
        down[i] = weight((i - 2 - t.y) / stretch.y);
        columns += across[i];
        rows += down[i];
    }
    float value = 0, least = 0, most = 0;
    for (int y = 0; y < 3; y++) {
        for (int x = 0; x < 3; x++) {
            const float4 block = plane.gather(pixels, corner + float2(2 * x - 1, 2 * y - 1));
            value += down[2 * y] * (across[2 * x] * block.w + across[2 * x + 1] * block.z)
                + down[2 * y + 1] * (across[2 * x] * block.x + across[2 * x + 1] * block.y);
            if (x == 1 && y == 1) {
                least = min(min(block.x, block.y), min(block.z, block.w));
                most = max(max(block.x, block.y), max(block.z, block.w));
            }
        }
    }
    return clamp(value / (columns * rows), least, most);
}

// Evenly spread over 0 to 1 and different from pixel to pixel, always the same at one place. (Jimenez, Next Generation Post
// Processing in Call of Duty: Advanced Warfare, 2014.)
static float spread(float2 at) {
    return fract(52.9829189 * fract(dot(at, float2(0.06711056, 0.00583715))));
}

// How much of the restored luma to show at a place of the target.
static float wanted(texture2d<float, access::sample> trust, constant Detail &d, float2 centre, float2 size) {
    return d.share * trust.sample(smooth, centre / size).r;
}

// The base with this much of the restored luma. What is mixed gets half a level of noise before it is rounded, so that slow
// slopes have no steps.
static float mixed(float base, float share, texture2d<float, access::sample> restored, constant Detail &d, float2 centre) {
    if (share == 0) {
        return base;
    }
    const float made = resized(restored, centre * d.restored_scale - 0.5, d.restored_scale);
    return mix(base, made, share) + (spread(centre) - 0.5) / 255;
}

// Over the filter of the fast engine.
kernel void fit_detail(texture2d<float, access::write> target [[texture(0)]],
                       texture2d<half, access::sample> source [[texture(1)]],
                       texture2d<float, access::sample> restored [[texture(2)]],
                       texture2d<float, access::sample> trust [[texture(3)]],
                       constant Detail &d [[buffer(0)]],
                       uint2 id [[thread_position_in_grid]]) {
    const float2 centre = float2(id) + 0.5;
    const float share = wanted(trust, d, centre, float2(target.get_width(), target.get_height()));
    // Most pixels need only one of the two.
    const float base = share < 1 ? enlarged(source, centre * d.source_scale - 0.5, d.sharpening).value : 0;
    target.write(mixed(base, share, restored, d, centre), id);
}

// Over a luma that something else has enlarged to the size of the target.
kernel void fit_detail_over(texture2d<float, access::write> target [[texture(0)]],
                            texture2d<float, access::read> base [[texture(1)]],
                            texture2d<float, access::sample> restored [[texture(2)]],
                            texture2d<float, access::sample> trust [[texture(3)]],
                            constant Detail &d [[buffer(0)]],
                            uint2 id [[thread_position_in_grid]]) {
    const float2 centre = float2(id) + 0.5;
    const float share = wanted(trust, d, centre, float2(target.get_width(), target.get_height()));
    target.write(mixed(base.read(id).r, share, restored, d, centre), id);
}
