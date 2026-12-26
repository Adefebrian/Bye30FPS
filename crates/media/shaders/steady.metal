// Keeps what a network makes steady from frame to frame. It sees every frame for itself: the same line comes out a little
// different each time, and thin lines crawl. So part of what was there in the frame before is carried along the motion of
// the picture, as far as nothing speaks against it. Compiled on its own, see `Steady` in steady.rs.
//
// Luma is counted in the levels of the console here, 255 for one, as in the engine Detail of upscale.metal.
#include <metal_stdlib>
using namespace metal;

// ---- Motion: for each cell of 8 by 8 pixels, how far away in the frame before the same thing was, in pixels, and how much
// it differs there, in levels. Found on smaller and smaller copies of both frames, the smallest one first.

constexpr sampler between(coord::pixel, address::clamp_to_edge, filter::linear);
constexpr sampler pixels(coord::pixel, address::clamp_to_edge, filter::nearest);

// What a place in the frame before has to be better by than standing still, than what the cell itself goes by, and than
// what has been found so far, in levels. Where there is nothing to see, everything fits everywhere.
constant float STILL = 0.1;
constant float NEIGHBOUR = 0.15;
constant float STEP = 0.05;
constant float FAR = 0.02;

// Half as wide and high.
kernel void halve(texture2d<float, access::write> small [[texture(0)]],
                  texture2d<float, access::sample> plane [[texture(1)]],
                  uint2 id [[thread_position_in_grid]]) {
    small.write(plane.sample(between, float2(2 * id + 1)), id);
}

// Eight by eight pixels around a place, as the means of two by two, in levels.
static float4x4 patch(texture2d<float, access::sample> plane, float2 middle) {
    float4x4 found;
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            found[y][x] = 255 * plane.sample(between, middle + float2(2 * x - 3, 2 * y - 3)).r;
        }
    }
    return found;
}

static float difference(float4x4 own, texture2d<float, access::sample> before, float2 middle) {
    const float4x4 there = patch(before, middle);
    float sum = 0;
    for (int y = 0; y < 4; y++) {
        sum += dot(abs(own[y] - there[y]), float4(1));
    }
    return sum / 16;
}

// The best place so far, in pixels of this copy.
struct Match {
    float2 by;
    float cost;

    void look(float2 there, float worse, float4x4 own, texture2d<float, access::sample> before, float2 middle) {
        const float found = difference(own, before, middle + there) + worse;
        if (found < cost) {
            cost = found;
            by = there;
        }
    }

    // One pixel further, in all eight directions.
    void step(float4x4 own, texture2d<float, access::sample> before, float2 middle) {
        const float2 from = by;
        for (int i = 0; i < 9; i++) {
            if (i != 4) {
                look(from + float2(i % 3 - 1, i / 3 - 1), STEP, own, before, middle);
            }
        }
    }
};

// On the smallest copy: everywhere around. One pixel of it is `unit` pixels of the frame, and a cell is four by four.
kernel void find_far(texture2d<float, access::write> motion [[texture(0)]],
                     texture2d<float, access::sample> now [[texture(1)]],
                     texture2d<float, access::sample> before [[texture(2)]],
                     constant float &unit [[buffer(0)]],
                     uint2 id [[thread_position_in_grid]]) {
    const float2 middle = float2(4 * id + 2);
    const float4x4 own = patch(now, middle);
    Match best = {0, difference(own, before, middle) - STILL};
    for (int y = -7; y <= 7; y++) {
        for (int x = -10; x <= 10; x++) {
            best.look(float2(x, y), FAR * (abs(x) + abs(y)), own, before, middle);
        }
    }
    best.step(own, before, middle);
    motion.write(float4(best.by * unit, best.cost, 0), id);
}

// On the next larger one: around what was found for the cell there and for those beside it.
kernel void find_near(texture2d<float, access::write> motion [[texture(0)]],
                      texture2d<float, access::sample> now [[texture(1)]],
                      texture2d<float, access::sample> before [[texture(2)]],
                      texture2d<float, access::sample> found [[texture(3)]],
                      constant float &unit [[buffer(0)]],
                      uint2 id [[thread_position_in_grid]]) {
    const float2 middle = float2(4 * id + 2);
    const float4x4 own = patch(now, middle);
    Match best = {0, difference(own, before, middle) - STILL};
    const float2 around[] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (int i = 0; i < 5; i++) {
        const float2 there = found.sample(pixels, float2(id / 2) + 0.5 + around[i]).xy / unit;
        best.look(there, i ? NEIGHBOUR : 0, own, before, middle);
    }
    best.step(own, before, middle);
    motion.write(float4(best.by * unit, best.cost, 0), id);
}

// On the frame itself, to parts of a pixel: along the slopes of the picture to where they meet (Lucas and Kanade), over 12
// by 12 pixels.
kernel void find_exactly(texture2d<float, access::write> motion [[texture(0)]],
                         texture2d<float, access::sample> now [[texture(1)]],
                         texture2d<float, access::sample> before [[texture(2)]],
                         texture2d<float, access::read> found [[texture(3)]],
                         uint2 id [[thread_position_in_grid]]) {
    const float2 middle = float2(8 * id + 4);
    float own[36];
    float2 slopes[36];
    // Without slopes nothing moves.
    float3 square(4, 0, 4);
    for (int i = 0; i < 36; i++) {
        const float2 at = middle + float2(2 * (i % 6) - 5, 2 * (i / 6) - 5);
        own[i] = 255 * now.sample(between, at).r;
        slopes[i] = 127.5 * float2(now.sample(between, at + float2(1, 0)).r - now.sample(between, at - float2(1, 0)).r,
                                   now.sample(between, at + float2(0, 1)).r - now.sample(between, at - float2(0, 1)).r);
        square += float3(slopes[i].x * slopes[i].x, slopes[i].x * slopes[i].y, slopes[i].y * slopes[i].y);
    }
    float2 there = found.read(id).xy, best = there;
    float least = INFINITY;
    // Two steps, and a last look at whether the second one was good.
    for (int step = 0; step < 3; step++) {
        float cost = 0;
        float2 sum = 0;
        for (int i = 0; i < 36; i++) {
            const float2 at = middle + there + float2(2 * (i % 6) - 5, 2 * (i / 6) - 5);
            const float off = own[i] - 255 * before.sample(between, at).r;
            cost += abs(off) / 36;
            // What is that far off belongs to something else.
            sum += slopes[i] * clamp(off, -12.0, 12.0);
        }
        if (cost >= least) {
            break;
        }
        least = cost;
        best = there;
        const float2 further(square.z * sum.x - square.y * sum.y, square.x * sum.y - square.y * sum.x);
        there += clamp(further / (square.x * square.z - square.y * square.y), -1.0, 1.0);
    }
    motion.write(float4(best, least, 0), id);
}

// ---- What is kept.

// At most this share of what is shown was there in the frame before.
constant float KEPT = 0.6;
// Where the picture differs from the frame before by less than the first, on average and in levels, all of that share. From
// the second on nothing: something else is there now.
constant float2 OTHER = float2(1.5, 4);
// By this share of the range around it may differ besides. The same edge never falls on the pixels in the same way twice.
constant float EDGES = 0.04;
// Something small that is new counts for nothing on average, however bright it is. So a pixel is also held against the three
// by three that were around its place before: if it lies outside of what they span by the first share of what is around it
// now, less is kept, and from the second share on nothing. A thin line that falls on the pixels in another way than before
// lies outside by half at most, a spark or a streak of rain by nearly all.
constant float2 OUTSIDE = float2(0.5, 0.8);
// What is around spans at least this many levels there. The noise of the console alone does.
constant float NOISE = 5;
// Where the pixels around span less than this many levels, the network changes nothing (FLAT in upscale.metal).
constant float FLAT = 3;

// The pixels around one, from -2 on and 2 * N of them each way, line by line. Metal gives each block of four as below left,
// below right, above right, above left.
template <int N>
struct Around {
    float p[2 * N][2 * N];

    Around(texture2d<float, access::sample> plane, float2 middle) {
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                const float4 block = plane.gather(pixels, middle + float2(2 * x - 1, 2 * y - 1));
                p[2 * y][2 * x] = block.w;
                p[2 * y][2 * x + 1] = block.z;
                p[2 * y + 1][2 * x] = block.x;
                p[2 * y + 1][2 * x + 1] = block.y;
            }
        }
    }
};

// How much to keep of what was at a place in the frame before. It must not differ by much from what is there now, on
// average over 6 by 6 pixels, and nothing small may be new in the middle of them. `range` is how far apart the darkest and
// the brightest of those are, in levels.
static float share_of(thread const Around<3> &own, texture2d<float, access::sample> before, float2 there, float range) {
    const float2 corner = floor(there), t = there - corner, last(before.get_width() - 1, before.get_height() - 1);
    if (any(there < 0) || any(there > last)) {
        return 0;
    }
    const Around<4> old(before, corner);
    float sum = 0;
    for (int y = 0; y < 6; y++) {
        for (int x = 0; x < 6; x++) {
            const float2 rows = mix(float2(old.p[y][x], old.p[y + 1][x]), float2(old.p[y][x + 1], old.p[y + 1][x + 1]), t.x);
            sum += abs(own.p[y][x] - mix(rows.x, rows.y, t.y));
        }
    }
    const float share = KEPT * (1 - smoothstep(OTHER.x, OTHER.y, 255 * sum / 36 - EDGES * range));
    if (share == 0) {
        return 0;
    }
    const int2 nearest = select(int2(0), int2(1), t >= 0.5);
    float outside = 0;
    // The two by two that the share is for, and those beside them: at twice the size they reach into each other.
    for (int y = 1; y < 5; y++) {
        for (int x = 1; x < 5; x++) {
            float least = INFINITY, most = -INFINITY, dark = INFINITY, light = -INFINITY;
            for (int i = 0; i < 9; i++) {
                const int down = y + i / 3 - 1, across = x + i % 3 - 1;
                const float was = old.p[down + nearest.y][across + nearest.x], is = own.p[down][across];
                least = min(least, was);
                most = max(most, was);
                dark = min(dark, is);
                light = max(light, is);
            }
            const float by = 255 * max(least - own.p[y][x], own.p[y][x] - most);
            outside = max(outside, by / max(255 * (light - dark), NOISE));
        }
    }
    return share * (1 - smoothstep(OUTSIDE.x, OUTSIDE.y, outside));
}

// For each two by two pixels of the frame: how far away in the frame before the same thing was, in pixels, and how much to
// keep of what was shown there. This needs nothing of the network, so it is done while that is at work.
kernel void find_kept(texture2d<float, access::write> places [[texture(0)]],
                      texture2d<float, access::sample> now [[texture(1)]],
                      texture2d<float, access::sample> before [[texture(2)]],
                      texture2d<float, access::read> motion [[texture(3)]],
                      uint2 id [[thread_position_in_grid]]) {
    const float2 here = float2(2 * id);
    const Around<3> own(now, here);
    float least = own.p[0][0], most = least;
    for (int i = 1; i < 36; i++) {
        least = min(least, own.p[i / 6][i % 6]);
        most = max(most, own.p[i / 6][i % 6]);
    }
    const float range = 255 * (most - least);
    float2 by = motion.read(id / 4).xy;
    float share = 0;
    if (range > FLAT) {
        share = share_of(own, before, here + by, range);
        // Letters stand still over a picture that moves, and share its cells.
        const float still = share < KEPT && any(by != 0) ? share_of(own, before, here, range) : 0;
        if (still > share) {
            share = still;
            by = 0;
        }
    }
    places.write(float4(by, share, 0), id);
}

// The shares in Catmull-Rom of the pixels at -1, 0, 1 and 2, for a place `t` after the one at 0. Their sum is one.
static float4 weights(float t) {
    return float4(((-0.5 * t + 1) * t - 0.5) * t,
                  (1.5 * t - 2.5) * t * t + 1,
                  ((-1.5 * t + 2) * t + 0.5) * t,
                  (0.5 * t - 0.5) * t * t);
}

// For each pixel of the frame the four of twice the size: what the network makes of them now, mixed with what was shown.
kernel void steady_luma(texture2d<float, access::write> steady [[texture(0)]],
                        texture2d<float, access::sample> fresh [[texture(1)]],
                        texture2d<float, access::sample> kept [[texture(2)]],
                        texture2d<float, access::read> places [[texture(3)]],
                        uint2 id [[thread_position_in_grid]]) {
    const float3 found = places.read(id / 2).xyz;
    const float share = found.z;
    if (share == 0) {
        const float4 block = fresh.gather(pixels, float2(2 * id + 1));
        steady.write(block.w, 2 * id);
        steady.write(block.z, 2 * id + uint2(1, 0));
        steady.write(block.x, 2 * id + uint2(0, 1));
        steady.write(block.y, 2 * id + 1);
        return;
    }
    // The four, and one more on each side of them.
    float own[4][4];
    for (int i = 0; i < 4; i++) {
        const int x = 2 * (i % 2), y = 2 * (i / 2);
        const float4 block = fresh.gather(pixels, float2(2 * id) + float2(x, y));
        own[y][x] = block.w;
        own[y][x + 1] = block.z;
        own[y + 1][x] = block.x;
        own[y + 1][x + 1] = block.y;
    }
    const float2 at = float2(2 * id) + 2 * found.xy, corner = floor(at), t = at - corner;
    const Around<3> old(kept, corner);
    const float4 across = weights(t.x), down = weights(t.y);
    // The four take the pixels at -1 to 2 around them, and for the second ones that is one further.
    float2 rows[5];
    for (int y = 0; y < 5; y++) {
        const float line[5] = {old.p[y + 1][1], old.p[y + 1][2], old.p[y + 1][3], old.p[y + 1][4], old.p[y + 1][5]};
        rows[y] = float2(dot(across, float4(line[0], line[1], line[2], line[3])),
                         dot(across, float4(line[1], line[2], line[3], line[4])));
    }
    for (uint i = 0; i < 4; i++) {
        const uint x = i % 2, y = i / 2;
        const float last = down.x * rows[y][x] + down.y * rows[y + 1][x] + down.z * rows[y + 2][x] + down.w * rows[y + 3][x];
        // It stays within what is around now, or things that have gone would leave a trail.
        float least = INFINITY, most = -INFINITY;
        for (uint j = 0; j < 9; j++) {
            const float value = own[y + j / 3][x + j % 3];
            least = min(least, value);
            most = max(most, value);
        }
        steady.write(mix(own[1 + y][1 + x], clamp(last, least, most), share), 2 * id + uint2(x, y));
    }
}
