// Images between two real frames where Apple's engine is too slow to make them at their size.
//
// Frames that are larger than it can make in time: its image of small copies is the base. Whatever it shows is looked for in the
// real frames, first where the motion leads to, and they take its place at their full size, but only where they look like it: a
// wrong place costs sharpness there and cannot tear the picture.
//
// Frames that follow each other too quickly for any image of it, and images that are near a real frame: `hybrid_carried` at the end.
//
// "Small" is the part of a frame inside the console's black margin at the size of Apple's image. All places and all motion
// are in pixels of it. What stands still, `hud`, is found by `still.metal` on the small copies.

struct Hybrid {
    float2 full;        // a frame, in pixels
    float2 from;        // where the part inside the margin starts in it, even
    float2 size;        // and how large that is, even
    float2 small;
    float2 first, last; // what of the small size is picture: not the black bars of a film, nor a margin that is still there
    float phase;        // when the image is, from 0 to 1
    float strength;     // 1 shows generated images as they are, 0 the nearest real frame
    float sharp;        // of the filter that moves a real frame by parts of a pixel, see `hybrid_shares`
};

constexpr sampler hybrid_linear(coord::normalized, filter::linear, address::clamp_to_edge);
constexpr sampler hybrid_nearest(coord::normalized, filter::nearest, address::clamp_to_edge);

static bool hybrid_outside(float2 p, constant Hybrid &h) {
    return any(p < h.first) || any(p > h.last);
}

static float2 hybrid_flow(texture2d<float> flow, float2 p, constant Hybrid &h) {
    return flow.sample(hybrid_linear, p / h.small).rg;
}

constexpr sampler hybrid_pixels(coord::pixel, filter::nearest, address::clamp_to_edge);

// How much each of four pixels in a row counts for a place `t` after the second one. `a` is -0.5 for Catmull-Rom, and less is
// sharper.
static float4 hybrid_shares(float t, float a) {
    float r = 1.0 - t;
    float2 far = a * float2(t * r * r, r * t * t);
    float w = 1.0 + t * t * ((a + 2.0) * t - (a + 3.0));
    return float4(far.x, w, 1.0 - far.x - w - far.y, far.y);
}

// A cubic filter that stays in the range of the 16 pixels it looks at, so that nothing gets a halo, also not from what is added to
// it. `p` in pixels of the texture, centres at one half.
static float hybrid_cubic(texture2d<float> in, float2 p, float2 size, float a, float more = 0.0) {
    float2 corner = floor(p - 0.5), t = p - 0.5 - corner;
    // Four blocks of four pixels, each below left, below right, above right, above left.
    float4 q = in.gather(hybrid_pixels, corner), r = in.gather(hybrid_pixels, corner + float2(2.0, 0.0));
    float4 u = in.gather(hybrid_pixels, corner + float2(0.0, 2.0)), v = in.gather(hybrid_pixels, corner + 2.0);
    float4x4 rows(float4(q.wz, r.wz), float4(q.xy, r.xy), float4(u.wz, v.wz), float4(u.xy, v.xy));
    float4 least = min(min(q, r), min(u, v)), most = max(max(q, r), max(u, v));
    return clamp(dot(hybrid_shares(t.x, a) * rows, hybrid_shares(t.y, a)) + more, min(min(least.x, least.y), min(least.z, least.w)),
                 max(max(most.x, most.y), max(most.z, most.w)));
}

// For the base, whose pixels are larger than those of the image.
constant float HYBRID_SHARP = -0.85;

static float hybrid_catmull(float d) {
    d = abs(d);
    return d < 1.0 ? 1.0 + d * d * (-2.5 + 1.5 * d) : d < 2.0 ? 2.0 + d * (-4.0 + d * (2.5 - 0.5 * d)) : 0.0;
}

// ---- Once per real frame

// One plane of the part inside the margin at the small size, with a Catmull-Rom as wide as the step, first across and then down.
// The margin must stay out: Apple's step pulls black lines into the picture from it. The filter stays in the range of the pixels
// that count most, or a dark gap in bright letters would come out darker than it is, in generated images only.
struct HybridTaps {
    float middle, step, first, last;        // in pixels of what is read
};

// Around which pixels one of the `count` pixels of the copy is made, along one axis.
static HybridTaps hybrid_taps(uint at, uint count, float from, float size) {
    float step = size / float(count), middle = from + (float(at) + 0.5) * step - 0.5;
    // In a smaller picture of the frame the margin may end within a pixel, which is then left out as well.
    return {middle, step, ceil(from - 0.01), floor(from + size + 0.01) - 1.0};
}

kernel void hybrid_across(texture2d<float, access::read> in [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
                          constant Hybrid &h [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    // Chroma has half the pixels.
    float plane = float(in.get_width()) / h.full.x;
    HybridTaps t = hybrid_taps(at.x, out.get_width(), h.from.x * plane, h.size.x * plane);
    float4 sum = 0.0, least = 1.0, most = 0.0;
    float all = 0.0;
    for (float x = ceil(t.middle - 2.0 * t.step); x < t.middle + 2.0 * t.step; x += 1.0) {
        float w = hybrid_catmull((x - t.middle) / t.step);
        float4 v = in.read(uint2(uint(clamp(x, t.first, t.last)), at.y));
        sum += w * v;
        if (abs(x - t.middle) < t.step) least = min(least, v), most = max(most, v);
        all += w;
    }
    out.write(clamp(sum / all, least, most), at);
}

kernel void hybrid_down(texture2d<float, access::read> in [[texture(0)]],
                        texture2d<float, access::write> out [[texture(1)]],
                        constant Hybrid &h [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    float plane = float(in.get_height()) / h.full.y;
    HybridTaps t = hybrid_taps(at.y, out.get_height(), h.from.y * plane, h.size.y * plane);
    float4 sum = 0.0, least = 1.0, most = 0.0;
    float all = 0.0;
    for (float y = ceil(t.middle - 2.0 * t.step); y < t.middle + 2.0 * t.step; y += 1.0) {
        float w = hybrid_catmull((y - t.middle) / t.step);
        float4 v = in.read(uint2(at.x, uint(clamp(y, t.first, t.last))));
        sum += w * v;
        if (abs(y - t.middle) < t.step) least = min(least, v), most = max(most, v);
        all += w;
    }
    out.write(clamp(sum / all, least, most), at);
}

// Luma as large as the motion is worked on.
kernel void hybrid_guide(texture2d<float> luma [[texture(0)]],
                         texture2d<float, access::write> out [[texture(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(out.get_width(), out.get_height()), u = (float2(at) + 0.5) / size;
    float sum = 0.0;
    for (int i = 0; i < 4; i++) {
        sum += luma.sample(hybrid_linear, u + float2(i & 1 ? 0.25 : -0.25, i & 2 ? 0.25 : -0.25) / size).r;
    }
    out.write(sum / 4.0, at);
}

// ---- Once per pair

// How vectors for the cells of a frame are to be read, in pixels of the small size.
struct HybridCells {
    float2 from;        // where the first cell starts
    float2 cell;        // how large a cell is
    float2 unit;        // and a vector of length 1
};

// How unlike a patch of `size` around `x` is to the one in the other frame that `v` leads to: the mean difference of 36 places.
static float hybrid_unlike(texture2d<float> own, texture2d<float> other, float2 x, float2 size, float2 v, constant Hybrid &h) {
    float sum = 0.0;
    for (int k = 0; k < 36; k++) {
        float2 p = x + (float2(k % 6, k / 6) - 2.5) / 5.0 * size;
        sum += abs(own.sample(hybrid_linear, p / h.small).r - other.sample(hybrid_linear, (p + v) / h.small).r);
    }
    return sum / 36.0;
}

// ---- Once per pair, without Apple's motion: the vectors of the hardware point here and there where there is little to see

// rg: the vector, now in pixels of the small size: of the cells in this place the one whose patch in the other frame is most alike.
// b: how much there is to see here, from 0 to 1. Only what changes in every direction tells where it was.
kernel void hybrid_weigh(texture2d<float> flow [[texture(0)]],
                         texture2d<float> own [[texture(1)]],
                         texture2d<float> other [[texture(2)]],
                         texture2d<float, access::write> out [[texture(3)]],
                         constant Hybrid &h [[buffer(0)]],
                         constant HybridCells &how [[buffer(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    // How many cells of the hardware's motion one of these is wide.
    int many = max(int(round(float(flow.get_width()) / float(out.get_width()))), 1);
    int2 end = int2(int(flow.get_width()) - 1, int(flow.get_height()) - 1);
    float2 size = how.cell * float(many), middle = how.from + (float2(at) + 0.5) * size, d = size / 8.0, best = 0.0;
    float least = 1e9, across = 0.0, down = 0.0, both = 0.0;
    for (int i = 0; i < many * many; i++) {
        float2 v = flow.read(uint2(min(int2(int(at.x) * many + i % many, int(at.y) * many + i / many), end))).rg * how.unit;
        float cost = many > 1 ? hybrid_unlike(own, other, middle, size, v, h) : 0.0;
        if (cost < least) {
            least = cost;
            best = v;
        }
    }
    for (int k = 0; k < 64; k++) {
        float2 x = middle + (float2(k % 8, k / 8) - 3.5) * d;
        float gx = own.sample(hybrid_linear, (x + float2(d.x, 0.0)) / h.small).r - own.sample(hybrid_linear, (x - float2(d.x, 0.0)) / h.small).r;
        float gy = own.sample(hybrid_linear, (x + float2(0.0, d.y)) / h.small).r - own.sample(hybrid_linear, (x - float2(0.0, d.y)) / h.small).r;
        across += gx * gx / 64.0;
        down += gy * gy / 64.0;
        both += gx * gy / 64.0;
    }
    float weakest = 0.5 * (across + down) - length(float2(0.5 * (across - down), both)), seen = sqrt(max(weakest, 0.0));
    out.write(float4(best, seen / (seen + 0.02), 0.0), at);
}

// One step towards one motion for what belongs together: out of the vectors of a cell and those around it, and their mean, the one whose
// patch is most alike and that is nearest to the others. Another thing beside it may move as it likes, that costs no more than so much.
kernel void hybrid_calm(texture2d<float> flow [[texture(0)]],
                        texture2d<float> own [[texture(1)]],
                        texture2d<float> other [[texture(2)]],
                        texture2d<float, access::write> out [[texture(3)]],
                        constant Hybrid &h [[buffer(0)]],
                        constant HybridCells &how [[buffer(1)]],
                        uint2 at [[thread_position_in_grid]]) {
    int2 end = int2(int(flow.get_width()) - 1, int(flow.get_height()) - 1);
    float2 middle = how.from + (float2(at) + 0.5) * how.cell;
    float pixel = h.small.x / 1920.0, all = 0.0, wide = 0.0;
    float2 mean = 0.0, far = 0.0;
    float4 near[9];
    for (int k = 0; k < 25; k++) {
        int2 d = int2(k % 5 - 2, k / 5 - 2);
        float4 f = flow.read(uint2(clamp(int2(int(at.x) + d.x, int(at.y) + d.y), int2(0, 0), end)));
        float w = (f.b + 0.02) * exp(-float(d.x * d.x + d.y * d.y) / 4.0);
        far += w * f.xy;
        wide += w;
        if (abs(d.x) < 2 && abs(d.y) < 2) {
            near[(d.y + 1) * 3 + d.x + 1] = f;
            mean += w * f.xy;
            all += w;
        }
    }
    float2 best = near[4].xy;
    float least = 1e9;
    for (int i = 0; i < 15; i++) {
        float2 v = i < 9 ? near[i].xy : i == 9 ? mean / all : i == 10 ? far / wide
            : flow.read(uint2(clamp(int2(int(at.x) + (i == 11 ? 3 : i == 12 ? -3 : 0), int(at.y) + (i == 13 ? 3 : i == 14 ? -3 : 0)), int2(0, 0), end))).xy;
        float alone = 0.0, sum = 0.0;
        for (int k = 0; k < 9; k++) {
            if (k == 4) continue;
            float w = near[k].b + 0.02;
            alone += w * min(length(v - near[k].xy) / pixel, 6.0);
            sum += w;
        }
        float cost = hybrid_unlike(own, other, middle, how.cell, v, h) + 0.003 * alone / sum;
        if (cost < least) {
            least = cost;
            best = v;
        }
    }
    out.write(float4(best, near[4].b, 0.0), at);
}

// The motion from B to A at the size of the guide. First the vectors are mixed smoothly between the cells, and cells as bright as
// the place count more. Then out of this vector and those of the nine cells around, the one is taken whose patch in the other
// frame is most alike.
kernel void hybrid_refine(texture2d<float> flow [[texture(0)]],
                          texture2d<float> own [[texture(1)]],
                          texture2d<float> other [[texture(2)]],
                          texture2d<float, access::write> out [[texture(3)]],
                          constant Hybrid &h [[buffer(0)]],
                          constant HybridCells &how [[buffer(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(out.get_width(), out.get_height()), grid = float2(flow.get_width(), flow.get_height());
    float2 p = float2(at) + 0.5, cells = (p / size * h.small - how.from) / how.cell;
    float2 place = cells - 0.5, corner = floor(place), f = place - corner;
    float here = own.read(at).r;
    float2 sum = 0.0;
    float all = 0.0;
    for (int y = -1; y <= 2; y++) {
        for (int x = -1; x <= 2; x++) {
            float2 c = (corner + float2(x, y) + 0.5) / grid, d = abs(f - float2(x, y));
            float2 far = (2.0 - d) * (2.0 - d) * (2.0 - d) / 6.0, close = 2.0 / 3.0 - d * d + d * d * d / 2.0;
            float2 b = select(select(float2(0.0), far, d < 2.0), close, d < 1.0);
            float light = (own.sample(hybrid_linear, (c * grid * how.cell + how.from) / h.small).r - here) / 0.2;
            float w = b.x * b.y * (exp(-light * light) + 0.001);
            sum += w * flow.sample(hybrid_nearest, c).rg;
            all += w;
        }
    }
    float2 best = sum / all * how.unit, mine = floor(cells) + 0.5;
    float least = 1e9;
    for (int i = -1; i < 9; i++) {
        float2 v = best;
        // Another vector has to be clearly better than the smooth one.
        float cost = 0.0;
        if (i >= 0) {
            v = flow.sample(hybrid_nearest, (mine + float2(i % 3 - 1, i / 3 - 1)) / grid).rg * how.unit;
            cost = 0.004;
        }
        for (int k = 0; k < 9; k++) {
            float2 u = (p + float2(k % 3 - 1, k / 3 - 1)) / size;
            cost += abs(own.sample(hybrid_linear, u).r - other.sample(hybrid_linear, u + v / h.small).r) / 9.0;
        }
        if (cost < least) {
            least = cost;
            best = v;
        }
    }
    out.write(float4(best, 0.0, 0.0), at);
}

// The motion from A to B out of that from B to A: where in B is what is here in A? The places around where the first guess leads
// each give one, and the one whose patch is most alike counts. What only A shows finds nothing, and `hybrid_carry` notices.
kernel void hybrid_turn(texture2d<float> back [[texture(0)]],
                        texture2d<float> own [[texture(1)]],
                        texture2d<float> other [[texture(2)]],
                        texture2d<float, access::write> out [[texture(3)]],
                        constant Hybrid &h [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(out.get_width(), out.get_height()), p = float2(at) + 0.5, x = p / size * h.small;
    float2 first = -hybrid_flow(back, x, h), best = first;
    float least = 1e9;
    for (int i = 0; i < 9; i++) {
        float2 v = -hybrid_flow(back, x + first + float2(i % 3 - 1, i / 3 - 1) * 12.0, h);
        v = -hybrid_flow(back, x + v, h);
        float2 e = v + hybrid_flow(back, x + v, h);
        float cost = (i == 4 ? 0.0 : 0.004) + 0.004 * min(length(e), 8.0);
        for (int k = 0; k < 9; k++) {
            float2 u = (p + float2(k % 3 - 1, k / 3 - 1)) / size;
            cost += abs(own.sample(hybrid_linear, u).r - other.sample(hybrid_linear, u + v / h.small).r) / 9.0;
        }
        if (cost < least) {
            least = cost;
            best = v;
        }
    }
    out.write(float4(best, 0.0, 0.0), at);
}

// ---- Once per image

// Sums per place of the field: weight, motion (2), and how much of it is seen in A and in B.
constant int HYBRID_SUMS = 5;

static void hybrid_add(device atomic_float *sums, int2 field, float2 at, thread const float (&v)[5]) {
    float2 corner = floor(at - 0.5), f = at - 0.5 - corner;
    for (int i = 0; i < 4; i++) {
        int2 p = int2(corner) + int2(i & 1, i >> 1);
        if (any(p < 0) || any(p >= field)) {
            continue;
        }
        float share = (i & 1 ? f.x : 1.0 - f.x) * (i >> 1 ? f.y : 1.0 - f.y);
        for (int k = 0; k < HYBRID_SUMS; k++) {
            atomic_fetch_add_explicit(&sums[(p.y * field.x + p.x) * HYBRID_SUMS + k], share * v[k], memory_order_relaxed);
        }
    }
}

kernel void hybrid_clear(texture2d<float> motion [[texture(0)]],
                         device float *sums [[buffer(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    for (int k = 0; k < HYBRID_SUMS; k++) {
        sums[(at.y * motion.get_width() + at.x) * HYBRID_SUMS + k] = 0.0;
    }
}

// Carries each place of both frames along its motion to the time of the image. What both frames show counts far more than
// what is hidden in one of them.
kernel void hybrid_carry(texture2d<float> forward [[texture(0)]],
                         texture2d<float> backward [[texture(1)]],
                         texture2d<float> guide_a [[texture(2)]],
                         texture2d<float> guide_b [[texture(3)]],
                         texture2d<float> hud [[texture(4)]],
                         constant Hybrid &h [[buffer(0)]],
                         device atomic_float *sums [[buffer(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    int2 field = int2(forward.get_width(), forward.get_height());
    float2 cell = h.small / float2(field), p = (float2(at) + 0.5) * cell;
    float moves = 1.02 - hud.sample(hybrid_linear, p / h.small).r;
    for (int from_b = 0; from_b < 2; from_b++) {
        float2 v = from_b ? backward.read(at).rg : forward.read(at).rg, to = p + v;
        // There and back again leads to the start, if the place is seen in both.
        float2 e = v + (from_b ? hybrid_flow(forward, to, h) : hybrid_flow(backward, to, h));
        float seen = hybrid_outside(to, h) ? 0.0 : exp(-dot(e, e) / (0.01 * dot(v, v) + 1.2));
        float here = from_b ? guide_b.read(at).r : guide_a.read(at).r;
        float there = (from_b ? guide_a : guide_b).sample(hybrid_linear, to / h.small).r;
        float light = (here - there) / 0.1, sure = seen * (0.2 + exp(-light * light));
        float w = (0.0004 + sure * sure) * moves;
        float2 way = from_b ? -v : v;
        float share = from_b ? 1.0 - h.phase : h.phase;
        const float values[5] = {w, w * way.x, w * way.y, from_b ? w * seen : w, from_b ? w : w * seen};
        hybrid_add(sums, field, (p + share * v) / cell, values);
    }
}

// The motion at the time of the image: the mean of what was carried there, from further away where nothing came. There is one
// for the whole neighbourhood and no choice, so the picture may bend at the edge of what moves, but cannot jump.
kernel void hybrid_field(texture2d<float, access::write> out [[texture(0)]],
                         device const float *sums [[buffer(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    int2 field = int2(out.get_width(), out.get_height());
    float v[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            int2 p = int2(at) + int2(x, y);
            if (any(p < 0) || any(p >= field)) {
                continue;
            }
            float r = float(x * x + y * y), w = exp(-r / 2.88) + 0.002 * exp(-r / 12.0);
            for (int k = 0; k < HYBRID_SUMS; k++) {
                v[k] += w * sums[(p.y * field.x + p.x) * HYBRID_SUMS + k];
            }
        }
    }
    float n = 1.0 / max(v[0], 1e-9);
    out.write(float4(v[1], v[2], v[3], v[4]) * n, at);
}

// How the picture around a place moves as a whole: the mean of what was carried there, over a tenth of its width. What both frames show counts
// most, so vectors that go here and there on weak texture do not. It is for where the finer motion cannot be believed.
kernel void hybrid_coarse(texture2d<float, access::write> out [[texture(0)]],
                          device const float *sums [[buffer(1)]],
                          constant uint2 &field [[buffer(2)]],
                          uint2 at [[thread_position_in_grid]]) {
    float2 step = float2(field) / float2(out.get_width(), out.get_height()), middle = (float2(at) + 0.5) * step;
    float2 sum = 0.0;
    float all = 0.0;
    for (int y = -10; y <= 10; y++) {
        for (int x = -10; x <= 10; x++) {
            float2 d = float2(x, y) / 5.0;
            int2 p = int2(floor(middle + d * step));
            if (any(p < 0) || any(p >= int2(field))) continue;
            device const float *v = sums + (p.y * int(field.x) + p.x) * HYBRID_SUMS;
            float w = exp(-dot(d, d)), much = min(v[0], 4.0);
            // The mean of a cell on which more came together counts no more than another.
            sum += w * much / max(v[0], 1e-9) * float2(v[1], v[2]);
            all += w * much;
        }
    }
    out.write(float4(sum / max(all, 1e-9), all, 0.0), at);
}

// Where in A and in B the place `x` of the image is, and how much each of them counts.
struct HybridLooks {
    float2 in_a, in_b;
    float a, b;
};

static HybridLooks hybrid_looks(texture2d<float> field, texture2d<float> hud, float2 x, constant Hybrid &h) {
    float4 f = field.sample(hybrid_linear, x / h.small);
    HybridLooks l;
    l.in_a = x - h.phase * f.xy;
    l.in_b = x + (1.0 - h.phase) * f.xy;
    // What is HUD in a real frame did not move from there.
    l.a = ((1.0 - h.phase) * f.z + 1e-4) * (hybrid_outside(l.in_a, h) ? 0.01 : 1.0) * (1.02 - hud.sample(hybrid_linear, l.in_a / h.small).r);
    l.b = (h.phase * f.w + 1e-4) * (hybrid_outside(l.in_b, h) ? 0.01 : 1.0) * (1.02 - hud.sample(hybrid_linear, l.in_b / h.small).r);
    float all = l.a + l.b;
    l.a /= all;
    l.b /= all;
    l.in_a = clamp(l.in_a, h.first + 1.0, h.last - 1.0);
    l.in_b = clamp(l.in_b, h.first + 1.0, h.last - 1.0);
    return l;
}

// Which of the two carried frames makes a place: the nearer one, as long as it shows it. Their mean would be softer than either,
// and an image that is softer than the real frames around it makes the picture shimmer. 0 is A, 1 is B.
static float hybrid_which(HybridLooks l, constant Hybrid &h) {
    return h.phase > 0.5 ? 1.0 - smoothstep(0.6, 0.95, l.a) : smoothstep(0.6, 0.95, l.b);
}

// ---- Once per image of Apple's: where in the real frames the places of it are. It is right more often than its motion.

// How far apart the places of a patch are that is compared, in pixels of the small size. A patch is 25 of them.
constant float HYBRID_APART = 3.0;
constant float HYBRID_SAME = 0.003;     // a patch that differs by no more is as good as the same: so much is noise
constant float HYBRID_NEAR = 0.1;       // ways that differ by no more are one, in pixels

// Nine that are spread over it come first, see `hybrid_apart`.
constant int HYBRID_FIRST = 9;
constant int HYBRID_PLACES[25] = {0, 2, 4, 10, 12, 14, 20, 22, 24, 1, 3, 5, 6, 7, 8, 9, 11, 13, 15, 16, 17, 18, 19, 21, 23};

static float2 hybrid_beside(int i) {
    return (float2(HYBRID_PLACES[i] % 5, HYBRID_PLACES[i] / 5) - 2.0) * HYBRID_APART;
}

static void hybrid_patch(texture2d<float> in, float2 x, thread float (&patch)[25], constant Hybrid &h) {
    for (int i = 0; i < 25; i++) patch[i] = in.sample(hybrid_linear, (x + hybrid_beside(i)) / h.small).r;
}

static float hybrid_difference(thread const float (&e)[25], float off, int count) {
    float sum = 0.0;
    off /= float(count);
    for (int i = 0; i < count; i++) sum += abs(e[i] - off);
    return sum / float(count) + 0.3 * abs(off);
}

// How unlike a patch of the base is to the one around `x` in a real frame. Light that is off as a whole counts less than what is
// different in it. Most candidates are so much worse than `least` that the first places show it, and the others are not asked.
static float hybrid_apart(texture2d<float> real, float2 x, thread const float (&base)[25], constant Hybrid &h, float least) {
    float e[25], off = 0.0;
    for (int i = 0; i < 25; i++) {
        if (i == HYBRID_FIRST) {
            float part = hybrid_difference(e, off, HYBRID_FIRST);
            if (part > 1.5 * least + 0.004) return part;
        }
        e[i] = real.sample(hybrid_linear, (x + hybrid_beside(i)) / h.small).r - base[i];
        off += e[i];
    }
    return hybrid_difference(e, off, 25);
}

// From each cell of the base to its place in A (rg) and in B (ba): as the picture around it moves, as the motion says, or not at all.
kernel void hybrid_meet(texture2d<float> luma_a [[texture(0)]],
                        texture2d<float> luma_b [[texture(1)]],
                        texture2d<float> base [[texture(2)]],
                        texture2d<float> field [[texture(3)]],
                        texture2d<float> coarse [[texture(4)]],
                        texture2d<float, access::write> out [[texture(5)]],
                        constant Hybrid &h [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    float2 cell = h.small / float2(out.get_width(), out.get_height()), x = (float2(at) + 0.5) * cell, around = 0.0;
    float patch[25];
    hybrid_patch(base, x, patch, h);
    for (int i = 0; i < 25; i++) around += hybrid_flow(field, x + (float2(i % 5, i / 5) - 2.0) * cell, h) / 25.0;
    float2 ways[4] = {coarse.sample(hybrid_linear, x / h.small).rg, around, hybrid_flow(field, x, h), float2(0.0)};
    float2 found[2];
    for (int of_b = 0; of_b < 2; of_b++) {
        texture2d<float> real = of_b ? luma_b : luma_a;
        float part = of_b ? 1.0 - h.phase : -h.phase, least = 1e9;
        for (int i = 0; i < 4; i++) {
            float cost = hybrid_apart(real, x + part * ways[i], patch, h, least) + (i == 0 ? 0.0 : i == 1 ? 0.0005 : 0.0015);
            if (cost < least) least = cost, found[of_b] = part * ways[i];
        }
    }
    out.write(float4(found[0], found[1]), at);
}

// One step closer: out of the ways of the cells around and those a little beside its own the one that is most like the base and
// nearest to those of the others. In weak texture, what goes its own way comes out bent.
kernel void hybrid_closer(texture2d<float> luma_a [[texture(0)]],
                          texture2d<float> luma_b [[texture(1)]],
                          texture2d<float> base [[texture(2)]],
                          texture2d<float> from [[texture(3)]],
                          texture2d<float, access::write> out [[texture(4)]],
                          constant Hybrid &h [[buffer(0)]],
                          constant float &step [[buffer(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    int2 end = int2(int(from.get_width()) - 1, int(from.get_height()) - 1);
    float2 cell = h.small / float2(out.get_width(), out.get_height()), x = (float2(at) + 0.5) * cell;
    float patch[25];
    hybrid_patch(base, x, patch, h);
    float4 near[9];
    for (int i = 0; i < 9; i++) near[i] = from.read(uint2(clamp(int2(at) + int2(i % 3 - 1, i / 3 - 1), int2(0), end)));
    float2 found[2];
    for (int of_b = 0; of_b < 2; of_b++) {
        texture2d<float> real = of_b ? luma_b : luma_a;
        float2 ways[9], mean = 0.0;
        for (int i = 0; i < 9; i++) ways[i] = of_b ? near[i].zw : near[i].xy, mean += ways[i] / 9.0;
        float least = 1e9;
        // Its own, those of the others, their mean, and the eight around its own. Where there is nothing left to find, the first is enough.
        for (int i = 0; i < 18 && (i == 0 || least > HYBRID_SAME); i++) {
            float2 v = i == 0 ? ways[4] : i < 9 ? ways[i <= 4 ? i - 1 : i] : mean;
            if (i > 9) v = ways[4] + step * float2(i < 13 ? -1.0 : i < 15 ? 0.0 : 1.0, i == 10 || i == 13 || i == 15 ? -1.0 : i == 11 || i == 16 ? 0.0 : 1.0);
            // The whole neighbourhood goes the same way more often than not.
            else if (i > 0 && length(v - ways[4]) < HYBRID_NEAR) continue;
            float alone = 0.0;
            for (int k = 0; k < 9; k++) alone += k == 4 ? 0.0 : min(length(v - ways[k]), 6.0) / 8.0;
            float cost = hybrid_apart(real, x + v, patch, h, least) + 0.003 * alone;
            if (cost < least) least = cost, found[of_b] = v;
        }
    }
    out.write(float4(found[0], found[1]), at);
}

// At half the small size: `ways`, from each place of the image to A (rg) and to B (ba), and `which` of the two makes it, 0 is A.
// r: how far that one can be believed, because it shows what the base shows. gba: how much brighter and of another colour it is there
// in the base. Light may change from one frame to the next, and then that of one of them would show as a patch.
kernel void hybrid_believe(texture2d<float> luma_a [[texture(0)]],
                           texture2d<float> chroma_a [[texture(1)]],
                           texture2d<float> luma_b [[texture(2)]],
                           texture2d<float> chroma_b [[texture(3)]],
                           texture2d<float> base_luma [[texture(4)]],
                           texture2d<float> base_chroma [[texture(5)]],
                           texture2d<float> field [[texture(6)]],
                           texture2d<float> hud [[texture(7)]],
                           texture2d<float> found [[texture(8)]],
                           texture2d<float, access::write> out [[texture(9)]],
                           texture2d<float, access::write> ways [[texture(10)]],
                           texture2d<float, access::write> which [[texture(11)]],
                           constant Hybrid &h [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 x = float2(at) * 2.0 + 1.0, u = x / h.small, grid = float2(found.get_width(), found.get_height());
    float patch[9], mean = 0.0, seen = 0.0;
    for (int i = 0; i < 9; i++) {
        patch[i] = base_luma.sample(hybrid_linear, (x + float2(i % 3 - 1, i / 3 - 1) * 1.5) / h.small).r;
        mean += patch[i] / 9.0;
    }
    for (int i = 0; i < 9; i++) seen += abs(patch[i] - mean) / 9.0;
    // Where the motion changes much from one place to the next, what it carries is bent, and in weak texture the light does not tell.
    float2 motion = hybrid_flow(field, x, h), g = h.small / float2(field.get_width(), field.get_height());
    float2 across = hybrid_flow(field, x + float2(g.x, 0.0), h) - hybrid_flow(field, x - float2(g.x, 0.0), h);
    float2 down = hybrid_flow(field, x + float2(0.0, g.y), h) - hybrid_flow(field, x - float2(0.0, g.y), h);
    float bent = smoothstep(0.3, 0.8, max(length(across) / g.x, length(down) / g.y));
    // The way between the four cells around is right within a thing that moves, and at its edge that of one of them.
    float4 between = found.sample(hybrid_linear, u);
    float2 corner = floor(u * grid - 0.5), tint = base_chroma.sample(hybrid_linear, u).rg, way[2], colour[2];
    float light[2], cost[2], wrong[2];
    for (int of_b = 0; of_b < 2; of_b++) {
        texture2d<float> real = of_b ? luma_b : luma_a;
        float least = 1e9, unlike = 0.0;
        for (int k = 0; k < 6; k++) {
            float2 v = of_b ? between.zw : between.xy;
            float more = 0.0;
            if (k == 1) {
                v = (of_b ? 1.0 - h.phase : -h.phase) * motion;
                more = 0.005 + 0.02 * bent;
            } else if (k > 1) {
                float4 f = found.sample(hybrid_nearest, (corner + float2((k - 2) & 1, (k - 2) >> 1) + 0.5) / grid);
                v = of_b ? f.zw : f.xy;
                more = 0.01;
            }
            // Within a thing that moves all of them are the same.
            if (k > 0 && length(v - (of_b ? between.zw : between.xy)) < HYBRID_NEAR) continue;
            float2 to = x + v;
            float e[9], off = 0.0, sum = 0.0;
            for (int i = 0; i < 9; i++) {
                e[i] = patch[i] - real.sample(hybrid_linear, (to + float2(i % 3 - 1, i / 3 - 1) * 1.5) / h.small).r;
                off += e[i] / 9.0;
            }
            for (int i = 0; i < 9; i++) sum += abs(e[i] - off) / 9.0;
            // What is HUD in a real frame did not move from there, and the margin shows nothing.
            float not_it = hybrid_outside(to, h) ? 1.0 : hud.sample(hybrid_linear, to / h.small).r * smoothstep(0.5, 2.0, length(v));
            float all = sum + 0.3 * abs(off) + 0.2 * not_it + more;
            if (all < least) {
                least = all;
                way[of_b] = v;
                light[of_b] = off;
                unlike = sum + not_it;
            }
        }
        cost[of_b] = least;
        colour[of_b] = tint - (of_b ? chroma_b : chroma_a).sample(hybrid_linear, (x + way[of_b]) / h.small).rg;
        // Fine things that are off by a part of a pixel differ, too, the more the more there is to see.
        wrong[of_b] = max(smoothstep(0.05, 0.125, abs(light[of_b])), smoothstep(1.0, 2.0, unlike / (0.015 + 0.8 * seen)));
        wrong[of_b] = max(wrong[of_b], smoothstep(0.03, 0.08, max(abs(colour[of_b].x), abs(colour[of_b].y))));
    }
    // The nearer frame, unless the other one is more like the base.
    int near = h.phase > 0.5 ? 1 : 0, far = 1 - near;
    float other = smoothstep(0.0, 0.01, cost[near] + 0.03 * wrong[near] - 1.3 * (cost[far] + 0.03 * wrong[far]) - 0.004);
    float of_b = near == 1 ? 1.0 - other : other;
    int taken = of_b > 0.5 ? 1 : 0;
    ways.write(float4(way[0], way[1]), at);
    which.write(float4(of_b), at);
    out.write(float4(1.0 - wrong[taken], mix(light[0], light[1], of_b), mix(colour[0], colour[1], of_b)), at);
}

// For ways that were found: where one place comes from here and the next one from there, the picture has a cut, and that is not believed.
kernel void hybrid_whole(texture2d<float> in [[texture(0)]],
                         texture2d<float> ways [[texture(1)]],
                         texture2d<float, access::read> which [[texture(2)]],
                         texture2d<float, access::write> out [[texture(3)]],
                         uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(in.get_width(), in.get_height()), u = (float2(at) + 0.5) / size;
    float2 x = float2(0.75, 0.0) / size, y = float2(0.0, 0.75) / size;
    float4 across = ways.sample(hybrid_linear, u + x) - ways.sample(hybrid_linear, u - x);
    float4 down = ways.sample(hybrid_linear, u + y) - ways.sample(hybrid_linear, u - y);
    float2 jump = max(float2(length(across.xy), length(across.zw)), float2(length(down.xy), length(down.zw)));
    float4 v = in.sample(hybrid_linear, u);
    v.r *= 1.0 - smoothstep(1.5, 3.0, mix(jump.x, jump.y, which.read(at).r));
    out.write(v, at);
}

// A border around what is not believed, and a soft way there: a hard one would show as a line. `share` of the places around has to be believed
// for some of it and for all. For ways that were found that is less, because what is wrong there for a pixel or two by itself is noise.
kernel void hybrid_soften(texture2d<float> in [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
                          constant float2 &share [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(in.get_width(), in.get_height()), u = (float2(at) + 0.5) / size;
    float sum = 0.0, all = 0.0;
    float3 light = 0.0;
    for (int y = -2; y < 2; y++) {
        for (int x = -2; x < 2; x++) {
            float2 d = float2(x, y) * 2.0 + 1.0;
            float w = exp(-dot(d, d) / 6.4);
            float4 v = in.sample(hybrid_linear, u + d / size);
            sum += w * v.r;
            all += w;
            // The light of what is not believed says nothing.
            light += w * v.r * float3(v.g, v.b, v.a);
        }
    }
    light = light / max(sum, 0.001);
    out.write(float4(smoothstep(share.x, share.y, sum / all), light.x, light.y, light.z), at);
}

// Where Apple's engine was given frames with their margin, its picture goes on there, and the real one takes its place.
kernel void hybrid_margin(texture2d<float, access::read> luma [[texture(0)]],
                          texture2d<float, access::read> chroma [[texture(1)]],
                          texture2d<float, access::write> to_luma [[texture(2)]],
                          texture2d<float, access::write> to_chroma [[texture(3)]],
                          constant Inside &given [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    if (is_inside(at * 2, given)) return;
    to_chroma.write(chroma.read(at), at);
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        to_luma.write(luma.read(p), p);
    }
}

// How much of B is in what stands still. Mostly it is the same in both. If the light changed, or the scene that shines through, it is
// in between, but a symbol that turns into another one is one of them.
static float hybrid_later(float a, float b, constant Hybrid &h) {
    return mix(h.phase, h.phase > 0.5 ? 1.0 : 0.0, smoothstep(0.094, 0.251, abs(b - a)));
}

// The base at a place of the image, as sharp as the real frames around it: enlarged as it is, it would be softer. Only what is
// wider than a pixel is made stronger, because the interpolation leaves a fine mesh at the edges of quick things. What is picture
// ends at `first` and `last`. The filter reaches two pixels further, where the bars of a film would darken it, so along that edge
// a smaller one stands in.
static float hybrid_base(texture2d<float> in, float2 p, float2 size, float2 first, float2 last) {
    if (any(p < first + 2.0) || any(p > last - 2.0)) {
        return in.sample(hybrid_linear, clamp(p, first + 0.5, last - 0.5) / size).r;
    }
    float close = 0.0, wide = 0.0;
    for (int i = 0; i < 4; i++) {
        float2 d = float2(i & 1 ? 0.5 : -0.5, i >> 1 ? 0.5 : -0.5);
        close += in.sample(hybrid_linear, (p + d) / size).r / 4.0;
        wide += in.sample(hybrid_linear, (p + 3.0 * d) / size).r / 4.0;
    }
    return hybrid_cubic(in, p, size, HYBRID_SHARP, clamp(0.3 * (close - wide), -0.05, 0.05));
}

// Four pixels of the image and their colour. The HUD and the margin come from the real frames. Apple's low latency interpolation
// breaks the colour of the outermost rows, so the ones beside them stand in.
kernel void hybrid_compose(texture2d<float> luma_a [[texture(0)]],
                           texture2d<float> chroma_a [[texture(1)]],
                           texture2d<float> luma_b [[texture(2)]],
                           texture2d<float> chroma_b [[texture(3)]],
                           texture2d<float> base_luma [[texture(4)]],
                           texture2d<float> base_chroma [[texture(5)]],
                           texture2d<float> trust [[texture(6)]],
                           texture2d<float> hud [[texture(7)]],
                           texture2d<float> ways [[texture(8)]],
                           texture2d<float> from_which [[texture(9)]],
                           texture2d<float, access::write> luma [[texture(10)]],
                           texture2d<float, access::write> chroma [[texture(11)]],
                           constant Hybrid &h [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 middle = float2(at) * 2.0 + 1.0 - h.from, u = middle / h.size;
    float2 x = u * h.small, up = h.size / h.small;
    bool inside = !hybrid_outside(x, h), late = h.phase > 0.5;
    float still = inside ? hud.sample(hybrid_linear, u).r : 1.0;
    // What stands still is known at half the small size. Beside such a place, a pixel that both frames show alike is part of it.
    float beside = still;
    for (int i = 0; i < 4 && inside; i++) {
        beside = max(beside, hud.sample(hybrid_linear, (x + float2(i & 1 ? 3.0 : -3.0, i >> 1 ? 3.0 : -3.0)) / h.small).r);
    }
    float4 believed = inside ? trust.sample(hybrid_linear, u) : float4(0.0);
    float use = believed.r;
    float4 way = ways.sample(hybrid_linear, u);
    float which = from_which.sample(hybrid_linear, u).r;
    // The filter looks two pixels around, and must not see the margin.
    float2 first = h.first * up + 2.0, last = h.last * up - 2.0;
    float2 in_a = h.from + clamp((x + way.xy) * up, first, last), in_b = h.from + clamp((x + way.zw) * up, first, last);
    float2 a = chroma_a.read(at).rg, b = chroma_b.read(at).rg, c = base_chroma.sample(hybrid_linear, clamp(x, 3.0, h.small - 3.0) / h.small).rg;
    float2 real = mix(chroma_a.sample(hybrid_linear, in_a / h.full).rg, chroma_b.sample(hybrid_linear, in_b / h.full).rg, which) + believed.ba;
    float of_b = 0.0;
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        float a = luma_a.read(p).r, b = luma_b.read(p).r, later = hybrid_later(a, b, h), v = mix(a, b, later);
        of_b += later / 4.0;
        float same = max(still, beside * (1.0 - smoothstep(0.012, 0.03, abs(a - b))));
        if (same < 1.0) {
            float2 d = float2(i & 1 ? 0.5 : -0.5, i >> 1 ? 0.5 : -0.5);
            float made = use < 1.0 ? hybrid_base(base_luma, (middle + d) / up, h.small, h.first, h.last) : 0.0;
            if (use > 0.0) {
                float from_a = which < 1.0 ? hybrid_cubic(luma_a, in_a + d, h.full, h.sharp) : 0.0;
                float from_b = which > 0.0 ? hybrid_cubic(luma_b, in_b + d, h.full, h.sharp) : 0.0;
                made = mix(made, mix(from_a, from_b, which) + believed.g, use);
            }
            v = mix(made, v, same);
        }
        luma.write(mix(late ? b : a, v, h.strength), p);
    }
    c = mix(late ? b : a, mix(mix(c, real, use), mix(a, b, of_b), still), h.strength);
    chroma.write(float4(c, 0.0, 0.0), at);
}

// The same without an image of Apple's: r is how far the carried frames can be believed because they look alike, at half the small size.
// Their light may differ, because it changes. gba: how much brighter and of another colour both together are than the one that is taken.
// `stays`: whether a place is rather as it was than moved with the picture around it, such as text that nobody knows yet.
kernel void hybrid_agree(texture2d<float> luma_a [[texture(0)]],
                         texture2d<float> chroma_a [[texture(1)]],
                         texture2d<float> luma_b [[texture(2)]],
                         texture2d<float> chroma_b [[texture(3)]],
                         texture2d<float> field [[texture(4)]],
                         texture2d<float> hud [[texture(5)]],
                         texture2d<float> coarse [[texture(6)]],
                         texture2d<float, access::write> out [[texture(7)]],
                         texture2d<float, access::write> stays [[texture(8)]],
                         constant Hybrid &h [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    float2 x = float2(at) * 2.0 + 1.0;
    HybridLooks l = hybrid_looks(field, hud, x, h);
    float which = hybrid_which(l, h), off = 0.0, lit = 0.0, wide = 0.0, light = 0.0, e[9], rest[9], whole[9];
    // Where both would be if the place went along with the picture around it.
    float2 c = coarse.sample(hybrid_linear, x / h.small).rg;
    float2 from_a = clamp(x - h.phase * c, h.first + 1.0, h.last - 1.0), from_b = clamp(x + (1.0 - h.phase) * c, h.first + 1.0, h.last - 1.0);
    for (int i = 0; i < 9; i++) {
        float2 d = float2(i % 3 - 1, i / 3 - 1) * 1.5;
        float a = luma_a.sample(hybrid_linear, (l.in_a + d) / h.small).r, b = luma_b.sample(hybrid_linear, (l.in_b + d) / h.small).r;
        e[i] = a - b;
        rest[i] = luma_a.sample(hybrid_linear, (x + d) / h.small).r - luma_b.sample(hybrid_linear, (x + d) / h.small).r;
        whole[i] = luma_a.sample(hybrid_linear, (from_a + d) / h.small).r - luma_b.sample(hybrid_linear, (from_b + d) / h.small).r;
        off += e[i] / 9.0;
        lit += rest[i] / 9.0;
        wide += whole[i] / 9.0;
        light += (l.a * a + l.b * b - mix(a, b, which)) / 9.0;
    }
    float rough = 0.0, unmoved = 0.0, moved = abs(wide);
    for (int i = 0; i < 9; i++) {
        rough += abs(e[i] - off) / 9.0;
        unmoved += abs(rest[i] - lit) / 9.0;
        moved += abs(whole[i] - wide) / 9.0;
    }
    float stood = unmoved + abs(lit), hidden = max(hud.sample(hybrid_linear, from_a / h.small).r, hud.sample(hybrid_linear, from_b / h.small).r);
    // The HUD differs from what it hides, that says nothing.
    stays.write(float4(smoothstep(0.3, 0.6, (moved - stood) / (moved + stood + 0.004)) * (1.0 - hidden)), at);
    // Fine things that are off by half a pixel differ, too, but far less than they would if they had not been carried.
    float wrong = smoothstep(0.02, 0.06, rough) * smoothstep(0.35, 0.75, rough / (unmoved + 0.002));
    float2 a = chroma_a.sample(hybrid_linear, l.in_a / h.small).rg, b = chroma_b.sample(hybrid_linear, l.in_b / h.small).rg, tint = abs(a - b);
    float4 f = field.sample(hybrid_linear, x / h.small);
    // Only what both show can be compared. A place that the HUD hides in one of them is seen in the other.
    float hud_a = hud.sample(hybrid_linear, l.in_a / h.small).r, hud_b = hud.sample(hybrid_linear, l.in_b / h.small).r;
    float both = smoothstep(0.1, 0.6, min(f.z, f.w)) * (1.0 - max(hud_a, hud_b));
    float worst = both * max(max(smoothstep(0.03, 0.08, abs(off)), wrong), smoothstep(0.03, 0.08, max(tint.x, tint.y)));
    float2 g = h.small / float2(field.get_width(), field.get_height());
    float2 across = hybrid_flow(field, x + float2(g.x, 0.0), h) - hybrid_flow(field, x - float2(g.x, 0.0), h);
    float2 down = hybrid_flow(field, x + float2(0.0, g.y), h) - hybrid_flow(field, x - float2(0.0, g.y), h);
    worst = max(worst, smoothstep(0.5, 1.0, max(length(across) / g.x, length(down) / g.y)));
    float use = (1.0 - worst) * smoothstep(0.1, 0.6, max(f.z, f.w)) * (1.0 - min(hud_a, hud_b));
    float2 colour = l.a * a + l.b * b - mix(a, b, which);
    out.write(float4(use, light, colour.x, colour.y), at);
}

// The image without Apple's: a real frame itself, carried to this time. For pairs that are too short to wait for an image, and for images
// that are near a real frame. Where the two do not agree the motion is wrong, and the nearer one goes along with the picture around it: that
// is off by a little for one refresh, but neither torn nor soft. If that leads behind the HUD, the other one does, or else the place stays.
kernel void hybrid_carried(texture2d<float> luma_a [[texture(0)]],
                           texture2d<float> chroma_a [[texture(1)]],
                           texture2d<float> luma_b [[texture(2)]],
                           texture2d<float> chroma_b [[texture(3)]],
                           texture2d<float> field [[texture(4)]],
                           texture2d<float> trust [[texture(5)]],
                           texture2d<float> hud [[texture(6)]],
                           texture2d<float> coarse [[texture(7)]],
                           texture2d<float> stays [[texture(8)]],
                           texture2d<float, access::write> luma [[texture(9)]],
                           texture2d<float, access::write> chroma [[texture(10)]],
                           constant Hybrid &h [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 middle = float2(at) * 2.0 + 1.0 - h.from, u = middle / h.size;
    float2 x = u * h.small, up = h.size / h.small;
    bool inside = !hybrid_outside(x, h), late = h.phase > 0.5;
    float still = inside ? hud.sample(hybrid_linear, u).r : 1.0;
    float4 believed = inside ? trust.sample(hybrid_linear, u) : float4(0.0);
    float use = believed.r;
    HybridLooks l = hybrid_looks(field, hud, x, h);
    float which = hybrid_which(l, h);
    // The filter looks two pixels around, and must not see the margin.
    float2 first = h.first * up + 2.0, last = h.last * up - 2.0;
    float2 in_a = h.from + clamp(l.in_a * up, first, last), in_b = h.from + clamp(l.in_b * up, first, last);
    float2 along = coarse.sample(hybrid_linear, u).rg, to_a = x - h.phase * along, to_b = x + (1.0 - h.phase) * along;
    float hud_a = hud.sample(hybrid_linear, to_a / h.small).r, hud_b = hud.sample(hybrid_linear, to_b / h.small).r;
    float from_late = late ? 1.0 - smoothstep(0.1, 0.6, hud_b) : smoothstep(0.1, 0.6, hud_a);
    float stay = inside ? max(stays.sample(hybrid_linear, u).r, smoothstep(0.1, 0.6, min(hud_a, hud_b))) : 1.0;
    to_a = h.from + clamp(to_a * up, first, last);
    to_b = h.from + clamp(to_b * up, first, last);
    float2 a = chroma_a.read(at).rg, b = chroma_b.read(at).rg;
    float2 real = mix(chroma_a.sample(hybrid_linear, in_a / h.full).rg, chroma_b.sample(hybrid_linear, in_b / h.full).rg, which) + believed.ba;
    float of_b = 0.0;
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        float a = luma_a.read(p).r, b = luma_b.read(p).r, later = hybrid_later(a, b, h), v = mix(a, b, later);
        of_b += later / 4.0;
        if (still < 1.0) {
            float2 d = float2(i & 1 ? 0.5 : -0.5, i >> 1 ? 0.5 : -0.5);
            float made = late ? b : a;
            if (use < 1.0 && stay < 1.0) {
                float from_a = from_late < 1.0 ? hybrid_cubic(luma_a, to_a + d, h.full, h.sharp) : 0.0;
                float from_b = from_late > 0.0 ? hybrid_cubic(luma_b, to_b + d, h.full, h.sharp) : 0.0;
                made = mix(mix(from_a, from_b, from_late), made, stay);
            }
            if (use > 0.0) {
                float from_a = which < 1.0 ? hybrid_cubic(luma_a, in_a + d, h.full, h.sharp) : 0.0;
                float from_b = which > 0.0 ? hybrid_cubic(luma_b, in_b + d, h.full, h.sharp) : 0.0;
                made = mix(made, mix(from_a, from_b, which) + believed.g, use);
            }
            v = mix(made, v, still);
        }
        luma.write(mix(late ? b : a, v, h.strength), p);
    }
    float2 made = mix(chroma_a.sample(hybrid_linear, to_a / h.full).rg, chroma_b.sample(hybrid_linear, to_b / h.full).rg, from_late);
    made = mix(made, late ? b : a, stay);
    float2 c = mix(late ? b : a, mix(mix(made, real, use), mix(a, b, of_b), still), h.strength);
    chroma.write(float4(c, 0.0, 0.0), at);
}
