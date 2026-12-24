// Images between two real frames where Apple's engine is too slow to make them at their size.
//
// Frames that are larger than it can make in time: its image of small copies is the base. The real frames, carried along the
// motion, take its place at their full size, but only where they look like it: a wrong vector costs sharpness in its place and
// cannot tear the picture.
//
// Frames that follow each other too quickly for any image of it: `hybrid_carried` at the end.
//
// "Small" is the part of a frame inside the console's black margin at the size of Apple's image. All places and all motion
// are in pixels of it. What stands still, `hud`, is found by `still.metal` on the small copies.

struct Hybrid {
    float2 full;        // a frame, in pixels
    float2 from;        // where the part inside the margin starts in it, even
    float2 size;        // and how large that is, even
    float2 small;
    float phase;        // when the image is, from 0 to 1
    float strength;     // 1 shows generated images as they are, 0 the nearest real frame
};

constexpr sampler hybrid_linear(coord::normalized, filter::linear, address::clamp_to_edge);
constexpr sampler hybrid_nearest(coord::normalized, filter::nearest, address::clamp_to_edge);

static bool hybrid_outside(float2 p, constant Hybrid &h) {
    return any(p < 0.0) || any(p > h.small);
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

// Moved by parts of a pixel, Catmull-Rom loses 9 % of the finest detail of a real frame, and this one 3 %.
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
    return {middle, step, from, from + size - 1.0};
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
    l.in_a = clamp(l.in_a, 1.0, h.small - 1.0);
    l.in_b = clamp(l.in_b, 1.0, h.small - 1.0);
    return l;
}

// Which of the two carried frames makes a place: the nearer one, as long as it shows it. Their mean would be softer than either,
// and an image that is softer than the real frames around it makes the picture shimmer. 0 is A, 1 is B.
static float hybrid_which(HybridLooks l, constant Hybrid &h) {
    return h.phase > 0.5 ? 1.0 - smoothstep(0.6, 0.95, l.a) : smoothstep(0.6, 0.95, l.b);
}

// r: how far the carried frames can be believed, at half the small size: where the small copies, carried the same way, make the
// base, and where both frames show the place. gba: how much brighter and of another colour it is there at the time of the image than
// in the frame that is taken. Light may change from one to the next, and then that of one of them would show as a patch.
kernel void hybrid_believe(texture2d<float> luma_a [[texture(0)]],
                           texture2d<float> chroma_a [[texture(1)]],
                           texture2d<float> luma_b [[texture(2)]],
                           texture2d<float> chroma_b [[texture(3)]],
                           texture2d<float> base_luma [[texture(4)]],
                           texture2d<float> base_chroma [[texture(5)]],
                           texture2d<float> field [[texture(6)]],
                           texture2d<float> hud [[texture(7)]],
                           texture2d<float, access::write> out [[texture(8)]],
                           constant Hybrid &h [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 x = float2(at) * 2.0 + 1.0;
    HybridLooks l = hybrid_looks(field, hud, x, h);
    // Light that is off over the whole neighbourhood is a wrong place. Off here and there, it is only finer or softer.
    float off = 0.0, rough = 0.0, light = 0.0, which = hybrid_which(l, h);
    for (int i = 0; i < 9; i++) {
        float2 d = float2(i % 3 - 1, i / 3 - 1) * 1.5;
        float a = luma_a.sample(hybrid_linear, (l.in_a + d) / h.small).r, b = luma_b.sample(hybrid_linear, (l.in_b + d) / h.small).r;
        float mean = l.a * a + l.b * b, e = mean - base_luma.sample(hybrid_linear, (x + d) / h.small).r;
        off += e / 9.0;
        rough += abs(e) / 9.0;
        light += (mean - mix(a, b, which)) / 9.0;
    }
    float worst = max(smoothstep(0.02, 0.05, abs(off)), smoothstep(0.04, 0.1, rough));
    float2 a = chroma_a.sample(hybrid_linear, l.in_a / h.small).rg, b = chroma_b.sample(hybrid_linear, l.in_b / h.small).rg;
    float2 mean = l.a * a + l.b * b, c = abs(mean - base_chroma.sample(hybrid_linear, x / h.small).rg);
    float4 f = field.sample(hybrid_linear, x / h.small);
    // Where the motion changes much from one place to the next, what it carries is bent, and in weak texture the light does not tell.
    float2 g = h.small / float2(field.get_width(), field.get_height());
    float2 across = hybrid_flow(field, x + float2(g.x, 0.0), h) - hybrid_flow(field, x - float2(g.x, 0.0), h);
    float2 down = hybrid_flow(field, x + float2(0.0, g.y), h) - hybrid_flow(field, x - float2(0.0, g.y), h);
    worst = max(worst, smoothstep(0.5, 1.0, max(length(across) / g.x, length(down) / g.y)));
    float use = (1.0 - max(worst, smoothstep(0.03, 0.08, max(c.x, c.y)))) * smoothstep(0.1, 0.6, min(f.z, f.w));
    float2 colour = mean - mix(a, b, which);
    out.write(float4(use, light, colour.x, colour.y), at);
}

// A border around what is not believed, and a soft way there: a hard one would show as a line.
kernel void hybrid_soften(texture2d<float> in [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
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
    out.write(float4(smoothstep(0.75, 1.0, sum / all), light.x, light.y, light.z), at);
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
// wider than a pixel is made stronger, because the interpolation leaves a fine mesh at the edges of quick things.
static float hybrid_base(texture2d<float> in, float2 p, float2 size) {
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
                           texture2d<float> field [[texture(6)]],
                           texture2d<float> trust [[texture(7)]],
                           texture2d<float> hud [[texture(8)]],
                           texture2d<float, access::write> luma [[texture(9)]],
                           texture2d<float, access::write> chroma [[texture(10)]],
                           constant Hybrid &h [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 middle = float2(at) * 2.0 + 1.0 - h.from, u = middle / h.size;
    float2 x = u * h.small, up = h.size / h.small;
    bool inside = all(middle > 0.0) && all(middle < h.size), late = h.phase > 0.5;
    float still = inside ? hud.sample(hybrid_linear, u).r : 1.0;
    // What stands still is known at half the small size. Beside such a place, a pixel that both frames show alike is part of it.
    float beside = still;
    for (int i = 0; i < 4 && inside; i++) {
        beside = max(beside, hud.sample(hybrid_linear, (x + float2(i & 1 ? 3.0 : -3.0, i >> 1 ? 3.0 : -3.0)) / h.small).r);
    }
    float4 believed = inside ? trust.sample(hybrid_linear, u) : float4(0.0);
    float use = believed.r;
    HybridLooks l = hybrid_looks(field, hud, x, h);
    float which = hybrid_which(l, h);
    // The filter looks two pixels around, and must not see the margin.
    float2 in_a = h.from + clamp(l.in_a * up, 2.0, h.size - 2.0), in_b = h.from + clamp(l.in_b * up, 2.0, h.size - 2.0);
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
            float made = use < 1.0 ? hybrid_base(base_luma, (middle + d) / up, h.small) : 0.0;
            if (use > 0.0) {
                float from_a = which < 1.0 ? hybrid_cubic(luma_a, in_a + d, h.full, HYBRID_SHARP) : 0.0;
                float from_b = which > 0.0 ? hybrid_cubic(luma_b, in_b + d, h.full, HYBRID_SHARP) : 0.0;
                made = mix(made, mix(from_a, from_b, which) + believed.g, use);
            }
            v = mix(made, v, same);
        }
        luma.write(mix(late ? b : a, v, h.strength), p);
    }
    c = mix(late ? b : a, mix(mix(c, real, use), mix(a, b, of_b), still), h.strength);
    chroma.write(float4(c, 0.0, 0.0), at);
}

// What two carried frames say about a place. If both show it and still differ, the motion is wrong for one of them, and their
// mean would show both: a ghost. What the place looked like without any motion, `rest`, then tells which one it is.
static float hybrid_agreed(float a, float b, float rest, HybridLooks l, float both) {
    float doubt = both * smoothstep(0.04, 0.1, abs(a - b));
    return mix(l.a * a + l.b * b, clamp(rest, min(a, b), max(a, b)), doubt);
}

// The image without Apple's: the real frames themselves, carried to this time. For pairs that are too short to wait for an
// image. Motion between them is short, too, and so are its errors.
kernel void hybrid_carried(texture2d<float> luma_a [[texture(0)]],
                           texture2d<float> chroma_a [[texture(1)]],
                           texture2d<float> luma_b [[texture(2)]],
                           texture2d<float> chroma_b [[texture(3)]],
                           texture2d<float> field [[texture(4)]],
                           texture2d<float> hud [[texture(5)]],
                           texture2d<float, access::write> luma [[texture(6)]],
                           texture2d<float, access::write> chroma [[texture(7)]],
                           constant Hybrid &h [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 middle = float2(at) * 2.0 + 1.0 - h.from, u = middle / h.size, up = h.size / h.small;
    bool inside = all(middle > 0.0) && all(middle < h.size);
    float still = inside ? hud.sample(hybrid_linear, u).r : 1.0;
    HybridLooks l = hybrid_looks(field, hud, u * h.small, h);
    // The filter looks two pixels around, and must not see the margin.
    float2 in_a = h.from + clamp(l.in_a * up, 2.0, h.size - 2.0), in_b = h.from + clamp(l.in_b * up, 2.0, h.size - 2.0);
    bool late = h.phase > 0.5;
    float2 a = chroma_a.read(at).rg, b = chroma_b.read(at).rg;
    float2 f = field.sample(hybrid_linear, u).zw;
    float both = smoothstep(0.1, 0.6, min(f.x, f.y));
    float2 ca = chroma_a.sample(hybrid_linear, in_a / h.full).rg, cb = chroma_b.sample(hybrid_linear, in_b / h.full).rg, rest = mix(a, b, h.phase);
    float2 c = float2(hybrid_agreed(ca.x, cb.x, rest.x, l, both), hybrid_agreed(ca.y, cb.y, rest.y, l, both));
    c = mix(late ? b : a, mix(c, rest, still), h.strength);
    chroma.write(float4(c, 0.0, 0.0), at);
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        float a = luma_a.read(p).r, b = luma_b.read(p).r, v = mix(a, b, h.phase);
        if (still < 1.0) {
            float2 d = float2(i & 1 ? 0.5 : -0.5, i >> 1 ? 0.5 : -0.5);
            float made = hybrid_agreed(hybrid_cubic(luma_a, in_a + d, h.full, HYBRID_SHARP), hybrid_cubic(luma_b, in_b + d, h.full, HYBRID_SHARP), v, l, both);
            v = mix(made, v, still);
        }
        luma.write(mix(late ? b : a, v, h.strength), p);
    }
}
