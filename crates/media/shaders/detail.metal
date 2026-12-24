// Apple's images are softer than the frames beside them, which shimmers when both take turns on the screen. So they get the fine
// part of the real frames, moved to where it belongs. Shapes, brightness and colour stay those of the image: whole pixels moved
// from the frames would tear wherever the motion is wrong.

struct DetailInfo {
    Inside inside;
    float cell;         // of the motion, in pixels of the frame
    float unit;         // of its vectors, in pixels of the frame
    float phase;
    float strength;     // 1 shows generated pictures as they are, 0 the nearest real frame
};

constant float DETAIL_CELL = 8.0;   // `detail_motion` finds a vector for so many pixels across
constant float DETAIL_FINE = 4.0;   // and `detail_finer` for so many
constant float DETAIL_OWN = 1.5;    // so much more of its own fine part an image gets at most
constant float DETAIL_MORE = 1.35;  // because the strong part of it is cut
constant float DETAIL_WEAK = 18.0 / 255.0;   // texture up to this may be from a frame that does not quite fit

constexpr sampler detail_linear(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler detail_nearest(coord::normalized, address::clamp_to_edge, filter::nearest);

// Where a place of the image was in A and will be in B, by a vector from B to A.
static float2 in_a(float2 p, float2 v, constant DetailInfo &info) { return p + v * info.phase; }
static float2 in_b(float2 p, float2 v, constant DetailInfo &info) { return p - v * (1.0 - info.phase); }

static bool is_seen(float2 p, constant Inside &inside) {
    float2 q = p - float2(inside.from);
    return all(q >= 0.0) && all(q <= float2(inside.size));
}

// Whether text or the like is there, which must not be moved.
static bool is_still(texture2d<float> keep, float2 p, float2 full) {
    return keep.sample(detail_linear, p / full).r > 0.1;
}

// How badly both frames fit each other and the image around `p`, if it moved by `v`. In steps of brightness.
static float misfit(texture2d<float> made, texture2d<float> luma_a, texture2d<float> luma_b,
                    float2 p, float2 v, float spread, int side, constant DetailInfo &info) {
    float2 full = float2(luma_a.get_width(), luma_a.get_height());
    float sum = 0.0;
    for (int i = 0; i < side * side; i++) {
        float2 q = p + (float2(float(i % side), float(i / side)) - 0.5 * float(side - 1)) * spread;
        float m = made.sample(detail_linear, q / full).r;
        float2 at_a = in_a(q, v, info);
        float2 at_b = in_b(q, v, info);
        float a = luma_a.sample(detail_linear, at_a / full).r;
        float b = luma_b.sample(detail_linear, at_b / full).r;
        if (!is_seen(at_a, info.inside)) {
            sum += 1.5 * abs(m - b);
        } else if (!is_seen(at_b, info.inside)) {
            sum += 1.5 * abs(m - a);
        } else {
            sum += 0.5 * abs(a - b) + abs(m - 0.5 * (a + b));
        }
    }
    return sum * 255.0 / float(side * side);
}

// For cells of the image: the vector that fits best, out of those that the motion has around. A thing is up to half of its way
// from where it is in B, so some are looked for far away.
kernel void detail_motion(texture2d<float> made [[texture(0)]],
                          texture2d<float> luma_a [[texture(1)]],
                          texture2d<float> luma_b [[texture(2)]],
                          texture2d<float> motion [[texture(3)]],
                          texture2d<float, access::write> found [[texture(4)]],
                          constant DetailInfo &info [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    float2 grid = float2(motion.get_width(), motion.get_height()) * info.cell;
    float2 p = (float2(at) + 0.5) * DETAIL_CELL;
    float2 best = 0.0;
    float least = misfit(made, luma_a, luma_b, p, best, 3.0, 4, info);
    float2 last = 0.0;
    for (int ring = 0; ring < 5; ring++) {
        float far = ring == 0 ? 0.0 : 8.0 * float(1 << (ring - 1));
        for (int i = 0; i < 9; i++) {
            if ((i == 4) != (ring == 0)) continue;
            float2 q = p + float2(float(i % 3 - 1), float(i / 3 - 1)) * far;
            float2 v = motion.sample(detail_nearest, q / grid).rg * info.unit;
            // Mostly all of them are the same.
            if (length(v - best) < 0.25 || length(v - last) < 0.25 || length(v) < 0.25) continue;
            last = v;
            float now = misfit(made, luma_a, luma_b, p, v, 3.0, 4, info) + 0.25;
            if (now < least) {
                least = now;
                best = v;
            }
        }
    }
    found.write(float4(best, 0.0, 0.0), at);
}

// The same for smaller cells, out of what was found for the larger ones around.
kernel void detail_finer(texture2d<float> made [[texture(0)]],
                         texture2d<float> luma_a [[texture(1)]],
                         texture2d<float> luma_b [[texture(2)]],
                         texture2d<float, access::read> found [[texture(3)]],
                         texture2d<float, access::write> finer [[texture(4)]],
                         constant DetailInfo &info [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    int2 end = int2(int(found.get_width()) - 1, int(found.get_height()) - 1);
    float2 p = (float2(at) + 0.5) * DETAIL_FINE;
    float2 best = found.read(uint2(min(int2(at / 2), end))).rg;
    float least = misfit(made, luma_a, luma_b, p, best, 2.0, 4, info) - 0.25;
    for (int i = 0; i < 9; i++) {
        if (i == 4) continue;
        int2 q = clamp(int2(at / 2) + int2(i % 3 - 1, i / 3 - 1), int2(0, 0), end);
        float2 v = found.read(uint2(q)).rg;
        if (length(v - best) < 0.25) continue;
        float now = misfit(made, luma_a, luma_b, p, v, 2.0, 4, info);
        if (now < least) {
            least = now;
            best = v;
        }
    }
    finer.write(float4(best, 0.0, 0.0), at);
}

// Weights for samples between pixels that keep fine detail: a sinc in a window of six pixels, after Lanczos. Catmull and Rom with
// four loses a third of what repeats every 3 pixels. x is for across, y for down.
struct Taps {
    float2 first;       // the pixel before the place
    float2 middle;      // weight of that one and the next, taken as one linear sample
    float2 between;     // and where that sample is
    float2 outer[4];    // of the pixels 2 and 1 before the first, and 2 and 3 after it
    float scale;
};

static float2 lanczos(float2 far, float2 sine) { return 3.0 * sine * sinpi(far / 3.0) / (M_PI_F * M_PI_F * far * far); }

static Taps taps_at(float2 p) {
    Taps taps;
    taps.first = floor(p - 0.5) + 0.5;
    float2 f = clamp(p - taps.first, 0.001, 0.999);
    float2 sine = sinpi(f);
    float2 one = lanczos(f, sine);
    float2 next = lanczos(1.0 - f, sine);
    taps.middle = one + next;
    taps.between = next / taps.middle;
    taps.outer[0] = lanczos(f + 2.0, sine);
    taps.outer[1] = lanczos(f + 1.0, -sine);
    taps.outer[2] = lanczos(2.0 - f, -sine);
    taps.outer[3] = lanczos(3.0 - f, sine);
    float2 outer = taps.outer[0] + taps.outer[1] + taps.outer[2] + taps.outer[3];
    taps.scale = 1.0 / (taps.middle.x * taps.middle.y + outer.x * taps.middle.y + outer.y * taps.middle.x);
    return taps;
}

// `beside` is how far this place is from the one that the weights are for, in whole pixels.
static float sharp_sample(texture2d<float> from, Taps taps, float2 beside, float2 full) {
    float2 first = taps.first + beside;
    float2 middle = (first + taps.between) / full;
    float sum = from.sample(detail_linear, middle).r * taps.middle.x * taps.middle.y;
    for (int i = 0; i < 4; i++) {
        float2 q = (first + float(i < 2 ? i - 2 : i)) / full;
        sum += from.sample(detail_linear, float2(q.x, middle.y)).r * taps.outer[i].x * taps.middle.y;
        sum += from.sample(detail_linear, float2(middle.x, q.y)).r * taps.outer[i].y * taps.middle.x;
    }
    // Without the corners, which weigh 2 % at most.
    return sum * taps.scale;
}

// 1 up to the limit, 0 from twice of it on.
static float fits(float off, float limit) { return 1.0 - smoothstep(limit, 2.0 * limit, off); }

// The mean of what is around `p`, 5 pixels across.
static float blurred(texture2d<float> luma, float2 p, float2 full) {
    float sum = 0.0;
    for (int i = 0; i < 9; i++) {
        float2 q = p + float2(float(i % 3 - 1), float(i / 3 - 1)) * 1.5;
        sum += luma.sample(detail_linear, q / full).r;
    }
    return sum / 9.0;
}

// How much of a place stands still. `keep` has half the size, so between two of its places a stroke of text would lose an eighth,
// and a quarter at its corners: it ends a little later.
static float still_of(texture2d<float> keep, float2 p, float2 full) {
    return saturate((keep.sample(detail_linear, p / full).r - 0.25) / 0.5);
}

// How much of B goes into what stands still. Mostly it is the same in both. If the scene behind it or the light changed it is in
// between, but a symbol that turns into another one is one of them.
static float later_part(float a, float b, constant DetailInfo &info) {
    return mix(info.phase, info.phase > 0.5 ? 1.0 : 0.0, smoothstep(24.0 / 255.0, 64.0 / 255.0, abs(b - a)));
}

// A frame of all this. The margin comes from the real frame, and so does what stands still. One thread per chroma sample, so four
// pixels.
kernel void detail_frame(texture2d<float> made_luma [[texture(0)]],
                         texture2d<float> made_chroma [[texture(1)]],
                         texture2d<float> luma_a [[texture(2)]],
                         texture2d<float> chroma_a [[texture(3)]],
                         texture2d<float> luma_b [[texture(4)]],
                         texture2d<float> chroma_b [[texture(5)]],
                         texture2d<float> keep [[texture(6)]],
                         texture2d<float> motion [[texture(7)]],
                         texture2d<float, access::write> to_luma [[texture(8)]],
                         texture2d<float, access::write> to_chroma [[texture(9)]],
                         constant DetailInfo &info [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    float2 full = float2(luma_a.get_width(), luma_a.get_height());
    float2 middle = float2(at) * 2.0 + 1.0;

    // Motion is only right where it is much the same around.
    float2 v = motion.sample(detail_linear, middle / full).rg;
    float spread = 0.0;
    for (int i = 0; i < 9; i++) {
        float2 q = middle + float2(float(i % 3 - 1), float(i / 3 - 1)) * DETAIL_FINE;
        spread = max(spread, length(motion.sample(detail_nearest, q / full).rg - v));
    }
    float steady = 1.0 - smoothstep(0.75, 2.0, spread);

    // Whether the real frames agree with the image and with each other, over 8 by 8 pixels. The image is soft, so where they
    // have contrast it may be off by more. Where they have none and the image has, it shows something that they do not.
    float3 most = 0.0;
    float between = 0.0;
    float2 low = 1.0;
    float2 high = 0.0;
    float3 fine = 0.0;      // energy of the steps from one pixel to the next: of A, B and the image
    float2 common = 0.0;    // and what the image has in common with A and B
    for (int i = 0; i < 16; i++) {
        float2 q = middle + (float2(float(i % 4), float(i / 4)) - 1.5) * 2.0;
        // Single pixels, because the finest part is what the image has least of.
        float2 one = q + 0.5;
        float2 beside = one + (i & 1 ? float2(1.0, 0.0) : float2(0.0, 1.0));
        float m = made_luma.sample(detail_linear, q / full).r;
        float a = luma_a.sample(detail_linear, in_a(q, v, info) / full).r;
        float b = luma_b.sample(detail_linear, in_b(q, v, info) / full).r;
        most = max(most, abs(float3(a - m, b - m, 0.5 * (a + b) - m)));
        between += abs(a - b) / 16.0;
        low = min(low, float2(a, b));
        high = max(high, float2(a, b));
        float of_m = made_luma.sample(detail_nearest, one / full).r - made_luma.sample(detail_nearest, beside / full).r;
        float of_a = luma_a.sample(detail_nearest, in_a(one, v, info) / full).r
            - luma_a.sample(detail_nearest, in_a(beside, v, info) / full).r;
        float of_b = luma_b.sample(detail_nearest, in_b(one, v, info) / full).r
            - luma_b.sample(detail_nearest, in_b(beside, v, info) / full).r;
        fine += float3(of_a * of_a, of_b * of_b, of_m * of_m);
        common += float2(of_a * of_m, of_b * of_m);
    }
    float2 contrast = high - low;
    float shared = min(contrast.x, contrast.y);
    float both = fits(between, 6.0 / 255.0 + 0.12 * shared) * fits(most.z, 7.0 / 255.0 + 0.35 * shared);
    float2 one = float2(fits(most.x, 5.0 / 255.0 + 0.25 * contrast.x), fits(most.y, 5.0 / 255.0 + 0.25 * contrast.y));
    float2 at_a = in_a(middle, v, info);
    float2 at_b = in_b(middle, v, info);
    bool no_a = !is_seen(at_a, info.inside) || is_still(keep, at_a, full);
    bool no_b = !is_seen(at_b, info.inside) || is_still(keep, at_b, full);
    if (no_a) both = 0.0, one.x = 0.0;
    if (no_b) both = 0.0, one.y = 0.0;
    float trust = steady * max(both, max(one.x, one.y));
    bool of_b = both >= max(one.x, one.y) ? info.phase >= 0.5 : one.y > one.x;
    float has = fine.z;
    float wants = 0.5 * (fine.x + fine.y);
    float theirs = max(of_b ? fine.y : fine.x, 1e-6);
    float shares = of_b ? common.y : common.x;
    // A wire that is one pixel beside its place would cut the one in the image into dashes. If the image has a fine part, it has to
    // be the same.
    float alike = smoothstep(0.1, 0.5, shares / sqrt(theirs * max(has, 1e-6)));
    trust *= mix(1.0, alike, has / (has + 0.001));
    // Elsewhere the image keeps its own fine part and gets more of it, and what is still missing from the weak texture of a frame.
    float own = no_a || no_b ? 1.0 : clamp(sqrt(wants / max(has, 1e-6)), 1.0, DETAIL_OWN);
    has *= own * own;
    shares *= own;
    float add = (sqrt(max(shares * shares + theirs * (wants - has), 0.0)) - shares) / theirs;
    if (no_a || no_b || wants < has) add = 0.0;
    add = min(DETAIL_MORE * add, 2.0);

    bool later = info.phase > 0.5;
    float later_parts = 0.0;
    float2 corner = float2(at) * 2.0 + 0.5;
    Taps taps = taps_at(of_b ? in_b(corner, v, info) : in_a(corner, v, info));
    for (uint i = 0; i < 4; i++) {
        uint2 p = at * 2 + uint2(i & 1, i >> 1);
        float2 q = float2(p) + 0.5;
        float a = luma_a.read(p).r;
        float b = luma_b.read(p).r;
        float part_b = later_part(a, b, info);
        later_parts += 0.25 * part_b;
        float made = made_luma.read(p).r;
        float soft = blurred(made_luma, q, full);
        float2 beside = q - corner;
        float2 from = of_b ? in_b(q, v, info) : in_a(q, v, info);
        float moved = of_b ? sharp_sample(luma_b, taps, beside, full) - blurred(luma_b, from, full)
                           : sharp_sample(luma_a, taps, beside, full) - blurred(luma_a, from, full);
        float weave = own * (made - soft) + add * clamp(moved, -DETAIL_WEAK, DETAIL_WEAK);
        float shown = mix(soft + mix(weave, moved, trust), mix(a, b, part_b), still_of(keep, q, full));
        float strength = is_inside(p, info.inside) ? info.strength : 0.0;
        to_luma.write(float4(mix(later ? b : a, shown, strength)), p);
    }
    float2 a = chroma_a.read(at).rg;
    float2 b = chroma_b.read(at).rg;
    float2 shown = mix(made_chroma.read(at).rg, mix(a, b, later_parts), still_of(keep, middle, full));
    float strength = is_inside(at * 2, info.inside) ? info.strength : 0.0;
    to_chroma.write(float4(mix(later ? b : a, shown, strength), 0.0, 0.0), at);
}
