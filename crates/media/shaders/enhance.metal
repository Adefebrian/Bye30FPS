// Makes the picture richer before it is shown: finer detail, more depth in light and material, colours that go with it.
// Comes after present.metal, whose filter it uses.

// Matches `Uniforms` in enhance.rs.
struct Enhance {
    // Luma of the video to 0 (black) to 1 (white), and its chroma to -0.5 to 0.5, without the user's sliders.
    float luma_gain;
    float luma_offset;
    float chroma_gain;
    // The window's filter, see present.metal.
    float sharpness;
    float shrink;
    // How much of the detail and of the light, 1 is the full strength of the design.
    float detail;
    float light;
    // The card's colour lies this far beside its brightness, in parts of the picture.
    float2 shift;
    // The user's sliders.
    float contrast;
    float brightness;
    float chroma;
    float gamma;
};

// Sums and spreads are of steps between 0 and 255, as the video has them.
constant half TENT[4] = {0.125h, 0.375h, 0.375h, 0.125h};

// The luma as the window shows it, as steps of the video by 255.
kernel void enhance_luma(texture2d<float> luma [[texture(0)]],
                         texture2d<float, access::write> target [[texture(1)]],
                         constant Enhance &p [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    const float2 uv = (float2(at) + 0.5) / float2(target.get_width(), target.get_height());
    const float y = sharp_luma(luma, uv, p.sharpness, p.shrink) * p.luma_gain + p.luma_offset;
    target.write(float4((16 + 219 * y) / 255), at);
}

// An edge that is not quite level jumps by a whole pixel every so many. Finds for each pixel at an edge how far it is to the
// jumps on both sides, and mixes it with the pixel across by the share that the edge covers there. Before enlarging, which
// would make each jump larger.
kernel void enhance_unstep(texture2d<float> luma [[texture(0)]],
                           texture2d<float, access::write> target [[texture(1)]],
                           uint2 at [[thread_position_in_grid]]) {
    constexpr sampler smooth(coord::pixel, address::clamp_to_edge, filter::linear);
    const int REACH = 24;
    const int2 last(luma.get_width() - 1, luma.get_height() - 1);
    const auto of = [&](int x, int y) {
        return luma.read(uint2(clamp(int2(at) + int2(x, y), int2(0), last))).x;
    };
    const float m = of(0, 0), n = of(0, -1), s = of(0, 1), w = of(-1, 0), e = of(1, 0);
    const float least = min(m, min(min(n, s), min(w, e)));
    const float most = max(m, max(max(n, s), max(w, e)));
    if (most - least < max(8.0f / 255, 0.10f * (most - 16.0f / 255))) {
        target.write(float4(m), at);
        return;
    }
    const float nw = of(-1, -1), ne = of(1, -1), sw = of(-1, 1), se = of(1, 1);
    const float across = abs(nw + sw - 2 * w) + 2 * abs(n + s - 2 * m) + abs(ne + se - 2 * e);
    const float along = abs(nw + ne - 2 * n) + 2 * abs(w + e - 2 * m) + abs(sw + se - 2 * s);
    // The edge runs along x.
    const bool level = across >= along;
    const float p = level ? n : w;
    const float q = level ? s : e;
    const bool before = abs(p - m) >= abs(q - m);
    const float other = before ? p : q;
    const float jump = max(abs(p - m), abs(q - m)) / 4;
    const float middle = (m + other) / 2;
    const float2 ahead = level ? float2(1, 0) : float2(0, 1);
    const float2 between = float2(at) + 0.5 + (before ? -0.5 : 0.5) * (level ? float2(0, 1) : float2(1, 0));
    float2 found = 0;
    int2 far = REACH + 1;
    for (int side = 0; side < 2; side++) {
        const float2 step = side == 0 ? -ahead : ahead;
        for (int k = 1; k <= REACH; k++) {
            const float v = luma.sample(smooth, between + step * k).x - middle;
            if (abs(v) >= jump) {
                found[side] = v;
                far[side] = k;
                break;
            }
        }
    }
    const int nearer = far.x < far.y ? 0 : 1;
    // Without a jump near, or on the side of it where this pixel is right, there is nothing to mix.
    if (far[nearer] > REACH || (m < middle) == (found[nearer] < 0)) {
        target.write(float4(m), at);
        return;
    }
    target.write(float4(mix(m, other, 0.5 - float(far[nearer]) / float(far.x + far.y))), at);
}

// One of the four places that say which way an edge runs, see enhance_edges.
static void way(thread float2 &direction, thread float &length, float share, float a, float b, float c, float d, float e) {
    const float x = d - b;
    const float y = e - a;
    const float2 most(max(abs(d - c), abs(c - b)), max(abs(e - c), abs(c - a)));
    const float2 sure = saturate(abs(float2(x, y)) / max(most, 1e-6));
    direction += share * float2(x, y);
    length += share * dot(sure, sure);
}

// Enlarges along edges instead of across them. This is EASU of AMD's FidelityFX Super Resolution 1 (MIT licence, see
// THIRD_PARTY.md): twelve pixels, and a kernel that is stretched along the edge.
kernel void enhance_edges(texture2d<float> luma [[texture(0)]],
                          texture2d<float, access::write> target [[texture(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    constexpr sampler pixels(coord::pixel, address::clamp_to_edge, filter::nearest);
    const float2 size(luma.get_width(), luma.get_height());
    const float2 place = (float2(at) + 0.5) / float2(target.get_width(), target.get_height()) * size - 0.5;
    const float2 corner = floor(place);
    const float2 t = place - corner;
    // Each below left, below right, above right, above left.
    const float4 u = luma.gather(pixels, corner);
    const float4 v = luma.gather(pixels, corner + float2(2, 0));
    const float4 x = luma.gather(pixels, corner + float2(0, 2));
    const float4 y = luma.gather(pixels, corner + 2);
    const float b = u.z, c = v.w, e = u.x, f = u.y, g = v.x, h = v.y;
    const float i = x.w, j = x.z, k = y.w, l = y.z, n = x.y, o = y.x;
    float2 direction = 0;
    float length = 0;
    way(direction, length, (1 - t.x) * (1 - t.y), b, e, f, g, j);
    way(direction, length, t.x * (1 - t.y), c, f, g, h, k);
    way(direction, length, (1 - t.x) * t.y, f, i, j, k, n);
    way(direction, length, t.x * t.y, g, j, k, l, o);
    const float square = dot(direction, direction);
    direction = square < 1.0f / 32768 ? float2(1, 0) : direction / sqrt(square);
    length *= 0.5;
    length *= length;
    const float stretch = 1 / max(abs(direction.x), abs(direction.y));
    const float2 scale(1 + (stretch - 1) * length, 1 - 0.5 * length);
    const float lobe = 0.5 - 0.29 * length;
    const float end = 1 / lobe;
    const float3 all[12] = {{0, -1, b}, {1, -1, c}, {-1, 1, i}, {0, 1, j}, {0, 0, f}, {-1, 0, e},
                            {1, 1, k},  {2, 1, l},  {2, 0, h},  {1, 0, g}, {1, 2, o}, {0, 2, n}};
    float sum = 0, shares = 0;
    for (int z = 0; z < 12; z++) {
        const float2 off = all[z].xy - t;
        const float2 turned = float2(dot(off, direction), dot(off, float2(-direction.y, direction.x))) * scale;
        const float far = min(dot(turned, turned), end);
        float base = 0.4 * far - 1;
        float window = lobe * far - 1;
        base = 1.5625 * base * base - 0.5625;
        window *= window;
        sum += base * window * all[z].z;
        shares += base * window;
    }
    target.write(float4(clamp(sum / shares, min(min(f, g), min(j, k)), max(max(f, g), max(j, k)))), at);
}

// Sharper, but within the range of the pixels around, so that nothing gets a halo. As steps of the video by 255.
kernel void enhance_crisp(texture2d<float, access::read> source [[texture(0)]],
                          texture2d<float, access::write> target [[texture(1)]],
                          constant Enhance &p [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    const int2 last(source.get_width() - 1, source.get_height() - 1);
    float soft = 0, least = 1, most = 0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            const float v = source.read(uint2(clamp(int2(at) + int2(i, j), int2(0), last))).x;
            soft += v * (2 - abs(i)) * (2 - abs(j)) / 16;
            least = min(least, v);
            most = max(most, v);
        }
    }
    const float c = source.read(at).x;
    const float y = clamp(c + 0.8 * p.sharpness * (c - soft), least, most) * p.luma_gain + p.luma_offset;
    target.write(float4((16 + 219 * y) / 255), at);
}

// Half the size: mean, least, most and spread of 4 x 4 pixels.
kernel void enhance_half(texture2d<float> luma [[texture(0)]],
                         texture2d<float, access::write> target [[texture(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    constexpr sampler pixels(coord::pixel, address::clamp_to_edge, filter::nearest);
    const float2 corner = float2(2 * at);
    // Below left, below right, above right, above left.
    const float4 a = luma.gather(pixels, corner);
    const float4 b = luma.gather(pixels, corner + float2(2, 0));
    const float4 c = luma.gather(pixels, corner + float2(0, 2));
    const float4 d = luma.gather(pixels, corner + 2);
    const float middle = a.y;
    const float4 tent(0.125, 0.375, 0.375, 0.125);
    const float4 rows[4] = {float4(a.wz, b.wz), float4(a.xy, b.xy), float4(c.wz, d.wz), float4(c.xy, d.xy)};
    float mean = 0, square = 0;
    for (int j = 0; j < 4; j++) {
        const float4 v = rows[j] - middle;
        mean += tent[j] * dot(tent, v);
        square += tent[j] * dot(tent, v * v);
    }
    const float4 least = min(min(a, b), min(c, d));
    const float4 most = max(max(a, b), max(c, d));
    target.write(float4(middle + mean, min(min(least.x, least.y), min(least.z, least.w)),
                        max(max(most.x, most.y), max(most.z, most.w)), sqrt(max(square - mean * mean, 0.0f))),
                 at);
}

// The same from the size before.
kernel void enhance_again(texture2d<float, access::read> source [[texture(0)]],
                          texture2d<float, access::write> target [[texture(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    const int2 last(source.get_width() - 1, source.get_height() - 1);
    const float middle = source.read(uint2(min(int2(2 * at), last))).x;
    float mean = 0, square = 0, within = 0, least = 9, most = -9;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            const float4 v = source.read(uint2(clamp(int2(2 * at) + int2(i - 1, j - 1), int2(0), last)));
            const float share = float(TENT[i] * TENT[j]);
            const float off = v.x - middle;
            mean += share * off;
            square += share * off * off;
            within += share * v.w * v.w;
            least = min(least, v.y);
            most = max(most, v.z);
        }
    }
    target.write(float4(middle + mean, least, most, sqrt(within + max(square - mean * mean, 0.0f))), at);
}

struct Fit {
    int reach;
    float edge;
    float noise;
    int broad;
};

// Around each place the base is x * luma + y: x is 1 at an edge and 0 where it is calm. z is how much of what differs
// from the base is more than noise.
kernel void enhance_fit(texture2d<float, access::read> source [[texture(0)]],
                        texture2d<float, access::write> target [[texture(1)]],
                        constant Fit &p [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    const int2 last(source.get_width() - 1, source.get_height() - 1);
    const float middle = source.read(at).x * 255;
    float mean = 0, square = 0;
    for (int j = -p.reach; j <= p.reach; j++) {
        for (int i = -p.reach; i <= p.reach; i++) {
            const float2 v = source.read(uint2(clamp(int2(at) + int2(i, j), int2(0), last))).xw * 255;
            const float off = v.x - middle;
            mean += off;
            square += off * off + v.y * v.y;
        }
    }
    const float share = 1.0 / ((2 * p.reach + 1) * (2 * p.reach + 1));
    mean *= share;
    square *= share;
    const float spread = max(square - mean * mean, 0.0f) / (219.0 * 219);
    const float base = (middle + mean - 16) / 219;
    const float edge = p.edge / 219 * clamp((base + 0.12) / 0.30, 0.5, 1.0);
    const float noise = p.noise / 219;
    const float a = spread / (spread + edge * edge);
    target.write(float4(a, base * (1 - a), spread / (spread + noise * noise) * (1 - a) * (p.broad ? 1 - a : 1), 0), at);
}

// The mean of the fits around, so that no block shows.
kernel void enhance_calm(texture2d<float, access::read> source [[texture(0)]],
                         texture2d<float, access::write> target [[texture(1)]],
                         constant Fit &p [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    const int2 last(source.get_width() - 1, source.get_height() - 1);
    float3 sum = 0;
    for (int j = -p.reach; j <= p.reach; j++) {
        for (int i = -p.reach; i <= p.reach; i++) {
            sum += source.read(uint2(clamp(int2(at) + int2(i, j), int2(0), last))).xyz;
        }
    }
    target.write(float4(sum / ((2 * p.reach + 1) * (2 * p.reach + 1)), 0), at);
}

// The finest one also gets the share of the detail that is no noise.
kernel void enhance_calm_fine(texture2d<float, access::read> source [[texture(0)]],
                              texture2d<float, access::write> target [[texture(1)]],
                              texture2d<float, access::read> quarter [[texture(2)]],
                              texture2d<float> eighth [[texture(3)]],
                              constant Fit &p [[buffer(0)]],
                              uint2 at [[thread_position_in_grid]]) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const int2 last(source.get_width() - 1, source.get_height() - 1);
    float3 sum = 0;
    for (int j = -p.reach; j <= p.reach; j++) {
        for (int i = -p.reach; i <= p.reach; i++) {
            sum += source.read(uint2(clamp(int2(at) + int2(i, j), int2(0), last))).xyz;
        }
    }
    const float spread = quarter.read(at).w * 255;
    const float2 uv = (float2(at) + 0.5) / (2 * float2(eighth.get_width(), eighth.get_height()));
    const float2 range = eighth.sample(smooth, uv, level(0)).yz * 255;
    const float noise = 0.9 + 0.02 * (range.y - range.x);
    const float real = spread * spread / (spread * spread + noise * noise);
    target.write(float4(sum / ((2 * p.reach + 1) * (2 * p.reach + 1)),
                        real * real * (1 - 0.4 * smoothstep(5.0, 14.0, spread))),
                 at);
}

// Past `least` and `most` it bends and stays within `room` of them.
static float limited(float v, float least, float most, float room) {
    if (v > most) {
        return most + room * (1 - exp(-(v - most) / room));
    }
    if (v < least) {
        return least - room * (1 - exp(-(least - v) / room));
    }
    return v;
}

fragment float4 enhance_fragment(Corner in [[stage_in]],
                                 constant Enhance &p [[buffer(0)]],
                                 texture2d<float> luma [[texture(0)]],
                                 texture2d<float> chroma [[texture(1)]],
                                 texture2d<float> half_size [[texture(2)]],
                                 texture2d<float> near_base [[texture(3)]],
                                 texture2d<float> far_base [[texture(4)]],
                                 texture2d<float> wide_base [[texture(5)]]) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const float2 size(luma.get_width(), luma.get_height());
    const float2 at = in.uv * size;
    const float2 pixel = 1 / size;
    const float c = luma.sample(smooth, in.uv).x * 255;
    const float soft = (luma.sample(smooth, in.uv + pixel * float2(-0.5, -0.5)).x
                        + luma.sample(smooth, in.uv + pixel * float2(0.5, -0.5)).x
                        + luma.sample(smooth, in.uv + pixel * float2(-0.5, 0.5)).x
                        + luma.sample(smooth, in.uv + pixel * float2(0.5, 0.5)).x) * (255.0 / 4);
    const auto of = [&](texture2d<float> t, float scale) {
        return t.sample(smooth, at / (scale * float2(t.get_width(), t.get_height())));
    };
    const float4 q = of(half_size, 2) * 255;
    const float4 a1 = of(near_base, 4);
    const float4 a2 = of(far_base, 16);
    const float4 a3 = of(wide_base, 32);

    // Detail: what is finer than the half size, without what is too small to be more than noise, and less where an edge is
    // strong already.
    const float range = q.z - q.y;
    const float hard = smoothstep(20.0, 100.0, range);
    float fine = 1.5 * (c - soft) + 4.5 * (soft - q.x);
    fine *= fine * fine / (fine * fine + 9);
    const float room = min(6.0, 0.5 * range) * (1 - 0.6 * hard) * p.detail + 0.01;
    const float v = limited(c + p.detail * a1.w * (1 - 0.7 * hard) * fine, q.y, q.z, room);

    // Light: what lies between the half size and the three bases, and a curve that moves the base only.
    const float l = (v - 16) / 219;
    const float l0 = (c - 16) / 219;
    const float l2 = (q.x - 16) / 219;
    const float b1 = a1.x * l0 + a1.y;
    const float b2 = a2.x * l0 + a2.y;
    const float b3 = a3.x * l0 + a3.y;
    float d = p.light * (1.5 * a1.z * (l2 - (a1.x * l2 + a1.y)) + 2.4 * a2.z * (b1 - b2) + 2.0 * a3.z * (b2 - b3));
    d *= d > 0 ? (1 + 0.5 * (1 - smoothstep(0.05, 0.35, b3))) * (1 + 0.5 * smoothstep(0.3, 0.8, l0))
               : 1 - 0.5 * smoothstep(0.35, 0.75, b3);

    const float2 colour = (chroma.sample(smooth, in.uv + p.shift).rg - 128.0 / 255) * p.chroma_gain;
    const float cb = colour.x, cr = colour.y;
    const float3 off(1.5748 * cr, -0.1873 * cb - 0.4681 * cr, 1.8556 * cb);
    const float most = max(off.r, max(off.g, off.b));
    const float least = min(off.r, min(off.g, off.b));
    const float pivot = 0.30;
    const float z = saturate(b2 + 0.6 * max(most, 0.0f));
    const float k = (z - pivot) / (1 - pivot);
    d += p.light * (z < pivot ? 0.25 * 4 * z * (1 - z) * (z - pivot) * smoothstep(0.05, 0.3, z)
                              : 0.10 * 6.75 * k * (1 - k) * (1 - k));
    const float cap = 43.3 / 255 * p.light + 1e-5;
    d = cap * tanh(d / cap);
    if (d > 0) {
        const float e = d / max(0.7 * (1 - l - most), 1e-4);
        d /= sqrt(1 + e * e);
    } else {
        const float e = saturate(l / 0.16);
        d *= e * (2 - e);
    }
    const float n = l + d;

    // Colour goes with the luma, so that nothing turns grey, and dull colours get a little more. No channel is pushed past
    // white.
    float f = pow((max(n, 0.0f) + 0.02) / (max(l0, 0.0f) + 0.02), n > l0 ? 1.0 : 0.5);
    const float strong = (most - least) / (l0 + most + 0.04);
    const float skin = (-0.766 * cb + 0.643 * cr) / (sqrt(cb * cb + cr * cr) + 1e-5);
    const float dull = smoothstep(0.02, 0.12, strong) * (1 - smoothstep(0.30, 0.75, strong))
                       * (1 - smoothstep(0.12, 0.42, most - least));
    f *= 1 + 0.8 * p.light * dull * (1 - 0.8 * smoothstep(0.80, 0.95, skin));
    f = min(f, max((1 - n) / (most + 1e-4), 1.0));

    // The user's sliders, as present_fragment has them.
    float3 rgb = (n - 0.5) * p.contrast + 0.5 + p.brightness + off * f * p.chroma;
    if (p.gamma != 1) {
        rgb = pow(saturate(rgb), p.gamma);
    }
    return float4(saturate(rgb) + pattern(in.at.xy), 1);
}

// A line of one colour, between two halves.
fragment float4 plain_fragment(Corner in [[stage_in]]) {
    return float4(1);
}
