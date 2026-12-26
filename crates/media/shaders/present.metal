// Draws a video frame into the window.

// Matches `Uniforms` in renderer.rs.
struct Present {
    // Where the picture goes, in clip space: left, top, right, bottom.
    float4 place;
    float luma_gain;
    float luma_offset;
    float chroma_gain;
    float gamma;
    // How much to sharpen, from 0 to 1.
    float sharpness;
    // Pixels of the video for each pixel of the target, at least 1. 0 if each is one of the target.
    float shrink;
    // Steps of the target from black to white.
    float steps;
    // How many pixels further right the picture is than usual. The noise goes along.
    float shift;
};

struct Corner {
    float4 at [[position]];
    float2 uv;
};

vertex Corner present_vertex(uint id [[vertex_id]], constant Present &p [[buffer(0)]]) {
    const float2 uv = float2(id & 1, id >> 1);
    return {float4(mix(p.place.xy, p.place.zw, uv), 0, 1), uv};
}

// From 0 to 1 how far a picture shrinks so much that fine lines may shimmer. 4K on a desktop of 3600 shrinks by 1.07 and has
// nothing that does yet.
static float shrinking(float shrink) {
    return saturate((shrink - 1.1) / 0.15);
}

// The shares of the pixels at -1, 0, 1 and 2 for a place `t` after the one at 0. `sharp` is Catmull-Rom, or where
// the picture shrinks a windowed sinc that lets through only what the target can show: the rest would shimmer.
// `soft` is a cubic B-spline. Each adds up to one.
static float4 sharp_shares(float t, float shrink) {
    const float4 cubic = float4(((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1,
                                ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t);
    const float shrinks = shrinking(shrink);
    if (shrinks == 0) {
        return cubic;
    }
    const float4 x = float4(1 + t, t, 1 - t, 2 - t);
    const float4 turn = max(x, 1e-4) * M_PI_F / min(shrink, 2.0f);
    const float4 window = cos(x * (M_PI_F / 4));
    const float4 share = sin(turn) / turn * window * window;
    return mix(cubic, share / (share.x + share.y + share.z + share.w), shrinks);
}

static float4 soft_shares(float t) {
    const float r = 1 - t;
    return float4(r * r * r, (3 * t - 6) * t * t + 4, (3 * r - 6) * r * r + 4, t * t * t) / 6;
}

// The luma at `uv`. A screen has other pixels than the video, and macOS scales the picture once more where the
// resolution of the desktop is not that of the panel. A linear filter blurs each time, so this one does not, and
// sharpens by as much as that costs. It stays in the range of the pixels around, so nothing gets a halo.
static float sharp_luma(texture2d<float> luma, float2 uv, float sharpness, float shrink) {
    constexpr sampler pixels(coord::pixel, address::clamp_to_edge, filter::nearest);
    const float2 at = uv * float2(luma.get_width(), luma.get_height()) - 0.5;
    const float2 corner = floor(at);
    const float2 t = at - corner;
    // Four blocks of four pixels, each below left, below right, above right, above left.
    const float4 a = luma.gather(pixels, corner);
    const float4 b = luma.gather(pixels, corner + float2(2, 0));
    const float4 c = luma.gather(pixels, corner + float2(0, 2));
    const float4 d = luma.gather(pixels, corner + 2);
    const float4x4 rows(float4(a.wz, b.wz), float4(a.xy, b.xy), float4(c.wz, d.wz), float4(c.xy, d.xy));
    const float sharp = dot(sharp_shares(t.x, shrink) * rows, sharp_shares(t.y, shrink));
    const float soft = dot(soft_shares(t.x) * rows, soft_shares(t.y));
    const float4 least = min(min(a, b), min(c, d));
    const float4 most = max(max(a, b), max(c, d));
    // At the full strength the lines of a small window shimmer more than with a linear filter, and at half of it less.
    const float strength = sharpness * (1 - 0.5 * shrinking(shrink));
    return clamp(sharp + (sharp - soft) * strength, min(min(least.x, least.y), min(least.z, least.w)),
                 max(max(most.x, most.y), max(most.z, most.w)));
}

// Makes up for the steps of the target: every pixel of the screen adds a noise of its own, always the same, because one that
// changes flickers on a slow panel (interleaved gradient noise, Jimenez 2014). Without it a picture whose levels are stretched
// has steps of one and of two next to each other in a sky. Up to one step either way and the less the more it is, so that a
// place is as rough on a step as between two. Towards black and white it goes down to what leaves them as they are.
static float3 dithered(float3 rgb, Corner in, constant Present &p) {
    const float2 pixel = in.at.xy - float2(p.shift, 0);
    const float even = fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715)))) * 2 - 1;
    const float triangular = sign(even) * (1 - sqrt(1 - abs(even)));
    return rgb + mix(float3(0.49 * even), float3(triangular), saturate(min(rgb, 1 - rgb) * p.steps)) / p.steps;
}

// What the video has at a place, as it came.
struct Signal {
    float luma;
    float2 chroma;
};

// A picture that AI made for the window needs no filter, so it does not pay for one.
static Signal signal_at(float2 uv, constant Present &p, texture2d<float> luma, texture2d<float> chroma) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const float y = p.shrink == 0 ? luma.read(uint2(uv * float2(luma.get_width(), luma.get_height()))).r
                                  : sharp_luma(luma, uv, p.sharpness, p.shrink);
    return {y, chroma.sample(smooth, uv).rg};
}

// BT.709 to R'G'B', with the sliders but for the gamma. The result keeps the curve of the video, which is what games are made
// for, and is shown as sRGB.
static float3 straight_colour(Signal s, constant Present &p) {
    const float y = s.luma * p.luma_gain + p.luma_offset;
    const float2 c = (s.chroma - 128.0 / 255.0) * p.chroma_gain;
    return float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
}

static float3 colour_of(Signal s, constant Present &p) {
    float3 rgb = straight_colour(s, p);
    if (p.gamma != 1) {
        rgb = pow(saturate(rgb), p.gamma);
    }
    return saturate(rgb);
}

fragment float4 present_fragment(Corner in [[stage_in]],
                                 constant Present &p [[buffer(0)]],
                                 texture2d<float> luma [[texture(0)]],
                                 texture2d<float> chroma [[texture(1)]]) {
    return float4(dithered(colour_of(signal_at(in.uv, p, luma, chroma), p), in, p), 1);
}

// To compare: the picture as macOS itself enlarges a video.
fragment float4 present_linear_fragment(Corner in [[stage_in]],
                                        constant Present &p [[buffer(0)]],
                                        texture2d<float> luma [[texture(0)]],
                                        texture2d<float> chroma [[texture(1)]]) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const Signal s = {luma.sample(smooth, in.uv).r, chroma.sample(smooth, in.uv).rg};
    return float4(dithered(colour_of(s, p), in, p), 1);
}

// And the line beside it, which is seen on any picture.
fragment float4 present_line_fragment() {
    return float4(0.8, 0.8, 0.8, 1);
}

// Matches `PushUniforms` in renderer.rs.
struct Push {
    float luma_gain;
    float chroma_gain;
    float gamma;
    // Share of the difference that is added, and the most of it.
    float gain;
    float cap;
    // Up to the first a difference is noise, from the second on it counts in full.
    float low;
    float high;
    // The most that a colour may get brighter, as a share of itself.
    float rise;
    // Where the old picture was, seen from the new one, in shares of its size.
    float2 back;
};

// What moves the colour `rgb` of the picture a little further in the direction in which it differs from the picture that the
// screen shows now, for a display whose pixels are slow: see response.rs. Needs nothing of how `rgb` was made. The difference
// is taken with the same linear filter for both, so where nothing changed there is none, and half the precision is enough.
// `straight` is the colour before the gamma, if it is `curved`.
static float3 further(float3 rgb, float3 straight, float2 uv, constant Push &p, texture2d<half> luma, texture2d<half> chroma,
                      texture2d<half> old_luma, texture2d<half> old_chroma, const bool curved) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const float2 before = uv + p.back;
    const half y = (luma.sample(smooth, uv).r - old_luma.sample(smooth, before).r) * half(p.luma_gain);
    const half2 c = (chroma.sample(smooth, uv).rg - old_chroma.sample(smooth, before).rg) * half(p.chroma_gain);
    half3 difference = half3(y + 1.5748h * c.y, y - 0.1873h * c.x - 0.4681h * c.y, y + 1.8556h * c.x);
    if (curved) {
        difference = half3(rgb - pow(saturate(straight - float3(difference)), p.gamma));
    }
    // One share for all three, or noise in one of them would change the colour.
    const half3 size = abs(difference);
    const half counts = smoothstep(half(p.low), half(p.high), max3(size.r, size.g, size.b));
    const half3 most = min(half(p.rise) * half3(rgb), half(p.cap));
    return float3(clamp(half(p.gain) * counts * difference, half3(-p.cap), most));
}

// `colour_of` with a push. What is drawn may be enlarged; the last four textures are the picture and the one before it as they
// came. `curved` is known when the shader is compiled: even a gamma that is not taken costs 0.1 ms here.
static float3 pushed(Signal s, float2 uv, constant Present &p, constant Push &push, texture2d<half> new_luma,
                     texture2d<half> new_chroma, texture2d<half> old_luma, texture2d<half> old_chroma, const bool curved) {
    const float3 straight = saturate(straight_colour(s, p));
    const float3 rgb = curved ? saturate(pow(straight, p.gamma)) : straight;
    return saturate(rgb + further(rgb, straight, uv, push, new_luma, new_chroma, old_luma, old_chroma, curved));
}

// While the gamma is neutral.
fragment float4 present_pushed_fragment(Corner in [[stage_in]],
    constant Present &p [[buffer(0)]], constant Push &push [[buffer(1)]],
    texture2d<float> luma [[texture(0)]], texture2d<float> chroma [[texture(1)]],
    texture2d<half> new_luma [[texture(2)]], texture2d<half> new_chroma [[texture(3)]],
    texture2d<half> old_luma [[texture(4)]], texture2d<half> old_chroma [[texture(5)]]) {
    const Signal s = signal_at(in.uv, p, luma, chroma);
    const float3 rgb = pushed(s, in.uv, p, push, new_luma, new_chroma, old_luma, old_chroma, false);
    return float4(dithered(rgb, in, p), 1);
}

// With any gamma.
fragment float4 present_pushed_gamma_fragment(Corner in [[stage_in]],
    constant Present &p [[buffer(0)]], constant Push &push [[buffer(1)]],
    texture2d<float> luma [[texture(0)]], texture2d<float> chroma [[texture(1)]],
    texture2d<half> new_luma [[texture(2)]], texture2d<half> new_chroma [[texture(3)]],
    texture2d<half> old_luma [[texture(4)]], texture2d<half> old_chroma [[texture(5)]]) {
    const Signal s = signal_at(in.uv, p, luma, chroma);
    const float3 rgb = pushed(s, in.uv, p, push, new_luma, new_chroma, old_luma, old_chroma, true);
    return float4(dithered(rgb, in, p), 1);
}

// The same three into a target that has room above white, see glow.metal. It has so many steps that none is seen.
fragment float4 present_bright_fragment(Corner in [[stage_in]],
    constant Present &p [[buffer(0)]], constant Glow &glow [[buffer(2)]], constant uint &white [[buffer(3)]],
    texture2d<float> luma [[texture(0)]], texture2d<float> chroma [[texture(1)]], texture2d<float> map [[texture(6)]]) {
    const Signal s = signal_at(in.uv, p, luma, chroma);
    return float4(glow_brighter(colour_of(s, p), glow_gain(s.luma, s.chroma, in.uv, glow, white, map)), 1);
}

fragment float4 present_bright_pushed_fragment(Corner in [[stage_in]],
    constant Present &p [[buffer(0)]], constant Push &push [[buffer(1)]],
    constant Glow &glow [[buffer(2)]], constant uint &white [[buffer(3)]],
    texture2d<float> luma [[texture(0)]], texture2d<float> chroma [[texture(1)]],
    texture2d<half> new_luma [[texture(2)]], texture2d<half> new_chroma [[texture(3)]],
    texture2d<half> old_luma [[texture(4)]], texture2d<half> old_chroma [[texture(5)]], texture2d<float> map [[texture(6)]]) {
    const Signal s = signal_at(in.uv, p, luma, chroma);
    const float3 rgb = pushed(s, in.uv, p, push, new_luma, new_chroma, old_luma, old_chroma, false);
    return float4(glow_brighter(rgb, glow_gain(s.luma, s.chroma, in.uv, glow, white, map)), 1);
}

fragment float4 present_bright_pushed_gamma_fragment(Corner in [[stage_in]],
    constant Present &p [[buffer(0)]], constant Push &push [[buffer(1)]],
    constant Glow &glow [[buffer(2)]], constant uint &white [[buffer(3)]],
    texture2d<float> luma [[texture(0)]], texture2d<float> chroma [[texture(1)]],
    texture2d<half> new_luma [[texture(2)]], texture2d<half> new_chroma [[texture(3)]],
    texture2d<half> old_luma [[texture(4)]], texture2d<half> old_chroma [[texture(5)]], texture2d<float> map [[texture(6)]]) {
    const Signal s = signal_at(in.uv, p, luma, chroma);
    const float3 rgb = pushed(s, in.uv, p, push, new_luma, new_chroma, old_luma, old_chroma, true);
    return float4(glow_brighter(rgb, glow_gain(s.luma, s.chroma, in.uv, glow, white, map)), 1);
}
