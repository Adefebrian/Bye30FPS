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
    // Pixels of the video for each pixel of the target, at least 1.
    float shrink;
};

struct Corner {
    float4 at [[position]];
    float2 uv;
};

vertex Corner present_vertex(uint id [[vertex_id]], constant Present &p [[buffer(0)]]) {
    const float2 uv = float2(id & 1, id >> 1);
    return {float4(mix(p.place.xy, p.place.zw, uv), 0, 1), uv};
}

// The shares of the pixels at -1, 0, 1 and 2 for a place `t` after the one at 0. `sharp` is Catmull-Rom, or where
// the picture shrinks a windowed sinc that lets through only what the target can show: the rest would shimmer.
// `soft` is a cubic B-spline. Each adds up to one.
static float4 sharp_shares(float t, float shrink) {
    const float4 cubic = float4(((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1,
                                ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t);
    // 4K on a desktop of 3600 shrinks by 1.07 and has nothing that shimmers yet.
    const float shrinks = saturate((shrink - 1.1) / 0.15);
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
    return clamp(sharp + (sharp - soft) * sharpness, min(min(least.x, least.y), min(least.z, least.w)),
                 max(max(most.x, most.y), max(most.z, most.w)));
}

// Between -0.5 and 0.5 steps of the screen, for each of its pixels always the same (interleaved gradient noise, Jimenez
// 2014). Without it a picture whose levels are stretched has steps of one and of two next to each other in a sky. What
// falls on a step of its own keeps it, and black stays black.
static float pattern(float2 pixel) {
    return (fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715)))) - 0.5) * 0.98 / 255;
}

// BT.709 to R'G'B'. The result keeps the curve of the video, which is what games are made for, and is shown
// as sRGB.
fragment float4 present_fragment(Corner in [[stage_in]],
                                 constant Present &p [[buffer(0)]],
                                 texture2d<float> luma [[texture(0)]],
                                 texture2d<float> chroma [[texture(1)]]) {
    constexpr sampler smooth(filter::linear, address::clamp_to_edge);
    const float y = sharp_luma(luma, in.uv, p.sharpness, p.shrink) * p.luma_gain + p.luma_offset;
    const float2 c = (chroma.sample(smooth, in.uv).rg - 128.0 / 255.0) * p.chroma_gain;
    float3 rgb = float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
    if (p.gamma != 1) {
        rgb = pow(saturate(rgb), p.gamma);
    }
    return float4(saturate(rgb) + pattern(in.at.xy), 1);
}
