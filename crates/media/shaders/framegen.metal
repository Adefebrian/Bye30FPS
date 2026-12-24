// Frame generation between two real frames A and B.
//
// Words used below:
// - "Motion picture": the size motion is estimated at. The frame itself, or a smaller copy for 4K.
// - Vector `v`: always the one for `B(p) = A(p + v)`, in motion picture pixels, also when it is stored
//   per cell of A. Something at `a` in A is at `a - v` in B, and at `a - v * t` at phase t.
// - Cell: 8x8 motion pixels. Hardware block: 16x16.
// - Level: one step of 8-bit luma.

// Vectors closer than this, in motion pixels, are the same motion.
constant float SAME_MOTION = 1.5;
constant float CELL = 8.0;
constant float BLOCK = 16.0;
constant float LEVELS = 255.0;

// A pixel that changes less than this between A and B stands still. Capture noise is about 1 level.
constant float STATIC_LEVELS = 2.5;
// Two neighbours that differ this much are an edge. Standing still means nothing without edges: a flat
// sky looks still however it moves.
constant float EDGE_LEVELS = 16.0;
// Still edges in one cell before it counts as HUD, both upright and level ones. In moving texture a few
// pixels match by chance, and a level line looks still for as long as the picture moves sideways.
constant int HUD_EDGES = 4;
// As many edges as a line all the way through a cell has. Only HUD if it continues something that is.
constant int STROKE_EDGES = 8;

struct PairInfo {
    float2 size;        // motion picture
    uint2 cells;        // cells across and down
    float2 global;      // median vector of the picture
    uint hud_radius;    // how far the HUD mask is widened, in pixels
    uint hud_active;    // whether the picture moves enough to tell HUD from scenery
};

struct RenderInfo {
    float2 full;        // output size
    float phase;
    float strength;
};

constexpr sampler smooth_clamped(coord::normalized, filter::linear, address::clamp_to_edge);

static bool inside(float2 p, float2 size) {
    // Beyond half a pixel from the edge the sampler invents the missing neighbours. A little of that is
    // allowed, because no vector is exact: otherwise the outermost pixels would be outside in both frames
    // whenever the picture moves along its edge.
    return all(p >= 0.25) && all(p <= size - 0.25);
}

// A smaller copy to estimate motion on: 1.5 times for 4K, and half for the backward direction. Two by two
// bilinear taps cover the source pixels that make one target pixel.
kernel void shrink_plane(texture2d<float> source [[texture(0)]],
                         texture2d<float, access::write> target [[texture(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(target.get_width(), target.get_height());
    float4 sum = 0.0;
    for (uint i = 0; i < 4; i++) {
        float2 offset = float2(i & 1, i >> 1) * 0.5 + 0.25;
        sum += source.sample(smooth_clamped, (float2(at) + offset) / size);
    }
    target.write(sum / 4.0, at);
}

// ---- HUD ------------------------------------------------------------------------------------------

// Nine pixels of one row in both frames, in levels: four, the next four, and the last one of A and B.
struct Row {
    float4 left_a, left_b, right_a, right_b;
    float2 last;
};

static float4 four_across(texture2d<float, access::read> luma, int2 at, int2 size) {
    return LEVELS * float4(luma.read(uint2(min(at, size - 1))).r,
                           luma.read(uint2(min(at + int2(1, 0), size - 1))).r,
                           luma.read(uint2(min(at + int2(2, 0), size - 1))).r,
                           luma.read(uint2(min(at + int2(3, 0), size - 1))).r);
}

static Row read_row(texture2d<float, access::read> luma_a, texture2d<float, access::read> luma_b, int2 at,
                    int2 size) {
    uint2 last = uint2(min(at + int2(8, 0), size - 1));
    return {four_across(luma_a, at, size), four_across(luma_b, at, size),
            four_across(luma_a, at + int2(4, 0), size), four_across(luma_b, at + int2(4, 0), size),
            LEVELS * float2(luma_a.read(last).r, luma_b.read(last).r)};
}

static int how_many(bool4 which) {
    int4 ones = int4(which);
    return ones.x + ones.y + ones.z + ones.w;
}

// How many of four pixels have a still edge between them and their neighbours. An edge stands still when one side of
// it does and it goes the same way in both frames. The other side may well move: that is what text straight on the
// picture looks like.
static int still_edges(float4 a, float4 b, float4 next_a, float4 next_b) {
    float4 in_a = next_a - a;
    float4 in_b = next_b - b;
    bool4 still = abs(a - b) < STATIC_LEVELS || abs(next_a - next_b) < STATIC_LEVELS;
    return how_many(still && min(abs(in_a), abs(in_b)) > EDGE_LEVELS && in_a * in_b > 0.0);
}

// Finds cells with still edges. Red: how sure it is HUD (0 or 1). Green: whether it is HUD if
// a cell nearby is, because every pixel is still or a still line runs through it.
// Two rows at a time and no array of the whole cell: the GPU sets aside memory for that in every thread it can run.
kernel void find_still_cells(texture2d<float, access::read> luma_a [[texture(0)]],
                             texture2d<float, access::read> luma_b [[texture(1)]],
                             texture2d<float, access::write> cells [[texture(2)]],
                             uint2 cell [[thread_position_in_grid]]) {
    int2 size = int2(luma_a.get_width(), luma_a.get_height());
    int2 corner = int2(cell) * int(CELL);
    int moving = 0;
    int upright = 0;
    int level = 0;
    Row row = read_row(luma_a, luma_b, corner, size);
    for (int y = 1; y <= 8; y++) {
        Row below = read_row(luma_a, luma_b, corner + int2(0, y), size);
        moving += how_many(abs(row.left_a - row.left_b) >= STATIC_LEVELS) +
                  how_many(abs(row.right_a - row.right_b) >= STATIC_LEVELS);
        upright += still_edges(row.left_a, row.left_b, float4(row.left_a.yzw, row.right_a.x),
                               float4(row.left_b.yzw, row.right_b.x)) +
                   still_edges(row.right_a, row.right_b, float4(row.right_a.yzw, row.last.x),
                               float4(row.right_b.yzw, row.last.y));
        level += still_edges(row.left_a, row.left_b, below.left_a, below.left_b) +
                 still_edges(row.right_a, row.right_b, below.right_a, below.right_b);
        row = below;
    }
    bool stroke = max(upright, level) >= STROKE_EDGES;
    cells.write(float4(min(upright, level) >= HUD_EDGES, moving == 0 || stroke, 0.0, 0.0), cell);
}

// Spreads HUD through those cells, so a flat panel behind text and the ends of long strokes count too. Each pass reaches 3 cells.
// The reach is limited because still is not the same as HUD: a clear sky behind a title is still as well.
kernel void grow_hud(texture2d<float, access::read> from [[texture(0)]],
                     texture2d<float, access::write> to [[texture(1)]],
                     uint2 cell [[thread_position_in_grid]]) {
    float2 own = from.read(cell).rg;
    int2 last = int2(from.get_width(), from.get_height()) - 1;
    if (own.r == 0.0 && own.g > 0.0) {
        for (int y = -3; y <= 3; y++) {
            for (int x = -3; x <= 3; x++) {
                uint2 p = uint2(clamp(int2(cell) + int2(x, y), int2(0), last));
                own.r = max(own.r, from.read(p).r);
            }
        }
    }
    to.write(float4(own, 0.0, 0.0), cell);
}

// Marks the cells that can hold HUD pixels. Text often ends just outside the cell that holds its edges.
kernel void widen_hud(texture2d<float, access::read> cells [[texture(0)]],
                      texture2d<float, access::write> near_hud [[texture(1)]],
                      uint2 cell [[thread_position_in_grid]]) {
    int2 last = int2(cells.get_width(), cells.get_height()) - 1;
    float hud = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            hud = max(hud, cells.read(uint2(clamp(int2(cell) + int2(x, y), int2(0), last))).r);
        }
    }
    near_hud.write(hud, cell);
}

// Marks the output pixels that belong to the HUD.
kernel void mark_hud(texture2d<float, access::read> luma_a [[texture(0)]],
                     texture2d<float, access::read> luma_b [[texture(1)]],
                     texture2d<float, access::read> near_hud [[texture(2)]],
                     texture2d<float, access::write> mask [[texture(3)]],
                     constant PairInfo &info [[buffer(0)]],
                     uint2 at [[thread_position_in_grid]]) {
    int2 size = int2(luma_a.get_width(), luma_a.get_height());
    float2 cell_size = CELL * float2(size) / info.size;
    if (near_hud.read(uint2((float2(at) + 0.5) / cell_size)).r == 0.0) {
        mask.write(0.0, at);
        return;
    }
    // A lone still pixel is chance. HUD comes in strokes, so it has at least two still neighbours.
    int reach = int(info.hud_radius) + 1;
    bool still[9][9];
    for (int y = -reach; y <= reach; y++) {
        for (int x = -reach; x <= reach; x++) {
            uint2 p = uint2(clamp(int2(at) + int2(x, y), int2(0), size - 1));
            still[y + reach][x + reach] =
                abs(luma_a.read(p).r - luma_b.read(p).r) * LEVELS < STATIC_LEVELS;
        }
    }
    bool marked = false;
    for (int y = 1; y < 2 * reach; y++) {
        for (int x = 1; x < 2 * reach; x++) {
            if (!still[y][x]) continue;
            int around = 0;
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) around += int(still[y + j][x + i]);
            }
            marked = marked || around >= 4;
        }
    }
    mask.write(float4(marked), at);
}

// ---- Motion ---------------------------------------------------------------------------------------

// Cost per pixel of disagreeing with the vectors around, in levels. Breaks ties in flat areas.
constant half ROUGHNESS = 0.4;
// Above this a cell has no counterpart in the other frame: it is covered there, or new.
constant half MATCH_FLOOR = 3.0;
constant half MATCH_CONTRAST = 0.25;
constant half NO_MATCH = 255.0;
// Hardware vectors among the nine around that have to agree before a vector is more than a guess.
constant int SUPPORT = 3;
// The hardware answers in whole pixels, and an error of half a pixel is visible as blur. This follows the
// slope of the picture to the best match nearby (Lucas-Kanade), in this many steps.
constant int SLOPE_STEPS = 4;
// Keeps the vector where it is along directions without detail, in squared levels.
constant float SLOPE_DAMPING = 20.0;
// The same for the change in brightness, in quads: most pictures do not change, so assume little.
constant float BRIGHTNESS_DAMPING = 3.0;
// Further than this from the start, the slope has led astray.
constant float SLOPE_REACH = 2.0;

// What is compared to find a match: 3x3 quads of 2x2 pixels, spread over 12x12.
constant int QUADS = 9;

struct Window {
    float2 centre;
    half4 values[QUADS];    // levels
    bool4 usable[QUADS];
    bool near_hud;
};

// Mean distance from the mean, in levels.
static half contrast_of(thread const Window &window) {
    half sum = 0.0;
    half seen = 0.0;
    for (int i = 0; i < QUADS; i++) {
        half4 use = half4(window.usable[i]);
        sum += dot(use, window.values[i]);
        seen += dot(use, half4(1.0));
    }
    half mean = sum / max(seen, 1.0h);
    half spread = 0.0;
    for (int i = 0; i < QUADS; i++) {
        spread += dot(half4(window.usable[i]), abs(window.values[i] - mean));
    }
    return spread / max(seen, 1.0h);
}

static float2 quad_spot(int i) {
    return (float2(i % 3, i / 3) - 1.0) * 4.0;
}

// The order of the four pixels does not matter as long as it is the same everywhere.
static half4 four_pixels(texture2d<half> image, float2 p, constant PairInfo &info) {
    return image.gather(smooth_clamped, p / info.size);
}

// Whether there may be HUD pixels here, going by the output of `widen_hud`.
static bool hud_near(float2 p, texture2d<half> near_hud) {
    float2 cells = float2(near_hud.get_width(), near_hud.get_height());
    // A linear sample is above zero when any of the four cells around is marked.
    return near_hud.sample(smooth_clamped, p / CELL / cells).r > 0.0h;
}

// Mean difference in levels between the window and `to` moved by `v`, for whole pixel vectors.
static half mismatch(thread const Window &window, float2 v, texture2d<half> to, texture2d<half> mask,
                     constant PairInfo &info) {
    half sum = 0.0;
    half count = 0.0;
    float2 corner = window.centre + v;
    bool all_inside = all(corner >= 6.0) && all(corner <= info.size - 6.0);
    for (int i = 0; i < QUADS; i++) {
        float2 p = corner + quad_spot(i);
        if (!all_inside && !(all(p >= 1.0) && all(p <= info.size - 1.0))) continue;
        half4 use = half4(window.usable[i]);
        if (window.near_hud) use *= half4(four_pixels(mask, p, info) == 0.0h);
        sum += dot(use, abs(window.values[i] - four_pixels(to, p, info) * half(LEVELS)));
        count += dot(use, half4(1.0));
    }
    return count < 9.0h ? NO_MATCH : sum / count;
}

// The mean difference of the quad middles in levels, and how many were compared.
static float2 left_over(thread const Window &window, thread const float *middles, float2 v,
                        texture2d<half> to, constant PairInfo &info) {
    float sum = 0.0;
    float count = 0.0;
    for (int i = 0; i < QUADS; i++) {
        float2 p = window.centre + quad_spot(i) + v;
        if (!all(window.usable[i]) || !inside(p, info.size)) continue;
        sum += abs(float(to.sample(smooth_clamped, p / info.size).r) * LEVELS - middles[i]);
        count += 1.0;
    }
    return float2(count < 3.0 ? float(NO_MATCH) : sum / count, count);
}

// Moves `start` to the best match nearby. Each quad counts as one sample at its middle. Returns the vector
// and the mean difference left, in levels.
static float3 follow_slope(thread const Window &window, float2 start, texture2d<half> from,
                           texture2d<half> to, constant PairInfo &info) {
    // Gather returns the pixels of a quad as bottom left, bottom right, top right, top left.
    float3 squares = float3(SLOPE_DAMPING, SLOPE_DAMPING, 0.0);  // xx, yy, xy
    float2 slopes[QUADS];
    float middles[QUADS];
    float2 all_slopes = 0.0;
    float used = 0.0;
    for (int i = 0; i < QUADS; i++) {
        float4 q = float4(window.values[i]);
        bool usable = all(window.usable[i]);
        float2 slope = 0.5 * float2(q.y + q.z - q.x - q.w, q.x + q.y - q.z - q.w);
        slopes[i] = usable ? slope : 0.0;
        middles[i] = dot(q, 0.25);
        squares += float3(slopes[i] * slopes[i], slopes[i].x * slopes[i].y);
        all_slopes += slopes[i];
        used += float(usable);
    }
    // The picture may also have become lighter or darker, which must not look like motion. So the fit has
    // a third unknown, the change in brightness, and this takes it out of the other two.
    float2 mean_slope = all_slopes / (used + BRIGHTNESS_DAMPING);
    squares -= float3(all_slopes * mean_slope, all_slopes.x * mean_slope.y);
    float determinant = squares.x * squares.y - squares.z * squares.z;
    float2 v = start;
    float2 before = left_over(window, middles, start, to, info);
    for (int step = 0; step < SLOPE_STEPS; step++) {
        float2 pull = 0.0;
        for (int i = 0; i < QUADS; i++) {
            float2 p = window.centre + quad_spot(i) + v;
            float off = float(to.sample(smooth_clamped, p / info.size).r) * LEVELS - middles[i];
            bool usable = all(window.usable[i]) && inside(p, info.size);
            pull += (slopes[i] - mean_slope) * (usable ? off : 0.0);
        }
        v -= float2(squares.y * pull.x - squares.z * pull.y,
                    squares.x * pull.y - squares.z * pull.x) / determinant;
    }
    float2 after = left_over(window, middles, v, to, info);
    // Moving on must not win by looking at less of the picture.
    bool better = distance(v, start) < SLOPE_REACH && after.x < before.x && after.y >= before.y;
    return better ? float3(v, after.x) : float3(start, before.x);
}

// Moves to the best of the eight places `step` pixels away, if one is better.
static void try_around(thread const Window &window, float step, thread float2 &best, thread half &best_error,
                       texture2d<half> to, texture2d<half> mask, constant PairInfo &info) {
    float2 start = best;
    for (int i = 0; i < 9; i++) {
        float2 v = start + float2(i % 3 - 1, i / 3 - 1) * step;
        half error = mismatch(window, v, to, mask, info);
        if (error < best_error) {
            best_error = error;
            best = v;
        }
    }
}

// The mean of the cell around `centre` in levels, from a half size picture: four linear samples cover it.
static float brightness(texture2d<half> picture, float2 centre, constant PairInfo &info) {
    float sum = 0.0;
    for (int i = 0; i < 4; i++) {
        float2 offset = float2(i & 1, i >> 1) * 4.0 - 2.0;
        sum += float(picture.sample(smooth_clamped, (centre + offset) / info.size).r);
    }
    return sum * LEVELS / 4.0;
}

struct RefineInfo {
    float direction;    // 1 when `from` is B, -1 when it is A
    float block;        // size of a hardware block in motion pixels
    float unit;         // motion pixels per unit of the hardware vectors
    uint has_guess;     // whether `guess` holds the refined vectors of the other frame
    uint2 blocks;       // hardware blocks across and down
};

// How much of the picture was found again. Read by the CPU to notice scene cuts.
struct Matches {
    // Cells with enough contrast to be judged, those of them with a counterpart, and cells without
    // contrast where `to` does have some.
    atomic_uint judged;
    atomic_uint matched;
    atomic_uint vanished;
    // Cells whose brightness was compared, and how many more of them are clearly lighter than darker.
    atomic_uint compared;
    atomic_int lighter;
    // To give the camera motion the precision that the hardware lacks: how many cells move with it, and
    // the sum of what they differ from it, in 1/256 pixel.
    atomic_uint camera;
    atomic_int camera_x, camera_y;
    // Cells with clear detail where the other frame, at the same place along the camera motion, has
    // nothing, and the reverse.
    atomic_uint more_detail;
    atomic_uint less_detail;
};
// Cells with less contrast than this match anything, so they say nothing.
constant half JUDGED_CONTRAST = 2.0;
// With this much contrast a cell has clear detail. A fade or a blur takes detail away little by little, so
// a cell that goes from here to nothing in one step shows something else.
constant half CLEAR_CONTRAST = 4.0;
// With this little there is nothing at all. Lower than what makes a cell judged: motion blur takes fine
// texture below that, and when the camera speeds up or slows down, many cells go there and back at once.
constant half EMPTY_CONTRAST = 1.0;
// Change in brightness from which a cell counts as fading: this many levels, and this share of its
// brightness above black. Dark pictures have so little contrast that only levels matter. In bright ones
// contrast grows along, and with it the change that still leaves a cell easy to find.
constant float FADE_LEVELS = 5.0;
constant float FADE_SHARE = 0.055;
constant float BLACK = 16.0;

// Finds the vector of each cell of `from`, starting from the hardware vectors.
// Output: v in red and green, contrast in blue, and in alpha whether the cell has a counterpart.
kernel void refine(texture2d<half> from [[texture(0)]],
                   texture2d<half> to [[texture(1)]],
                   texture2d<half> mask [[texture(2)]],
                   texture2d<half> near_hud [[texture(3)]],
                   texture2d<float> guess [[texture(4)]],
                   texture2d<float, access::write> field [[texture(5)]],
                   texture2d<half> half_from [[texture(6)]],
                   texture2d<half> half_to [[texture(7)]],
                   constant PairInfo &info [[buffer(0)]],
                   constant float2 *vectors [[buffer(1)]],
                   constant RefineInfo &refine [[buffer(2)]],
                   device Matches &matches [[buffer(3)]],
                   uint2 cell [[thread_position_in_grid]]) {
    // On a pixel corner, so that quads fall on whole pixels.
    float2 centre = (float2(cell) + 0.5) * CELL;
    int2 last = int2(refine.blocks) - 1;
    int2 own = min(int2(centre / refine.block), last);
    float2 camera = refine.direction * info.global;
    float2 global = round(camera);

    // The nine hardware vectors around, the camera, standing still, and two guesses.
    const int AROUND = 9;
    const int CANDIDATES = 13;
    float2 candidates[CANDIDATES];
    for (int i = 0; i < AROUND; i++) {
        int2 block = clamp(own + int2(i % 3, i / 3) - 1, int2(0), last);
        float2 v = vectors[block.y * int(refine.blocks.x) + block.x] * refine.unit;
        // HUD holds its block still. That says nothing about the scenery behind it.
        bool hud = info.hud_active && length(v) < 1.0 &&
                   hud_near((float2(block) + 0.5) * refine.block, near_hud);
        candidates[i] = hud ? global : v;
    }
    candidates[9] = global;
    candidates[10] = 0.0;
    candidates[11] = global;
    candidates[12] = global;
    if (refine.has_guess) {
        // What the other frame says about this place, and about where this cell went.
        uint2 cells = info.cells - 1;
        candidates[11] = refine.direction * guess.read(cell).xy;
        uint2 there = uint2(clamp((centre + candidates[4]) / CELL, 0.0, float2(cells)));
        candidates[12] = refine.direction * guess.read(there).xy;
        // Whole pixels, as `mismatch` needs.
        candidates[11] = round(candidates[11]);
        candidates[12] = round(candidates[12]);
    }

    Window window;
    window.centre = centre;
    window.near_hud = info.hud_active && hud_near(centre, near_hud);
    for (int i = 0; i < QUADS; i++) {
        float2 p = centre + quad_spot(i);
        window.usable[i] = all(p >= 1.0) && all(p <= info.size - 1.0);
        window.values[i] = four_pixels(from, p, info) * half(LEVELS);
        if (window.near_hud) window.usable[i] = window.usable[i] && four_pixels(mask, p, info) == 0.0h;
    }
    half contrast = contrast_of(window);

    half best_total = INFINITY;
    half best_error = NO_MATCH;
    float2 best = global;
    for (int c = 0; c < CANDIDATES; c++) {
        bool tried = false;
        for (int i = 0; i < c; i++) tried = tried || all(candidates[i] == candidates[c]);
        if (tried) continue;
        half rough = 0.0;
        for (int i = 0; i < AROUND; i++) {
            rough += min(half(distance(candidates[c], candidates[i])), 4.0h);
        }
        rough *= ROUGHNESS / half(AROUND);
        if (rough >= best_total) continue;
        half error = mismatch(window, candidates[c], to, mask, info);
        if (error + rough < best_total) {
            best_total = error + rough;
            best_error = error;
            best = candidates[c];
        }
    }

    // Scenery that comes in at the edge has no counterpart, however much some other place resembles it.
    float2 moved = centre + global;
    bool comes_in = !(all(moved >= CELL / 2.0) && all(moved <= info.size - CELL / 2.0));
    half good_enough = MATCH_CONTRAST * contrast;
    good_enough = comes_in ? min(MATCH_FLOOR, good_enough) : MATCH_FLOOR + good_enough;
    if (best_error < NO_MATCH && best_error > good_enough) {
        // The fast search of the hardware goes in steps of 4 pixels, too far apart for the slope.
        try_around(window, 2.0, best, best_error, to, mask, info);
    }
    if (best_error < NO_MATCH) {
        float3 finer = follow_slope(window, best, from, to, info);
        best = finer.xy;
        best_error = min(best_error, half(finer.z));
    }
    bool matched = best_error < good_enough;
    if (matched && comes_in) {
        int support = 0;
        for (int i = 0; i < AROUND; i++) support += int(distance(best, candidates[i]) < SAME_MOTION);
        matched = support >= SUPPORT;
    }
    if (!refine.has_guess) {
        bool judged = contrast > JUDGED_CONTRAST;
        float2 off = best - global;
        bool with_camera = judged && matched && length(off) < SAME_MOTION;
        // The same place in the other frame, followed along the camera motion. A cell that moves with the
        // camera was found there, so that needs no second look.
        half there = contrast;
        if (!with_camera) {
            Window other = window;
            for (int i = 0; i < QUADS; i++) {
                other.values[i] = four_pixels(to, centre + global + quad_spot(i), info) * half(LEVELS);
            }
            there = contrast_of(other);
        }
        // Detail that is gone was not found again either, and a cut to black has nothing else to show.
        // This only counts for the pair. The cell itself is as good a match as any flat one.
        bool vanished = !judged && there > JUDGED_CONTRAST;
        if (judged) {
            atomic_fetch_add_explicit(&matches.judged, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&matches.matched, uint(matched), memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&matches.vanished, uint(vanished), memory_order_relaxed);
        }
        if (!comes_in) {
            // Whatever moves, and wherever the camera goes, covers about as much detail as it uncovers.
            // So these two differ by much only when something appeared or went away on the spot.
            bool more = contrast > CLEAR_CONTRAST && there <= EMPTY_CONTRAST;
            bool less = there > CLEAR_CONTRAST && contrast <= EMPTY_CONTRAST;
            if (more) atomic_fetch_add_explicit(&matches.more_detail, 1, memory_order_relaxed);
            if (less) atomic_fetch_add_explicit(&matches.less_detail, 1, memory_order_relaxed);
        }
        if (with_camera) {
            atomic_fetch_add_explicit(&matches.camera, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&matches.camera_x, int(round(off.x * 256.0)), memory_order_relaxed);
            atomic_fetch_add_explicit(&matches.camera_y, int(round(off.y * 256.0)), memory_order_relaxed);
        }
        if ((judged || vanished) && !comes_in && !window.near_hud) {
            // A fade changes most of the picture, and in one direction. What merely moves differently from
            // the camera changes cells in both, which cancels. Every pixel counts here: the sparse window
            // would line up with regular patterns.
            float own = brightness(half_from, centre, info);
            float other = brightness(half_to, centre + global, info);
            float limit = max(FADE_LEVELS, FADE_SHARE * (max(own, other) - BLACK));
            int lighter = int(own - other > limit) - int(other - own > limit);
            atomic_fetch_add_explicit(&matches.compared, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&matches.lighter, lighter, memory_order_relaxed);
        }
    }
    if (!matched && comes_in) {
        best = camera;
    } else if (!matched) {
        // Covered in the other frame, or hidden by HUD. What gets covered is nearly always scenery, so
        // take the vector around that is closest to the camera's.
        float closest = INFINITY;
        for (int i = 0; i <= AROUND; i++) {
            int support = 0;
            for (int j = 0; j < AROUND; j++) {
                support += int(distance(candidates[i], candidates[j]) < SAME_MOTION);
            }
            float off = distance(candidates[i], global) + (support < SUPPORT ? 1000.0 : 0.0);
            if (off < closest) {
                closest = off;
                best = candidates[i];
            }
        }
        if (distance(best, camera) < 1.0) best = camera;
    }
    field.write(float4(refine.direction * best, float(contrast), float(matched)), cell);
}

// ---- Stray vectors ----------------------------------------------------------------------------------

// With this many of the nine sharing it, itself included, a vector stays: things thinner than a cell still have
// one above and below or beside them.
constant int KEEP = 3;
// So many of the nine have to agree on what replaces it.
constant int MAJORITY = 5;

// Replaces a vector that hardly anything around shares by the one that those around agree on.
kernel void mend(texture2d<float, access::read> from [[texture(0)]],
                 texture2d<float, access::write> to [[texture(1)]],
                 uint2 cell [[thread_position_in_grid]]) {
    int2 last = int2(from.get_width(), from.get_height()) - 1;
    float4 around[9];
    for (int i = 0; i < 9; i++) {
        around[i] = from.read(uint2(clamp(int2(cell) + int2(i % 3, i / 3) - 1, int2(0), last)));
    }
    float4 own = around[4];
    int best = 4;
    int most = 0;
    int shared = 0;
    for (int i = 0; i < 9; i++) {
        int agree = 0;
        for (int j = 0; j < 9; j++) agree += int(distance(around[i].xy, around[j].xy) < SAME_MOTION);
        if (i == 4) shared = agree;
        if (agree > most) {
            most = agree;
            best = i;
        }
    }
    bool stray = shared < KEEP && most >= MAJORITY;
    to.write(stray ? float4(around[best].xy, own.b, 0.0) : own, cell);
}

// ---- Picture --------------------------------------------------------------------------------------

// Cost in levels of showing a pixel from one frame only, when the other frame cannot have it.
constant half ONE_SIDED = 7.0;
// Extra cost when the vectors at the source do not confirm the candidate.
constant half UNCONFIRMED = 4.0;
// A cost above these is a wrong guess: start giving way to the real frame, and use only that.
constant half DOUBT_FROM = 14.0;
constant half DOUBT_FULL = 26.0;

constant float2 PLUS[5] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};

struct Pictures {
    texture2d<half> luma_a, luma_b, chroma_a, chroma_b, mask;
    texture2d<float> field_a, field_b;
};

// Where a pixel comes from.
struct Source {
    float2 a, b;        // normalized positions
    half share_b;       // how much of B, 0 to 1
    half cost;
};

static bool hidden_by_hud(float2 uv, thread const Pictures &in, bool near_hud) {
    return near_hud && in.mask.sample(smooth_clamped, uv).r > 0.0h;
}

// Whether two places look different.
static bool differs(float2 one, float2 other, texture2d<half> in_one, texture2d<half> in_other,
                    float2 texel) {
    half error = 0.0;
    for (int i = 0; i < 5; i++) {
        float2 offset = PLUS[i] * texel;
        error += abs(in_one.sample(smooth_clamped, one + offset).r -
                     in_other.sample(smooth_clamped, other + offset).r);
    }
    return error * half(LEVELS / 5.0) > ONE_SIDED;
}

// Whether the cells around move like this one. A lone vector is more likely a wrong match than a thing.
static bool supported(float2 at, float2 v, texture2d<float> field, float2 cells) {
    constexpr sampler nearest(coord::normalized, filter::nearest, address::clamp_to_edge);
    int agree = 0;
    for (int i = 1; i < 5; i++) {
        agree += int(distance(field.sample(nearest, (at + PLUS[i] * CELL) / cells).xy, v) < SAME_MOTION);
    }
    // Two, so corners of an object count.
    return agree >= 2;
}

// Judges showing `p` as something that moves by `v`.
static Source judge(float2 v, float2 p, thread const Pictures &in, constant PairInfo &info, float t,
                    float2 texel, bool near_hud) {
    float2 a = p + v * t;
    float2 b = p - v * (1.0 - t);
    Source out = {a / info.size, b / info.size, half(t), 0.0};
    bool in_a = inside(a, info.size) && !hidden_by_hud(out.a, in, near_hud);
    bool in_b = inside(b, info.size) && !hidden_by_hud(out.b, in, near_hud);
    constexpr sampler nearest(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 cells = float2(info.cells) * CELL;
    float4 at_a = in.field_a.sample(nearest, a / cells);
    float4 at_b = in.field_b.sample(nearest, b / cells);
    bool same_a = distance(at_a.xy, v) < SAME_MOTION;
    bool same_b = distance(at_b.xy, v) < SAME_MOTION;

    if (!in_a || !in_b) {
        out.share_b = in_b ? 1.0 : 0.0;
        bool confirmed = in_b ? same_b : same_a;
        out.cost = !in_a && !in_b ? 1000.0h : ONE_SIDED + (confirmed ? 0.0h : UNCONFIRMED);
        return out;
    }

    const float2 taps[9] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {2, 2}, {-2, 2}, {2, -2}, {-2, -2}};
    half error = 0.0;
    for (int i = 0; i < 9; i++) {
        float2 offset = taps[i] * texel;
        error += abs(in.luma_a.sample(smooth_clamped, out.a + offset).r -
                     in.luma_b.sample(smooth_clamped, out.b + offset).r);
    }
    out.cost = error * half(LEVELS / 9.0) + (same_a && same_b ? 0.0h : same_a || same_b ? 1.0h : UNCONFIRMED);

    // Something in front may hide this pixel in one frame. There the vector is that of what is in front.
    // The other frame shows the pixel itself, unless what it shows moves along with the front too.
    // Which of two layers is in front cannot be seen, but scenery moves with the camera and things in
    // front of it do not.
    // What is in front must itself be in both frames; new text on the picture is not.
    float own = distance(v, info.global);
    float2 front_a = at_a.xy / info.size;
    float2 front_b = at_b.xy / info.size;
    if (!same_a && at_a.a > 0.5 && distance(at_a.xy, info.global) > own &&
        (same_b || differs(out.b, out.b + front_a, in.luma_b, in.luma_a, texel)) &&
        !differs(out.a, out.a - front_a, in.luma_a, in.luma_b, texel) &&
        supported(a, at_a.xy, in.field_a, cells)) {
        half cost = ONE_SIDED + (same_b ? 0.0h : 1.0h);
        if (cost < out.cost) {
            out.share_b = 1.0;
            out.cost = cost;
        }
    } else if (!same_b && at_b.a > 0.5 && distance(at_b.xy, info.global) > own &&
               (same_a || differs(out.a, out.a - front_b, in.luma_a, in.luma_b, texel)) &&
               !differs(out.b, out.b + front_b, in.luma_b, in.luma_a, texel) &&
               supported(b, at_b.xy, in.field_b, cells)) {
        half cost = ONE_SIDED + (same_a ? 0.0h : 1.0h);
        if (cost < out.cost) {
            out.share_b = 0.0;
            out.cost = cost;
        }
    }
    return out;
}

// The vector of a cell. Only cells with a match know their motion better than in whole pixels.
static float2 exact(float4 cell, constant PairInfo &info) {
    bool camera = cell.a < 0.5 && distance(cell.xy, info.global) < 1.0;
    return camera ? info.global : cell.xy;
}

// The vectors to choose from at `p`: those of the four cells around in both frames, and the camera's.
static void vectors_around(float2 p, texture2d<float> field_a, texture2d<float> field_b,
                           constant PairInfo &info, thread float2 (&candidates)[9]) {
    int2 corner = int2(floor(p / CELL - 0.5));
    int2 last = int2(info.cells) - 1;
    for (int i = 0; i < 4; i++) {
        uint2 cell = uint2(clamp(corner + int2(i & 1, i >> 1), int2(0), last));
        candidates[2 * i] = exact(field_b.read(cell), info);
        candidates[2 * i + 1] = exact(field_a.read(cell), info);
    }
    candidates[8] = info.global;
}

static Source best_source(thread const float2 (&candidates)[9], float2 p, thread const Pictures &in,
                          constant PairInfo &info, float t, float2 texel, bool near_hud) {
    Source best;
    best.cost = INFINITY;
    for (int c = 0; c < 9; c++) {
        bool tried = false;
        for (int j = 0; j < c; j++) tried = tried || distance(candidates[c], candidates[j]) < 0.25;
        if (tried) continue;
        Source next = judge(candidates[c], p, in, info, t, texel, near_hud);
        if (next.cost < best.cost) best = next;
    }
    return best;
}

// ---- Torn places ------------------------------------------------------------------------------------

// Two cells that meet with a jump of more than this do not belong together, in levels.
constant half SEAM_LEVELS = 6.0;
// The rim of a thing is a seam as well. But it is a line, so a cell at it fits to all but this many of the
// eight around.
constant int RIM = 3;
// How torn the cells around are on average, 3 in each direction, before the place gives way to the soft picture,
// and from where on it does so fully.
constant int TORN_REACH = 3;
constant float TORN_FROM = 0.02;
constant float TORN_FULL = 0.08;
// How far the softening reaches, in cells.
constant int SOFT_REACH = 2;
// In one place there are two motions, the thing and what is behind it. This share of the cells around has
// others before the place gives way, and from the second on completely.
constant float STRAY_FROM = 0.05;
constant float STRAY_FULL = 0.15;
// Seams between two motions are rims, however many. They only count with this share of others.
constant float THIRD = 0.2;
// With vectors this far apart most are wrong matches, and so is the frame that they draw from. Both count again.
constant float ASTRAY_FROM = 120.0;
constant float ASTRAY_FULL = 240.0;
// That is where motions differ by the second of these, in motion pixels: pieces from so far apart are what one
// sees. Up to the first it takes this many times as much, because small steps hide in the picture and the
// sharper way of drawing is worth more.
constant float APART_FROM = 50.0;
constant float APART_FULL = 110.0;
constant float PATIENCE = 8.0;
// Cells that all draw from one frame alone show what the other does not have: 0 is half of each, 1 one alone.
// From the first on the soft picture leans to that frame, and from the second on it uses nothing else.
constant float ONE_FRAME_FROM = 0.0;
constant float ONE_FRAME_FULL = 0.5;

// What the middle of each cell is drawn from, halfway between the frames: the offset to its place in A, in motion
// pixels, and how much of B. The offset to the place in B is the same the other way.
kernel void choose_sources(texture2d<half> luma_a [[texture(0)]],
                           texture2d<half> luma_b [[texture(1)]],
                           texture2d<half> mask [[texture(2)]],
                           texture2d<float> field_a [[texture(3)]],
                           texture2d<float> field_b [[texture(4)]],
                           texture2d<float, access::write> chosen [[texture(5)]],
                           constant PairInfo &info [[buffer(0)]],
                           uint2 cell [[thread_position_in_grid]]) {
    Pictures in = {luma_a, luma_b, luma_a, luma_b, mask, field_a, field_b};
    float2 p = (float2(cell) + 0.5) * CELL;
    float2 candidates[9];
    vectors_around(p, field_a, field_b, info, candidates);
    float2 texel = 1.0 / float2(luma_a.get_width(), luma_a.get_height());
    Source best = best_source(candidates, p, in, info, 0.5, texel, info.hud_active != 0);
    chosen.write(float4(best.a * info.size - p, float(best.share_b), 0.0), cell);
}

// The picture at `p` as a cell with this source continues it, in levels.
static half shown(float4 source, float2 p, texture2d<half> luma_a, texture2d<half> luma_b,
                  constant PairInfo &info) {
    half a = luma_a.sample(smooth_clamped, (p + source.xy) / info.size).r;
    half b = luma_b.sample(smooth_clamped, (p - source.xy) / info.size).r;
    return mix(a, b, half(source.z)) * half(LEVELS);
}

// Red: how many of the eight cells around do not fit to this one where they meet, beyond what a rim explains.
// Green: whether any does not.
kernel void find_torn(texture2d<half> luma_a [[texture(0)]],
                      texture2d<half> luma_b [[texture(1)]],
                      texture2d<float, access::read> chosen [[texture(2)]],
                      texture2d<float, access::write> torn [[texture(3)]],
                      constant PairInfo &info [[buffer(0)]],
                      uint2 cell [[thread_position_in_grid]]) {
    int2 last = int2(info.cells) - 1;
    float4 own = chosen.read(cell);
    float2 middle = (float2(cell) + 0.5) * CELL;
    int seams = 0;
    for (int i = 0; i < 9; i++) {
        int2 step = int2(i % 3, i / 3) - 1;
        float4 other = chosen.read(uint2(clamp(int2(cell) + step, int2(0), last)));
        if (i == 4 || (distance(own.xy, other.xy) < SAME_MOTION / 2.0 && abs(own.z - other.z) < 0.5)) continue;
        // Two places where they meet.
        float2 meeting = middle + float2(step) * CELL / 2.0;
        float2 along = float2(-step.y, step.x) * 2.0;
        half jump = 0.0;
        for (int side = -1; side <= 1; side += 2) {
            float2 p = meeting + along * float(side);
            jump += abs(shown(own, p, luma_a, luma_b, info) - shown(other, p, luma_a, luma_b, info));
        }
        seams += int(jump / 2.0h > SEAM_LEVELS);
    }
    float beyond = float(max(seams - RIM, 0)) / float(8 - RIM);
    torn.write(float4(beyond, float(seams > 0), 0.0, 0.0), cell);
}

// Red and green: the vector that most cells around share. Blue: how torn the surroundings are, 0 to 1, soft
// towards the rest. Alpha: how much of B those cells draw halfway between the frames.
kernel void spread_torn(texture2d<float, access::read> from [[texture(0)]],
                        texture2d<float, access::read> chosen [[texture(1)]],
                        texture2d<float, access::write> to [[texture(2)]],
                        uint2 cell [[thread_position_in_grid]]) {
    const int SIDE = 2 * TORN_REACH + 1;
    int2 last = int2(from.get_width(), from.get_height()) - 1;
    float3 sources[SIDE * SIDE];
    float2 vectors[SIDE * SIDE];
    bool seam[SIDE * SIDE];
    float sum = 0.0;
    float weights = 0.0;
    for (int i = 0; i < SIDE * SIDE; i++) {
        int2 offset = int2(i % SIDE, i / SIDE) - TORN_REACH;
        uint2 p = uint2(clamp(int2(cell) + offset, int2(0), last));
        float weight = 1.0 - float(dot(float2(offset), float2(offset))) / float((TORN_REACH + 1) * (TORN_REACH + 1) * 2);
        float2 own = from.read(p).rg;
        sum += weight * own.r;
        weights += weight;
        seam[i] = own.g > 0.0;
        sources[i] = chosen.read(p).xyz;
        vectors[i] = sources[i].xy;
    }
    // The two motions that most cells share, among nine of them. The offsets are half the vectors.
    // Only cells with a seam count as others: in plain areas any vector will do.
    float2 first = 0.0;
    float2 main_motion = 0.0;
    float share_b = 0.5;
    int others = 0;
    for (int i = 0; i < SIDE * SIDE; i++) others += int(seam[i]);
    for (int round = 0; round < 2; round++) {
        int most = 0;
        int seams = 0;
        float2 found = first;
        for (int k = 0; k < 9; k++) {
            float2 v = vectors[(k / 3 * TORN_REACH) * SIDE + k % 3 * TORN_REACH];
            if (round == 1 && distance(v, first) < SAME_MOTION) continue;
            int agree = 0;
            int with_seam = 0;
            for (int i = 0; i < SIDE * SIDE; i++) {
                bool counted = round == 1 && distance(vectors[i], first) < SAME_MOTION;
                bool same = !counted && distance(vectors[i], v) < SAME_MOTION;
                agree += int(same);
                with_seam += int(same && seam[i]);
            }
            if (agree > most) {
                most = agree;
                seams = with_seam;
                found = v;
            }
        }
        if (round == 0) {
            first = found;
            // The mean of those that share it, so that it changes little from cell to cell.
            float3 total = 0.0;
            for (int i = 0; i < SIDE * SIDE; i++) {
                total += distance(vectors[i], first) < SAME_MOTION ? sources[i] : 0.0;
            }
            total /= float(max(most, 1));
            main_motion = 2.0 * total.xy;
            share_b = total.z;
        }
        others -= seams;
    }
    float stray = float(others) / float(SIDE * SIDE);
    float apart = 0.0;
    for (int i = 0; i < SIDE * SIDE; i++) {
        if (seam[i]) apart = max(apart, 2.0 * distance(vectors[i], first));
    }
    float patience = mix(PATIENCE, 1.0, smoothstep(APART_FROM, APART_FULL, apart));
    float torn = max(smoothstep(TORN_FROM, TORN_FULL, sum / weights / patience) * smoothstep(0.0, THIRD, stray),
                     smoothstep(STRAY_FROM, STRAY_FULL, stray / patience));
    share_b = mix(share_b, 0.5, smoothstep(ASTRAY_FROM, ASTRAY_FULL, apart));
    to.write(float4(main_motion, torn, share_b), cell);
}

// Spreads what `spread_torn` found over some cells, in one direction per pass. Where two motions meet, the
// picture then stretches from one to the other instead of breaking.
kernel void soften_torn(texture2d<float, access::read> from [[texture(0)]],
                        texture2d<float, access::write> to [[texture(1)]],
                        constant int2 &along [[buffer(1)]],
                        uint2 cell [[thread_position_in_grid]]) {
    int2 last = int2(from.get_width(), from.get_height()) - 1;
    float4 sum = 0.0;
    float weights = 0.0;
    for (int i = -SOFT_REACH; i <= SOFT_REACH; i++) {
        float weight = float(SOFT_REACH + 1 - abs(i));
        sum += weight * from.read(uint2(clamp(int2(cell) + along * i, int2(0), last)));
        weights += weight;
    }
    to.write(sum / weights, cell);
}

// ---- Drawing ----------------------------------------------------------------------------------------

// Samples the 2x2 pixels around `middle` with a Catmull-Rom filter, in the order of gather. Linear sampling
// blurs everything that moves by a fraction of a pixel a little.
static half4 sharp_pixels(texture2d<half> image, float2 middle, float2 size) {
    float2 first = middle * size - 1.0;     // the top left pixel, counted from pixel centres
    float2 whole = floor(first);
    half2 f = half2(first - whole);
    half2 f2 = f * f;
    half2 f3 = f2 * f;
    half2 w0 = -0.5h * f3 + f2 - 0.5h * f;
    half2 w1 = 1.5h * f3 - 2.5h * f2 + 1.0h;
    half2 w2 = -1.5h * f3 + 2.0h * f2 + 0.5h * f;
    half2 w3 = 0.5h * f3 - 0.5h * f2;

    // Each row of the 6x6 pixels around, already filtered sideways for the left and the right pixel.
    half2 rows[6];
    for (int y = 0; y < 3; y++) {
        half4 q0 = image.gather(smooth_clamped, (whole + float2(0, 2 * y)) / size);
        half4 q1 = image.gather(smooth_clamped, (whole + float2(2, 2 * y)) / size);
        half4 q2 = image.gather(smooth_clamped, (whole + float2(4, 2 * y)) / size);
        rows[2 * y] = half2(q0.w * w0.x + q0.z * w1.x + q1.w * w2.x + q1.z * w3.x,
                            q0.z * w0.x + q1.w * w1.x + q1.z * w2.x + q2.w * w3.x);
        rows[2 * y + 1] = half2(q0.x * w0.x + q0.y * w1.x + q1.x * w2.x + q1.y * w3.x,
                                q0.y * w0.x + q1.x * w1.x + q1.y * w2.x + q2.x * w3.x);
    }
    half2 top = rows[0] * w0.y + rows[1] * w1.y + rows[2] * w2.y + rows[3] * w3.y;
    half2 bottom = rows[1] * w0.y + rows[2] * w1.y + rows[3] * w2.y + rows[4] * w3.y;
    return half4(bottom, top.yx);
}

// Draws the picture at a phase between A and B. One thread per chroma sample, so four luma pixels.
template <bool SHARP>
kernel void render_between(texture2d<half> luma_a [[texture(0)]],
                           texture2d<half> luma_b [[texture(1)]],
                           texture2d<half> chroma_a [[texture(2)]],
                           texture2d<half> chroma_b [[texture(3)]],
                           texture2d<half> mask [[texture(4)]],
                           texture2d<float> field_a [[texture(5)]],
                           texture2d<float> field_b [[texture(6)]],
                           texture2d<half, access::write> luma [[texture(7)]],
                           texture2d<half, access::write> chroma [[texture(8)]],
                           texture2d<half> hud_around [[texture(9)]],
                           texture2d<float> torn [[texture(10)]],
                           constant PairInfo &info [[buffer(0)]],
                           constant RenderInfo &render [[buffer(1)]],
                           uint2 at [[thread_position_in_grid]]) {
    Pictures in = {luma_a, luma_b, chroma_a, chroma_b, mask, field_a, field_b};
    float2 texel = 1.0 / render.full;
    float t = render.phase;
    bool nearest_is_b = t > 0.5;
    float2 middle = float2(at * 2 + 1) * texel;     // between the four pixels, where the colour sits
    float2 p = middle * info.size;

    // The vectors of the four cells around, for both frames.
    float2 candidates[9];
    vectors_around(p, field_a, field_b, info, candidates);
    float2 low = INFINITY;
    float2 high = -INFINITY;
    for (int i = 0; i < 8; i++) {
        low = min(low, candidates[i]);
        high = max(high, candidates[i]);
    }

    // Vectors reach at most this far, so HUD further away cannot get in the way.
    float2 blended = field_b.sample(smooth_clamped, p / CELL / float2(info.cells)).xy;
    float2 from_a = p + blended * t;
    float2 from_b = p - blended * (1.0 - t);
    bool simple = all(high - low < 1.0) && all(min(from_a, from_b) >= 3.0) &&
                  all(max(from_a, from_b) <= info.size - 3.0);
    bool near_hud = info.hud_active != 0;
    if (near_hud && simple) {
        near_hud = hud_near(p, hud_around) || hud_near(from_a, hud_around) || hud_near(from_b, hud_around);
    }

    half strength = half(render.strength);
    float4 around = torn.sample(smooth_clamped, p / CELL / float2(info.cells));
    half whole = 1.0h - half(around.b);

    half4 real = nearest_is_b ? luma_b.gather(smooth_clamped, middle) : luma_a.gather(smooth_clamped, middle);
    half2 real_colour = nearest_is_b ? chroma_b.read(at).rg : chroma_a.read(at).rg;
    // In the order of gather.
    const uint2 places[4] = {uint2(0, 1), uint2(1, 1), uint2(1, 0), uint2(0, 0)};
    half4 made = 0.0;
    half4 trust = 0.0;
    half2 colour = 0.0;

    // Where the picture would be torn, both frames are laid over each other along the motion that most of the
    // surroundings share. That is soft, but without a choice to make there is nothing that could not fit.
    half4 soft = 0.0;
    half2 soft_colour = 0.0;
    if (whole < 1.0h) {
        float2 a = p + around.xy * t;
        float2 b = p - around.xy * (1.0 - t);
        // Fades out over the last pixels before the edge of a frame.
        float in_a = saturate(min(min(a.x, a.y), min(info.size.x - a.x, info.size.y - a.y)) / 16.0) + 0.001;
        float in_b = saturate(min(min(b.x, b.y), min(info.size.x - b.x, info.size.y - b.y)) / 16.0) + 0.001;
        // What only one frame has comes from that one alone.
        float only = smoothstep(ONE_FRAME_FROM, ONE_FRAME_FULL, abs(around.a - 0.5) * 2.0);
        float part_b = mix(t, around.a > 0.5 ? 1.0 : 0.0, only);
        half share_b = half(part_b * in_b / (part_b * in_b + (1.0 - part_b) * in_a));
        a /= info.size;
        b /= info.size;
        for (int i = 0; i < 4; i++) {
            float2 offset = (float2(places[i]) - 0.5) * texel;
            bool hud = near_hud && mask.read(at * 2 + places[i]).r > 0.0h;
            half between = mix(luma_a.sample(smooth_clamped, a + offset).r,
                               luma_b.sample(smooth_clamped, b + offset).r, share_b);
            soft[i] = hud ? real[i] : mix(real[i], between, strength);
        }
        soft_colour = mix(chroma_a.sample(smooth_clamped, a).rg, chroma_b.sample(smooth_clamped, b).rg, share_b);
        soft_colour = mix(real_colour, soft_colour, strength);
    }
    if (whole <= 0.0h) {
        for (int i = 0; i < 4; i++) luma.write(half4(soft[i]), at * 2 + places[i]);
        chroma.write(half4(soft_colour, 0.0h, 0.0h), at);
        return;
    }

    if (simple && !near_hud) {
        // One motion all around, which is nearly everywhere: the four pixels go together.
        float2 a = from_a / info.size;
        float2 b = from_b / info.size;
        half4 pixels_a, pixels_b;
        half error = 0.0;
        for (int i = 0; i < 4; i++) {
            float2 offset = (float2(places[i]) - 0.5) * texel;
            if (!SHARP) {
                pixels_a[i] = luma_a.sample(smooth_clamped, a + offset).r;
                pixels_b[i] = luma_b.sample(smooth_clamped, b + offset).r;
            }
            // And a ring around them, because four pixels can match by chance. Sampled at the exact places also
            // for the sharp filter: the whole pixels near them are up to one apart in A and B, which looks like a
            // wrong match at every edge.
            error += abs(luma_a.sample(smooth_clamped, a + offset * 5.0).r -
                         luma_b.sample(smooth_clamped, b + offset * 5.0).r);
        }
        if (SHARP) {
            pixels_a = sharp_pixels(luma_a, a, render.full);
            pixels_b = sharp_pixels(luma_b, b, render.full);
        }
        error += dot(abs(pixels_a - pixels_b), half4(1.0));
        made = mix(pixels_a, pixels_b, half(t));
        trust = 1.0h - smoothstep(DOUBT_FROM, DOUBT_FULL, error * half(LEVELS / 8.0));
        colour = mix(chroma_a.sample(smooth_clamped, a).rg, chroma_b.sample(smooth_clamped, b).rg, half(t));
        colour = mix(real_colour, colour, trust.x * strength);
    } else {
        for (int i = 0; i < 4; i++) {
            float2 uv = (float2(at * 2 + places[i]) + 0.5) * texel;
            if (near_hud && mask.read(at * 2 + places[i]).r > 0.0h) {
                made[i] = real[i];
                trust[i] = 0.0;
                colour += real_colour / 4.0h;
                continue;
            }
            Source best = best_source(candidates, uv * info.size, in, info, t, texel, near_hud);
            trust[i] = 1.0h - smoothstep(DOUBT_FROM, DOUBT_FULL, best.cost);
            made[i] = mix(luma_a.sample(smooth_clamped, best.a).r,
                          luma_b.sample(smooth_clamped, best.b).r, best.share_b);
            float2 to_colour = middle - uv;
            half2 made_colour = mix(chroma_a.sample(smooth_clamped, best.a + to_colour).rg,
                                    chroma_b.sample(smooth_clamped, best.b + to_colour).rg, best.share_b);
            colour += mix(real_colour, made_colour, trust[i] * strength) / 4.0h;
        }
    }
    made = mix(soft, mix(real, made, trust * strength), whole);
    colour = mix(soft_colour, colour, whole);
    for (int i = 0; i < 4; i++) luma.write(half4(made[i]), at * 2 + places[i]);
    chroma.write(half4(colour, 0.0h, 0.0h), at);
}

typedef decltype(render_between<false>) RenderBetween;
template [[host_name("render_between")]] kernel RenderBetween render_between<false>;
template [[host_name("render_between_sharp")]] kernel RenderBetween render_between<true>;
