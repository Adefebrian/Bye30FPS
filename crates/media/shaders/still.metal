// What stands still on the screen while the scene behind it moves: text, symbols, the frame of a map. Whoever makes pictures
// out of moved ones must not see it, or it is carried along with the scene and appears twice. So what is around it goes on
// over its place, and at the end it comes back from the real frames. All at half the size of the frame, once per pair.
//
// The scene is what its motion explains: it was in A where the vector says. Text is not, it was at the same place in A,
// although what is around it moved. While most of the picture moves, one pair is enough to know a place with contrast that is as it
// was, also if it only got brighter or darker as a whole, because the scene shines through: around text on something dark there is
// often no motion to be found. The rest takes some pairs. A thing that crosses a scene at rest is safe, because most of what is
// around it does not move.
//
// What is known is not lost because something bright passes behind it. It goes when most of what is known around it goes, too. And a
// place without contrast between known ones, such as a field of a map, becomes known with time. In a bar it belongs to them at once.
//
// Someone whom the camera follows stands still on the screen as well, until he moves or light falls on him. If the engine had not
// seen him before, there would be nothing to show then. So it only misses what has been the same for a while, as far as is known.

struct StillInfo {
    Inside inside;
    float cell;         // of the motion, in pixels of the frame
    float unit;         // of its vectors, in pixels of the frame
    uint moves;         // whether most of the picture does
    uint pairs;         // how many were looked at before, one after the other
};

constant float STILL_NOISE = 3.5 / 255.0;    // the capture card changes a pixel by up to 2 steps on its own
constant float STILL_DETAIL = 14.0 / 255.0;  // less is texture or noise
constant float STILL_CONTRAST = 28.0 / 255.0;    // between a pixel and those up to 2 beside it
constant float STILL_LIKE = 0.35;            // detail is the same if it changes by no more than this share
constant float STILL_UNLIKE = 0.35;          // and another one if it changes by more than this
constant float STILL_ALIKE = 0.12;           // a place is the same if the variance of the change is no more than this share
constant float STILL_GRAIN = 4.0 / (255.0 * 255.0);  // the variance that the capture card adds to a change
constant float STILL_SLOW = 2.0;             // pixels per pair, less says nothing
constant int STILL_AROUND = 9;               // so many of 25 vectors around have to be faster than that
constant int STILL_MOST = 13;                // and so many to know after one pair
constant float STILL_STEP = 0.15;            // of a count that is full at 1
constant float STILL_CORNER = 14.0 / 255.0;  // a change in every direction, so that it is no straight edge
constant float STILL_FAINT = 6.0 / 255.0;    // the same where the scene shines through
constant int STILL_BESIDE = 3;               // of 16 places around, to belong to them
constant uint STILL_BETWEEN = 200;           // places to the known ones on all four sides, at most
constant uint STILL_NARROW = 24;             // and from one side to the other if it is in a bar
constant float STILL_AGE = 1.0 / 12.0;       // so many pairs without a change until the engine does not see it any more
constant float STILL_OLD = 0.99;             // which is then
constant float STILL_TWICE = 0.4;
constant float STILL_SURE = 0.7;
constant float STILL_FIRST = 0.87;
constant int STILL_DENSE = 5;                // so many of 25 places have to agree, single ones are chance

// What a pair says about a place, besides the count.
constant uint STILL_STAYED = 1;         // or
constant uint STILL_CHANGED = 2;        // or neither
constant uint STILL_EDGE = 4;           // it is as it was, but may be a straight edge
constant uint STILL_SAME = 8;           // it is as it was, or only got brighter or darker as a whole

constexpr sampler still_linear(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler still_pixels(coord::pixel, address::clamp_to_edge, filter::nearest);

// How far the nearest known places are, in places: to the left, to the right, above and below. For this pair and for the next one. One
// thread per row.
kernel void still_across(texture2d<float, access::read> known [[texture(0)]],
                         device uchar4 *reach [[buffer(1)]],
                         uint row [[thread_position_in_grid]]) {
    uint width = known.get_width();
    uint left = 255;
    uint right = 255;
    for (uint i = 0; i < width; i++) {
        left = known.read(uint2(i, row)).r > STILL_SURE ? 0 : min(left + 1, 255u);
        reach[row * width + i].x = uchar(left);
        uint k = width - 1 - i;
        right = known.read(uint2(k, row)).r > STILL_SURE ? 0 : min(right + 1, 255u);
        reach[row * width + k].y = uchar(right);
    }
}

// One thread per column.
kernel void still_down(texture2d<float, access::read> known [[texture(0)]],
                       device uchar4 *reach [[buffer(1)]],
                       uint column [[thread_position_in_grid]]) {
    uint width = known.get_width();
    uint height = known.get_height();
    uint above = 255;
    uint below = 255;
    for (uint i = 0; i < height; i++) {
        above = known.read(uint2(column, i)).r > STILL_SURE ? 0 : min(above + 1, 255u);
        reach[i * width + column].z = uchar(above);
        uint k = height - 1 - i;
        below = known.read(uint2(column, k)).r > STILL_SURE ? 0 : min(below + 1, 255u);
        reach[k * width + column].w = uchar(below);
    }
}

// x: how bright a place is, four pixels together. y: its detail.
static float2 look_at(texture2d<float> luma, float2 p, float2 full, constant Inside &inside) {
    float sum = 0.0;
    for (int i = 0; i < 9; i++) {
        float2 q = p + float2(float(i % 3 - 1), float(i / 3 - 1)) * 5.0;
        if (i != 4) sum += luma.sample(still_linear, continued(q, inside) / full).r;
    }
    float own = luma.sample(still_linear, continued(p, inside) / full).r;
    return float2(own, own - sum / 8.0);
}

// Six by six pixels of both frames.
struct Around {
    float range;    // the largest difference in B
    float corner;   // how much B changes in the direction in which it changes least: a line does not change along itself, a letter does
    float2 along;   // that direction
    bool opaque;    // whether the four in the middle are as they were
    bool alike;     // whether all are, but for brighter or darker as a whole, and there is something to be seen
    float less;     // variance of the frame that has less of it
    float more;
    float change;   // and of the change from A to B
};

static Around look_around(texture2d<float> luma_a, texture2d<float> luma_b, float2 p) {
    float low = 1.0;
    float high = 0.0;
    float mean[9];
    float4 sum = 0.0;       // of A, of B and of the change
    float4 squares = 0.0;
    float most = 0.0;
    for (int i = 0; i < 9; i++) {
        float2 q = p + float2(float(i % 3 - 1), float(i / 3 - 1)) * 2.0;
        float4 a = luma_a.gather(still_pixels, q);
        float4 b = luma_b.gather(still_pixels, q);
        float4 d = b - a;
        low = min(low, min(min(b.x, b.y), min(b.z, b.w)));
        high = max(high, max(max(b.x, b.y), max(b.z, b.w)));
        mean[i] = 0.25 * (b.x + b.y + b.z + b.w);
        sum += float4(a.x + a.y + a.z + a.w, 4.0 * mean[i], d.x + d.y + d.z + d.w, 0.0) / 36.0;
        squares += float4(dot(a, a), dot(b, b), dot(d, d), 0.0) / 36.0;
        if (i == 4) most = max(max(abs(d.x), abs(d.y)), max(abs(d.z), abs(d.w)));
    }
    float4 variance = squares - sum * sum;
    float across = 0.0;
    float down = 0.0;
    float both = 0.0;
    for (int i = 0; i < 4; i++) {
        int k = i + i / 2;
        float x = 0.5 * (mean[k + 1] + mean[k + 4] - mean[k] - mean[k + 3]);
        float y = 0.5 * (mean[k + 3] + mean[k + 4] - mean[k] - mean[k + 1]);
        across += 0.25 * x * x;
        down += 0.25 * y * y;
        both += 0.25 * x * y;
    }
    float least = 0.5 * (across + down) - length(float2(0.5 * (across - down), both));
    // Of the two ways to write it the longer one, the other may be nothing but rounding.
    float2 along = across > down ? float2(both, least - across) : float2(least - down, both);
    float less = min(variance.x, variance.y);
    Around around;
    around.range = high - low;
    around.corner = sqrt(max(least, 0.0));
    around.along = along / max(length(along), 1e-6);
    around.opaque = most < STILL_NOISE;
    around.alike = less > 4.0 * STILL_GRAIN && variance.z < STILL_ALIKE * less + STILL_GRAIN;
    around.less = less;
    around.more = max(variance.x, variance.y);
    around.change = variance.z;
    return around;
}

// The variance of the change over the same pixels, if they were in A at another place.
static float change_from(texture2d<float> luma_a, texture2d<float> luma_b, float2 p, float2 v) {
    float sum = 0.0;
    float squares = 0.0;
    for (int i = 0; i < 9; i++) {
        float2 q = p + float2(float(i % 3 - 1), float(i / 3 - 1)) * 2.0;
        float4 d = luma_b.gather(still_pixels, q) - luma_a.gather(still_pixels, q + round(v));
        sum += (d.x + d.y + d.z + d.w) / 36.0;
        squares += dot(d, d) / 36.0;
    }
    return squares - sum * sum;
}

// r: how sure it is that this place stands still in front of something that moves. g: what this pair said. `motion` says for cells
// of B where they were in A.
kernel void still_count(texture2d<float> luma_a [[texture(0)]],
                        texture2d<float> luma_b [[texture(1)]],
                        texture2d<float> motion [[texture(2)]],
                        texture2d<float, access::read> before [[texture(3)]],
                        texture2d<float, access::write> said [[texture(4)]],
                        constant StillInfo &info [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    if (!is_inside(at * 2, info.inside)) {
        said.write(float4(0.0), at);
        return;
    }
    float2 full = float2(luma_b.get_width(), luma_b.get_height());
    float2 p = float2(at) * 2.0 + 1.0;
    float2 b = look_at(luma_b, p, full, info.inside);
    float2 a = look_at(luma_a, p, full, info.inside);
    Around around = look_around(luma_a, luma_b, p);
    bool opaque = around.opaque;
    bool detailed = abs(b.y) > STILL_DETAIL;
    bool same = opaque || around.alike || (detailed && abs(b.y - a.y) < STILL_LIKE * abs(b.y) + STILL_NOISE);

    // The cell here may have found the text, or what moves behind it. So also what moves around it.
    float2 grid = float2(motion.get_width(), motion.get_height()) * info.cell;
    float2 own = motion.sample(still_linear, p / grid).rg * info.unit;
    float2 sum = 0.0;
    int moving = 0;
    for (int i = 0; i < 25; i++) {
        float2 q = p + float2(float(i % 5 - 2), float(i / 5 - 2)) * 16.0;
        float2 v = motion.sample(still_linear, q / grid).rg * info.unit;
        if (length(v) > STILL_SLOW) {
            moving++;
            sum = sum + v;
        }
    }
    // Whether this very place moved, going by its own cell. An edge that slides along itself stays the same as well.
    float2 off = length(own) > STILL_SLOW ? abs(b - look_at(luma_a, p + own, full, info.inside)) : float2(1.0);
    float unlike = STILL_UNLIKE * abs(b.y) + STILL_NOISE;
    bool explained = off.x < STILL_DETAIL && off.y < unlike;

    // A stroke beside places that are known belongs to them.
    int2 end = int2(int(before.get_width()) - 1, int(before.get_height()) - 1);
    int known = 0;
    for (int i = 0; i < 16 && info.pairs > 0; i++) {
        int2 way = int2(i % 8 % 3 - 1, i % 8 / 3 - 1);
        if (i % 8 == 4) way = int2(1, 1);
        int far = i < 8 ? 2 : 4;
        int2 q = clamp(int2(int(at.x) + way.x * far, int(at.y) + way.y * far), int2(0, 0), end);
        if (before.read(uint2(q)).r > STILL_SURE) known++;
    }
    bool strong = info.moves != 0 && ((opaque && around.range > STILL_CONTRAST) || around.alike);
    float count = info.pairs == 0 ? 0.0 : before.read(at).r;
    // A straight edge may have slid along itself, so it has to be seen twice. But not at the start, where nothing is known yet.
    float at_once = around.corner > STILL_CORNER ? 1.0 : info.pairs == 0 ? STILL_FIRST : STILL_TWICE;
    // Whether the motion here, or else around here, explains the place better than that it stands still, or clearly worse.
    float2 way = length(own) > STILL_SLOW ? own : moving > 0 ? sum / float(moving) : float2(0.0);
    uint says = strong && opaque ? STILL_EDGE : 0;
    bool proven = false;
    if (length(way) > STILL_SLOW && around.more > 2.0 * STILL_GRAIN) {
        float moved = change_from(luma_a, luma_b, p, way);
        proven = moved > 1.5 * around.change + STILL_GRAIN;
        if (moved < 0.7 * around.change || around.change > around.more) {
            says |= STILL_CHANGED;
        } else if (proven && around.change < around.less) {
            says |= STILL_STAYED;
        }
    } else if (around.more > 2.0 * STILL_GRAIN) {
        says |= around.change < 0.5 * around.less ? STILL_STAYED : around.change > around.more ? STILL_CHANGED : 0;
    }
    if (opaque || around.change < STILL_ALIKE * around.less + 2.0 * STILL_GRAIN || (says & STILL_STAYED) != 0) says |= STILL_SAME;
    if (strong && (opaque ? around.corner > STILL_CORNER || known >= STILL_BESIDE
                          : proven && (around.corner > STILL_FAINT || known >= STILL_BESIDE))) {
        // Whatever the vector here says: from one letter to the next one like it fits, too.
        count = 1.0;
    } else if (count > STILL_SURE) {
        // `still_settle` asks those around.
    } else if (!same) {
        // A flat place says nothing about what shines through.
        if (detailed || abs(b.x - a.x) > 4.0 * STILL_NOISE) count -= 3.0 * STILL_STEP;
    } else if (explained) {
        // From one stroke to the next fits, too.
        count -= STILL_STEP;
    } else if (strong && opaque) {
        count += at_once;
    } else if (moving >= STILL_AROUND) {
        off = min(off, abs(b - look_at(luma_a, p + sum / float(moving), full, info.inside)));
        if (opaque && moving >= STILL_MOST && off.x > STILL_DETAIL) {
            // Between the places where a thing was and will be the scene is at rest as well, but not for long.
            count += info.moves != 0 ? at_once : STILL_STEP;
        } else if (detailed && off.y > unlike) {
            count += STILL_STEP;
        }
    }
    said.write(float4(saturate(count), float(says) / 255.0, 0.0, 0.0), at);
}

static uint said_of(texture2d<float, access::read> said, uint2 at) { return uint(said.read(at).g * 255.0 + 0.5); }

static bool is_between(const device uchar4 *reach, uint2 at, uint width) {
    uchar4 far = reach[at.y * width + at.x];
    return max(max(uint(far.x), uint(far.y)), max(uint(far.z), uint(far.w))) <= STILL_BETWEEN;
}

// Whether a place lies in a bar or the like, with an outline that is known.
static bool is_within(const device uchar4 *reach, uint2 at, uint width) {
    uchar4 far = reach[at.y * width + at.x];
    return is_between(reach, at, width) && min(uint(far.x) + uint(far.y), uint(far.z) + uint(far.w)) <= STILL_NARROW;
}

// Whether the edge at `p` runs across or down and leads to a corner that stands still, the same in both frames all the way. So do
// frames and rules around text. The edges of a scene that moves are aslant, or their ends move.
static bool leads_to_corner(texture2d<float> luma_a, texture2d<float> luma_b, texture2d<float, access::read> said, float2 p) {
    float2 full = float2(luma_b.get_width(), luma_b.get_height());
    Around around = look_around(luma_a, luma_b, p);
    float2 along = abs(around.along);
    if (min(along.x, along.y) > 0.06) return false;
    along = along.x > along.y ? float2(4.0, 0.0) : float2(0.0, 4.0);
    float here = luma_b.sample(still_linear, p / full).r;
    for (int side = -1; side <= 1; side += 2) {
        for (int i = 1; i <= 48; i++) {
            float2 q = p + along * float(i * side);
            if (any(q < 0.0) || any(q > full - 1.0)) break;
            float a = luma_a.sample(still_linear, q / full).r;
            float b = luma_b.sample(still_linear, q / full).r;
            if (abs(a - b) > STILL_NOISE || abs(b - here) > 0.5 * around.range) break;
            // Of the two places on this step.
            for (int k = 0; k < 2; k++, q += 0.5 * along) {
                if (said.read(uint2(q) / 2).r > STILL_SURE && look_around(luma_a, luma_b, q).corner > STILL_CORNER) return true;
            }
        }
    }
    return false;
}

// What is known after a pair, and in g for how long a place has been the same, 1 from some pairs on. At the start it has always been.
// What was known, and what lies between, goes by the most of what is around it there: if something bright passes behind a map, or a
// symbol changes, the rest is as it was, and the real frame is right.
kernel void still_settle(texture2d<float> luma_a [[texture(0)]],
                         texture2d<float> luma_b [[texture(1)]],
                         texture2d<float, access::read> before [[texture(2)]],
                         texture2d<float, access::read> said [[texture(3)]],
                         texture2d<float, access::write> now [[texture(4)]],
                         const device uchar4 *reach [[buffer(1)]],
                         constant StillInfo &info [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    float count = said.read(at).r;
    float2 was = info.pairs > 0 ? before.read(at).rg : float2(0.0, 1.0);
    uint width = before.get_width();
    if (count < 1.0 && (said_of(said, at) & STILL_EDGE) != 0 && leads_to_corner(luma_a, luma_b, said, float2(at) * 2.0 + 1.0)) {
        count = 1.0;
    } else if (info.pairs > 0 && count < 1.0 && is_between(reach, at, width)) {
        int2 end = int2(int(width) - 1, int(before.get_height()) - 1);
        int same = 0;
        for (int i = 0; i < 49; i++) {
            uint2 q = uint2(clamp(int2(int(at.x) + (i % 7 - 3) * 4, int(at.y) + (i / 7 - 3) * 4), int2(0, 0), end));
            uint says = said_of(said, q);
            if (is_between(reach, q, width)) same += int(says & STILL_STAYED) - int((says & STILL_CHANGED) >> 1);
        }
        if (same < 0) {
            count -= 3.0 * STILL_STEP;
        } else if (same > 0 && info.moves != 0) {
            count += STILL_STEP;
        }
    }
    uint says = said_of(said, at);
    bool same = (says & STILL_SAME) != 0 || (was.x > STILL_SURE && was.y > STILL_OLD && count > STILL_SURE);
    // One that says nothing is as old as it was.
    float age = same ? saturate(was.y + STILL_AGE) : (says & STILL_CHANGED) != 0 ? 0.0 : was.y;
    now.write(float4(saturate(count), age, 0.0, 0.0), at);
}

// How much of a place stands still, if so many of the 25 places around do, and the nearest of them is so far: all of one that does,
// and nothing from 4 pixels beside it on, where the scene moves. Beside the end of a stroke there are fewer than on it.
static float soft_edge(int count, float nearest) {
    return count < (nearest == 0.0 ? STILL_DENSE : STILL_DENSE - 1) ? 0.0 : saturate(1.0 - 0.5 * nearest);
}

// What the engine must not see of the frames that come next. And how much of the real frames to take for this pair: what is known and
// is as it was, and all that the engine has not seen of its two frames (`of_a`, `of_b`), because nothing else is there. It may have
// changed only now, as symbols do.
kernel void still_keep(texture2d<float, access::read> now [[texture(0)]],
                       texture2d<float, access::read> said [[texture(1)]],
                       texture2d<float, access::read> of_a [[texture(2)]],
                       texture2d<float, access::read> of_b [[texture(3)]],
                       texture2d<float, access::write> hide [[texture(4)]],
                       texture2d<float, access::write> keep [[texture(5)]],
                       const device uchar4 *reach [[buffer(1)]],
                       constant StillInfo &info [[buffer(0)]],
                       uint2 at [[thread_position_in_grid]]) {
    int2 end = int2(int(now.get_width()) - 1, int(now.get_height()) - 1);
    int olds = 0;
    int sames = 0;
    float old_far = 9.0;
    float same_far = 9.0;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            uint2 p = uint2(clamp(int2(int(at.x) + x, int(at.y) + y), int2(0, 0), end));
            float2 known = now.read(p).rg;
            bool same = (said_of(said, p) & STILL_SAME) != 0;
            if (known.x <= STILL_SURE && !(same && is_within(reach, p, now.get_width()))) continue;
            float far = float(max(abs(x), abs(y)));
            if (known.y > STILL_OLD) {
                olds++;
                old_far = min(old_far, far);
            }
            if (same) {
                sames++;
                same_far = min(same_far, far);
            }
        }
    }
    float hidden = soft_edge(olds, old_far);
    hide.write(float4(hidden), at);
    float some = max(hidden, soft_edge(sames, same_far));
    if (info.pairs > 0) some = max(some, of_b.read(at).r);
    if (info.pairs > 1) some = max(some, of_a.read(at).r);
    keep.write(float4(some), at);
}

// What to show instead of a place that stands still: the nearest free places in eight directions, near ones more. x is luma,
// yz chroma. `p` is a pixel of the frame.
static float3 beside_still(uint2 p,
                           texture2d<float, access::read> luma,
                           texture2d<float, access::read> chroma,
                           texture2d<float, access::read> keep,
                           constant Inside &inside) {
    float3 sum = 0.0;
    float weights = 0.0;
    for (int i = 0; i < 9; i++) {
        int2 way = int2(i % 3 - 1, i / 3 - 1);
        for (int far = 1; i != 4 && far <= 16; far++) {
            // Beyond the left and upper edge these become so large that they are not inside.
            uint2 q = uint2(int2(p / 2) + way * far);
            if (!is_inside(q * 2, inside)) break;
            if (keep.read(q).r > 0.0) continue;
            float weight = 1.0 / float(far * far);
            sum += weight * float3(luma.read(q * 2).r, chroma.read(q).rg);
            weights += weight;
            break;
        }
    }
    return weights > 0.0 ? sum / weights : float3(luma.read(p).r, chroma.read(p / 2).rg);
}
