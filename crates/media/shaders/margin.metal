// The black margin that a console leaves around its picture. Whoever makes pictures out of moved ones must not see it, or it
// is pulled into the picture: the edge of the picture goes on over it instead. At the end it is painted back.

struct Inside {
    uint2 from;         // in pixels, even
    uint2 size;
};

static bool is_inside(uint2 p, constant Inside &inside) {
    return all(p >= inside.from) && all(p < inside.from + inside.size);
}

// Where to look for pixel `p`: the pixel itself, or the nearest one of the picture.
static uint2 continued(uint2 p, constant Inside &inside) {
    return clamp(p, inside.from, inside.from + inside.size - 1);
}

// The same between pixels. A place that is right for luma and chroma: it stays off the edge by half a pixel of chroma.
static float2 continued(float2 p, constant Inside &inside) {
    float2 from = float2(inside.from);
    return clamp(p, from + 1.0, from + float2(inside.size) - 1.0);
}
