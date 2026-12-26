//! For developers: a still picture of single pixels. It shows whether an image arrives on the panel pixel for pixel, or whether
//! macOS or the display scales it on the way: then even fields get stripes, and lines of the same width look different.

use crate::motiontest::Canvas;
use crate::{Frame, MediaError};

const BLACK: u8 = 0;
const WHITE: u8 = 255;
const DIM: u8 = 170;

/// What lies next to each other in the upper half, with what is lit at a place in it.
type Field = (&'static str, fn(u32, u32) -> bool);
const FIELDS: [Field; 4] = [
    ("Garis tegak 1 piksel", |x, _| x % 2 == 0),
    ("Garis datar 1 piksel", |_, y| y % 2 == 0),
    ("Kotak 1 piksel", |x, y| (x + y) % 2 == 0),
    ("Jala, garis 1 piksel", |x, y| x % 8 == 0 || y % 8 == 0),
];
/// Heights of the letters below them, in pixels.
const LETTERS: [f64; 6] = [9.0, 10.0, 12.0, 14.0, 17.0, 20.0];

/// The chart for images of this size, which has to be even.
pub(crate) fn chart(size: (u32, u32)) -> Result<Frame, MediaError> {
    draw(size)?.frame()
}

/// Left, top, width and height of the field with this number.
fn field((w, h): (u32, u32), number: usize) -> [u32; 4] {
    let count = FIELDS.len() as u32;
    let gap = w / 40;
    let width = (w - gap * (count + 1)) / count;
    [
        gap + number as u32 * (width + gap),
        h / 6,
        width,
        h * 3 / 10,
    ]
}

fn draw(size: (u32, u32)) -> Result<Canvas, MediaError> {
    let (w, h) = size;
    let mut canvas = Canvas::new(size, BLACK)?;
    let (gap, text) = (f64::from(w / 40), f64::from(h) / 60.0);
    let title = format!("Gambar {w} x {h} piksel");
    canvas.text(&title, gap, text * 3.0, text * 2.0, WHITE)?;
    let hint =
        "Lihat dari dekat. Kalau 1:1, tiap bidang rata tanpa belang dan semua garis sama terang.";
    canvas.text(hint, gap, text * 5.5, text, DIM)?;
    for (number, (name, is_lit)) in FIELDS.into_iter().enumerate() {
        let [left, top, width, height] = field(size, number);
        canvas.lit([left, top, width, height], WHITE, is_lit);
        canvas.text(name, left.into(), f64::from(top) - text * 0.6, text, DIM)?;
    }
    // The same words in all sizes, bright on dark and dark on bright.
    let top = h / 6 + h * 3 / 10 + h / 20;
    let (half, high) = (w / 2, h - top - h / 20);
    canvas.fill([half, top, half - w / 40, high], WHITE);
    for (left, level) in [(gap, WHITE), (f64::from(half) + gap, BLACK)] {
        let mut line = f64::from(top) + 30.0;
        for size in LETTERS {
            for words in [
                "Huruf kecil harus tajam: 0123456789, il1I, rn m, cl d, vv w.",
                "Peta, subtitle dan minimap memakai huruf seperti ini.",
            ] {
                let words = format!("{size} piksel. {words}");
                canvas.text(&words, left, line, size, level)?;
                line += size * 1.8;
            }
        }
    }
    Ok(canvas)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PANEL: (u32, u32) = (3024, 1964);

    #[test]
    fn every_field_is_made_of_single_pixels() {
        for size in [PANEL, (3600, 2338)] {
            let canvas = draw(size).unwrap();
            for (number, (name, is_lit)) in FIELDS.into_iter().enumerate() {
                let [left, top, width, height] = field(size, number);
                assert!(left + width < size.0 && width > 400 && height > 400);
                for (x, y) in (0..height).flat_map(|y| (0..width).map(move |x| (x, y))) {
                    let at = ((top + y) * size.0 + left + x) as usize;
                    let want = if is_lit(x, y) { WHITE } else { BLACK };
                    assert_eq!(canvas.pixels[at], want, "{name} at {x}, {y}");
                }
            }
        }
    }

    /// With the path of a folder in `B30_TEST_PICTURE` it leaves the chart there, to look at.
    #[test]
    fn it_can_be_looked_at() {
        let Ok(folder) = std::env::var("B30_TEST_PICTURE") else {
            return;
        };
        for (w, h) in [PANEL, (3600, 2338)] {
            let mut file = format!("P5 {w} {h} 255\n").into_bytes();
            file.extend(draw((w, h)).unwrap().pixels);
            std::fs::write(format!("{folder}/satu-banding-satu-{w}.pgm"), file).unwrap();
        }
    }
}
