//! The file with the weights of a network: a header, and half floats behind it.

use crate::MediaError;

/// What every file begins with.
const MARK: [u8; 8] = *b"B30NET1\0";
const HEADER: usize = 64;
/// Pixels across and down that a convolution looks at.
pub(super) const KERNEL: usize = 3;

/// A network and its weights. All of its layers are convolutions of 3x3 places with a step of one and zeros around the
/// picture. After each but the last comes a ReLU: a PReLU takes the Neural Engine more than twice the time.
///
/// The file, everything in little endian: a header of 64 bytes, which is `B30NET1`, a zero, and seven numbers of 32 bits
/// (channels in, channels out, channels in between, layers, 0 for ReLU, how many half floats follow, 0), filled up with
/// zeros. Then the half floats, layer by layer: the weights by channel out, channel in, row and column, and the biases
/// by channel out.
#[derive(Clone, PartialEq, Hash)]
pub struct Weights {
    inputs: usize,
    outputs: usize,
    width: usize,
    layers: usize,
    values: Vec<u8>,
}

/// One convolution, as bytes of half floats.
pub(super) struct Layer<'a> {
    pub(super) inputs: usize,
    pub(super) outputs: usize,
    pub(super) weights: &'a [u8],
    pub(super) biases: &'a [u8],
}

impl Weights {
    /// More of anything is a broken file, not a network that a picture could wait for.
    const MOST_CHANNELS: usize = 512;
    const MOST_LAYERS: usize = 64;

    /// Takes the bytes of a file apart.
    pub fn read(file: &[u8]) -> Result<Weights, MediaError> {
        const BROKEN: MediaError = MediaError::Weights("the header is broken");
        let (header, values) = file.split_at_checked(HEADER).ok_or(BROKEN)?;
        if header[..MARK.len()] != MARK {
            return Err(MediaError::Weights("this is not a file of weights"));
        }
        let number = |index: usize| {
            let at = MARK.len() + index * 4;
            u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
                as usize
        };
        let [inputs, outputs, width, layers, activation, count] = std::array::from_fn(number);
        let fits = |channels: usize| (1..=Self::MOST_CHANNELS).contains(&channels);
        if ![inputs, outputs, width].into_iter().all(fits)
            || !(1..=Self::MOST_LAYERS).contains(&layers)
            || activation != 0
        {
            return Err(BROKEN);
        }
        let weights = Weights {
            inputs,
            outputs,
            width,
            layers,
            values: values.to_vec(),
        };
        let expected: usize = (0..layers)
            .map(|index| weights.sizes(index).iter().sum::<usize>())
            .sum();
        if count * 2 != expected || values.len() != expected {
            return Err(MediaError::ByteCount {
                expected: HEADER + expected,
                got: file.len(),
            });
        }
        Ok(weights)
    }

    /// A network of this shape. `number` gives the bits of each half float, by layer and channel out: the weight at a
    /// channel in, a row and a column, or the bias.
    pub fn of(
        channels: [usize; 2],
        width: usize,
        layers: usize,
        mut number: impl FnMut(usize, usize, Option<[usize; 3]>) -> u16,
    ) -> Result<Weights, MediaError> {
        let mut values = Vec::new();
        for layer in 0..layers {
            let from = if layer == 0 { channels[0] } else { width };
            let to = if layer + 1 == layers {
                channels[1]
            } else {
                width
            };
            for to in 0..to {
                for at in 0..from * KERNEL * KERNEL {
                    let (from, row, column) =
                        (at / KERNEL / KERNEL, at / KERNEL % KERNEL, at % KERNEL);
                    values.push(number(layer, to, Some([from, row, column])));
                }
            }
            values.extend((0..to).map(|to| number(layer, to, None)));
        }
        let mut file = MARK.to_vec();
        for number in [channels[0], channels[1], width, layers, 0, values.len(), 0] {
            file.extend((number as u32).to_le_bytes());
        }
        file.resize(HEADER, 0);
        file.extend(values.into_iter().flat_map(u16::to_le_bytes));
        Weights::read(&file)
    }

    /// Channels of the picture that it takes, and of the one that it makes.
    pub fn channels(&self) -> (usize, usize) {
        (self.inputs, self.outputs)
    }

    /// Multiplications for a picture of this many cells, in thousands of millions.
    pub fn cost(&self, (w, h): (u32, u32)) -> f64 {
        let each: usize = self.layers().map(|layer| layer.weights.len() / 2).sum();
        each as f64 * f64::from(w) * f64::from(h) / 1e9
    }

    pub(super) fn layers(&self) -> impl Iterator<Item = Layer<'_>> {
        let mut rest = &self.values[..];
        (0..self.layers).map(move |index| {
            let [weights, biases] = self.sizes(index).map(|size| {
                let (part, after) = rest.split_at(size);
                rest = after;
                part
            });
            let (inputs, outputs) = self.sides(index);
            Layer {
                inputs,
                outputs,
                weights,
                biases,
            }
        })
    }

    /// Channels in and out of a layer.
    fn sides(&self, index: usize) -> (usize, usize) {
        let first = index == 0;
        let last = index + 1 == self.layers;
        (
            if first { self.inputs } else { self.width },
            if last { self.outputs } else { self.width },
        )
    }

    /// Bytes of the weights and the biases of a layer.
    fn sizes(&self, index: usize) -> [usize; 2] {
        let (inputs, outputs) = self.sides(index);
        [inputs * outputs * KERNEL * KERNEL * 2, outputs * 2]
    }
}

impl std::fmt::Debug for Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Weights {
            inputs,
            outputs,
            width,
            layers,
            ..
        } = self;
        write!(
            f,
            "{inputs} channels in, {outputs} out, {width} wide, {layers} layers"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of 4 channels in, 16 out, 5 wide, 3 layers, in which every number is its own place among them.
    fn file() -> Vec<u8> {
        let count: u16 = 4 * 5 * 9 + 5 + 5 * 5 * 9 + 5 + 5 * 16 * 9 + 16;
        let mut file = MARK.to_vec();
        for number in [4, 16, 5, 3, 0, count.into(), 0] {
            file.extend(u32::to_le_bytes(number));
        }
        file.resize(HEADER, 0);
        file.extend((0..count).flat_map(u16::to_le_bytes));
        file
    }

    #[test]
    fn the_layers_come_out_as_they_were_written() {
        let weights = Weights::read(&file()).unwrap();
        assert_eq!(weights.channels(), (4, 16));
        let first = |bytes: &[u8]| usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let mut at = 0;
        for (index, layer) in weights.layers().enumerate() {
            let (inputs, outputs) = [(4, 5), (5, 5), (5, 16)][index];
            assert_eq!((layer.inputs, layer.outputs), (inputs, outputs));
            assert_eq!(layer.weights.len(), inputs * outputs * 9 * 2);
            assert_eq!(first(layer.weights), at);
            at += inputs * outputs * 9;
            assert_eq!((layer.biases.len(), first(layer.biases)), (outputs * 2, at));
            at += outputs;
        }
        assert_eq!(weights.layers().count(), 3);
    }

    #[test]
    fn numbers_are_asked_for_in_the_order_of_the_file() {
        let mut next = 0;
        let made = Weights::of([4, 16], 5, 3, |_, _, _| {
            next += 1;
            next - 1
        });
        assert!(made.unwrap() == Weights::read(&file()).unwrap());
    }

    #[test]
    fn a_broken_file_is_refused() {
        let broken = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut file = file();
            change(&mut file);
            Weights::read(&file).unwrap_err()
        };
        let not_one = [
            broken(&|file| file[0] = b'X'),
            broken(&|file| file.truncate(20)),
            broken(&|file| file.clear()),
            // No channels, far too many, no layers, and something between the layers that there is not.
            broken(&|file| file[8] = 0),
            broken(&|file| file[18] = 1),
            broken(&|file| file[20] = 0),
            broken(&|file| file[24] = 1),
        ];
        assert!(
            not_one
                .iter()
                .all(|error| matches!(error, MediaError::Weights(_))),
            "{not_one:?}"
        );
        let wrong_length = [
            broken(&|file| file.truncate(file.len() - 2)),
            broken(&|file| file.extend([0, 0])),
            // The count does not fit the shape.
            broken(&|file| file[28] ^= 1),
        ];
        let is_length = |error: &MediaError| matches!(error, MediaError::ByteCount { .. });
        assert!(wrong_length.iter().all(is_length), "{wrong_length:?}");
    }

    #[test]
    fn it_knows_what_it_costs() {
        let weights = Weights::of([4, 4], 32, 8, |_, _, _| 0).unwrap();
        assert!((weights.cost((960, 540)) - 29.86).abs() < 0.01);
    }
}
