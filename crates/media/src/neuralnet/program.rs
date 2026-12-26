//! Writes a network in the form that Core ML reads: a package of an ML Program, which is a message in protobuf, and a file
//! of weights. The numbers of the fields are those of Apple's public `Model.proto` and `MIL.proto`.

use std::io;
use std::path::Path;

use super::weights::{KERNEL, Weights};

/// The names of what goes in and what comes out.
pub(super) const INPUT: &str = "x";
pub(super) const OUTPUT: &str = "y";

/// The operations of macOS 13, which has all that is needed here.
const OPERATIONS: &str = "CoreML6";
const VERSION_OF_THE_MODEL: u64 = 7;

/// Changes when the same weights make another program, so that one that was kept is not taken for it.
pub(super) const EDITION: u32 = 1;

/// Writes a folder that should be called `.mlpackage`, for pictures of `size` places.
pub(super) fn write(weights: &Weights, size: (u32, u32), folder: &Path) -> io::Result<()> {
    let mut blobs = Blobs::default();
    let model = model(weights, size, &mut blobs);
    let data = folder.join("Data/com.apple.CoreML");
    std::fs::create_dir_all(data.join("weights"))?;
    std::fs::write(folder.join("Manifest.json"), MANIFEST)?;
    std::fs::write(data.join("model.mlmodel"), model.0)?;
    std::fs::write(data.join("weights/weight.bin"), blobs.finish())
}

const MANIFEST: &str = r#"{"fileFormatVersion": "1.0.0", "itemInfoEntries": {
"0A0A0A0A-0000-4000-8000-000000000001": {"author": "com.apple.CoreML", "description": "CoreML Model Specification",
"name": "model.mlmodel", "path": "com.apple.CoreML/model.mlmodel"},
"0A0A0A0A-0000-4000-8000-000000000002": {"author": "com.apple.CoreML", "description": "CoreML Model Weights",
"name": "weights", "path": "com.apple.CoreML/weights"}},
"rootModelIdentifier": "0A0A0A0A-0000-4000-8000-000000000001"}"#;

fn model(weights: &Weights, (w, h): (u32, u32), blobs: &mut Blobs) -> Message {
    let (inputs, outputs) = weights.channels();
    let side = |channels: usize| [1, channels, h as usize, w as usize];
    let function = Message::default()
        .message(1, named(INPUT, tensor(HALF, &side(inputs))))
        .text(2, OPERATIONS)
        .entry(3, OPERATIONS, block(weights, side, blobs));
    let program = Message::default().number(1, 1).entry(2, "main", function);
    let about = Message::default()
        .message(1, feature(INPUT, side(inputs)))
        .message(10, feature(OUTPUT, side(outputs)));
    Message::default()
        .number(1, VERSION_OF_THE_MODEL)
        .message(2, about)
        .message(502, program)
}

/// All operations in their order, constants as well.
fn block(weights: &Weights, side: impl Fn(usize) -> [usize; 4], blobs: &mut Blobs) -> Message {
    let mut block = Block::default();
    block.constant("ones", tensor(INT, &[2]), ints(&[1, 1]));
    block.constant("around", tensor(INT, &[4]), ints(&[1; 4]));
    block.constant("one", tensor(INT, &[]), ints(&[1]));
    block.constant("custom", tensor(STRING, &[]), strings("custom"));
    let last = weights.layers().count() - 1;
    let mut from = INPUT.to_owned();
    for (index, layer) in weights.layers().enumerate() {
        let [kernel, biases, conv, bent] =
            ["weights", "biases", "conv", "bent"].map(|name| format!("{name}{index}"));
        let shape = [layer.outputs, layer.inputs, KERNEL, KERNEL];
        block.stored(&kernel, &shape, layer.weights, blobs);
        block.stored(&biases, &[layer.outputs], layer.biases, blobs);
        let shape = side(layer.outputs);
        let name = if index == last { OUTPUT } else { &conv };
        let inputs = [
            ("x", from.as_str()),
            ("weight", &kernel),
            ("bias", &biases),
            ("pad_type", "custom"),
            ("pad", "around"),
            ("strides", "ones"),
            ("dilations", "ones"),
            ("groups", "one"),
        ];
        block.operation("conv", name, &shape, &inputs);
        if index < last {
            block.operation("relu", &bent, &shape, &[("x", &conv)]);
            from = bent;
        }
    }
    block.0.text(2, OUTPUT)
}

#[derive(Default)]
struct Block(Message);

impl Block {
    fn constant(&mut self, name: &str, kind: Message, value: Message) {
        let op = operation("const", name, kind.clone()).entry(5, "val", immediate(kind, value));
        self.0 = std::mem::take(&mut self.0).message(3, op);
    }

    /// A constant whose numbers are in the file of weights.
    fn stored(&mut self, name: &str, shape: &[usize], values: &[u8], blobs: &mut Blobs) {
        let place = Message::default()
            .text(1, "@model_path/weights/weight.bin")
            .number(2, blobs.add(values));
        let kind = tensor(HALF, shape);
        let value = Message::default()
            .message(2, kind.clone())
            .message(5, place);
        let op = operation("const", name, kind).entry(5, "val", value);
        self.0 = std::mem::take(&mut self.0).message(3, op);
    }

    fn operation(&mut self, kind: &str, name: &str, shape: &[usize], inputs: &[(&str, &str)]) {
        let mut op = operation(kind, name, tensor(HALF, shape));
        for (input, from) in inputs {
            let bound = Message::default().message(1, Message::default().text(1, from));
            op = op.entry(2, input, bound);
        }
        self.0 = std::mem::take(&mut self.0).message(3, op);
    }
}

fn operation(kind: &str, name: &str, made: Message) -> Message {
    let label = immediate(tensor(STRING, &[]), strings(name));
    Message::default()
        .text(1, kind)
        .message(3, named(name, made))
        .entry(5, "name", label)
}

fn named(name: &str, kind: Message) -> Message {
    Message::default().text(1, name).message(2, kind)
}

/// Kinds of numbers.
const STRING: u64 = 2;
const HALF: u64 = 10;
const INT: u64 = 23;

/// The type of a tensor. Without a shape it is one number.
fn tensor(kind: u64, shape: &[usize]) -> Message {
    let mut tensor = Message::default()
        .number(1, kind)
        .number(2, shape.len() as u64);
    for side in shape {
        let side = Message::default().number(1, *side as u64);
        tensor = tensor.message(3, Message::default().message(1, side));
    }
    Message::default().message(1, tensor)
}

fn immediate(kind: Message, value: Message) -> Message {
    let value = Message::default().message(1, value);
    Message::default().message(2, kind).message(3, value)
}

fn ints(values: &[usize]) -> Message {
    let mut packed = Message::default();
    values.iter().for_each(|value| packed.varint(*value as u64));
    Message::default().message(2, Message::default().bytes(1, &packed.0))
}

fn strings(value: &str) -> Message {
    Message::default().message(4, Message::default().text(1, value))
}

/// What Core ML tells about an input or an output.
fn feature(name: &str, shape: [usize; 4]) -> Message {
    const HALF_FLOATS: u64 = 65552;
    let mut sides = Message::default();
    shape.iter().for_each(|side| sides.varint(*side as u64));
    let array = Message::default().bytes(1, &sides.0).number(2, HALF_FLOATS);
    Message::default()
        .text(1, name)
        .message(3, Message::default().message(5, array))
}

/// A message in protobuf that is being written.
#[derive(Clone, Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut value: u64) {
        while value > 0x7f {
            self.0.push(value as u8 | 0x80);
            value >>= 7;
        }
        self.0.push(value as u8);
    }

    fn number(mut self, field: u64, value: u64) -> Message {
        self.varint(field << 3);
        self.varint(value);
        self
    }

    fn bytes(mut self, field: u64, value: &[u8]) -> Message {
        self.varint(field << 3 | 2);
        self.varint(value.len() as u64);
        self.0.extend_from_slice(value);
        self
    }

    fn text(self, field: u64, value: &str) -> Message {
        self.bytes(field, value.as_bytes())
    }

    fn message(self, field: u64, value: Message) -> Message {
        self.bytes(field, &value.0)
    }

    /// An entry of a map.
    fn entry(self, field: u64, key: &str, value: Message) -> Message {
        self.message(field, Message::default().text(1, key).message(2, value))
    }
}

/// The file of weights: 64 bytes in front, then for each row of numbers 64 bytes about it and the numbers. Everything
/// begins at a multiple of 64.
#[derive(Default)]
struct Blobs {
    bytes: Vec<u8>,
    count: u32,
}

impl Blobs {
    const EVEN: usize = 64;

    /// Returns where it is, for the program.
    fn add(&mut self, half_floats: &[u8]) -> u64 {
        const MARK: u32 = 0xDEAD_BEEF;
        const HALF_FLOATS: u32 = 1;
        let at = self
            .bytes
            .len()
            .max(Self::EVEN)
            .next_multiple_of(Self::EVEN);
        self.bytes.resize(at, 0);
        self.bytes
            .extend([MARK, HALF_FLOATS].into_iter().flat_map(u32::to_le_bytes));
        let data = at + Self::EVEN;
        self.bytes.extend(
            [half_floats.len() as u64, data as u64]
                .into_iter()
                .flat_map(u64::to_le_bytes),
        );
        self.bytes.resize(data, 0);
        self.bytes.extend_from_slice(half_floats);
        self.count += 1;
        at as u64
    }

    fn finish(mut self) -> Vec<u8> {
        const VERSION: u32 = 2;
        self.bytes.resize(self.bytes.len().max(Self::EVEN), 0);
        self.bytes[..4].copy_from_slice(&self.count.to_le_bytes());
        self.bytes[4..8].copy_from_slice(&VERSION.to_le_bytes());
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_as_protobuf_does_it() {
        // The examples of the protobuf documentation.
        assert_eq!(Message::default().number(1, 150).0, [0x08, 0x96, 0x01]);
        let text = [0x12, 0x07, 0x74, 0x65, 0x73, 0x74, 0x69, 0x6e, 0x67];
        assert_eq!(Message::default().text(2, "testing").0, text);
        let inner = Message::default().number(1, 150);
        assert_eq!(
            Message::default().message(3, inner).0,
            [0x1a, 0x03, 0x08, 0x96, 0x01]
        );
    }

    #[test]
    fn every_row_of_weights_begins_at_a_multiple_of_64() {
        let mut blobs = Blobs::default();
        let (a, b) = (blobs.add(&[1; 70]), blobs.add(&[2; 2]));
        assert_eq!((a, b), (64, 64 + 64 + 128));
        let file = blobs.finish();
        assert_eq!(file[..8], [2, 0, 0, 0, 2, 0, 0, 0]);
        let data = |at: u64| {
            u64::from_le_bytes(file[at as usize + 16..][..8].try_into().unwrap()) as usize
        };
        assert_eq!((data(a), file[data(a)]), (128, 1));
        assert_eq!((data(b), file[data(b)]), (320, 2));
        assert_eq!(file.len(), 322);
    }
}
