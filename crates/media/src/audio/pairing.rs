//! Which sound belongs to which picture.

use crate::{DeviceInfo, DeviceKind};

/// Something that records sound, as CoreAudio lists it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AudioInput {
    /// CoreAudio's UID.
    pub id: String,
    pub name: String,
    /// CoreAudio's model UID.
    pub model: String,
    /// Whether it is connected by USB. The Mac's own microphone, a phone and software are not.
    pub usb: bool,
    /// CoreAudio's number for it, which may belong to another device once this one is gone.
    pub(crate) device: u32,
}

/// The sound input that is in the same USB device as `video`. `None` if that is not certain, or the device may be a
/// webcam: silence is better than the sound of a microphone.
///
/// `videos` are all video devices there are. Without a location to go by, the model decides, if there is only one
/// device of it and the UID of the input does not name another location. If the device has several inputs, the one with
/// HDMI or digital in its name is used, if that is one.
pub fn pair_audio_input(
    video: &DeviceInfo,
    videos: &[DeviceInfo],
    inputs: &[AudioInput],
) -> Option<AudioInput> {
    // Unplugged by now, for example. The model would then find the input of another one.
    let listed = videos.iter().any(|other| other.id == video.id);
    if !listed || !may_be_heard(video) {
        return None;
    }
    let (model, location) = (video_model(&video.model), video_location(video));
    let here = |input: &&AudioInput| {
        let its = audio_model(&input.model);
        // A serial number may be in the place of the location.
        let mut parts = input.id.split(':');
        !(its.is_some() && model.is_some() && its != model)
            && parts
                .any(|part| location.is_some() && u32::from_str_radix(part, 16).ok() == location)
    };
    let usb = || inputs.iter().filter(|input| input.usb);
    let found: Vec<_> = usb().filter(here).collect();
    if !found.is_empty() {
        return main_input(&found);
    }
    let twins = videos.iter().filter(|other| other.id != video.id);
    if model.is_none()
        || twins
            .into_iter()
            .any(|other| video_model(&other.model) == model)
    {
        return None;
    }
    let found: Vec<_> = usb()
        .filter(|input| audio_model(&input.model) == model)
        .filter(|input| location.is_none() || !names_a_location(&input.id))
        .collect();
    main_input(&found)
}

/// Whether a UID like "AppleUSBAudioEngine:Maker:Product:1100000:3" says where the device is plugged in, and not its
/// serial number, which may be in the same place. A location is the number of the bus and then one digit for the
/// port at each hub on the way, so there is no other digit after a zero. It never has all six of them here.
fn names_a_location(id: &str) -> bool {
    let part = id.rsplit(':').nth(1).unwrap_or_default();
    let Ok(number) = u32::from_str_radix(part, 16) else {
        return false;
    };
    let ports = number & 0xFF_FFFF;
    let zeros = ports.trailing_zeros() / 4;
    ports != 0 && zeros > 0 && (zeros..6).all(|digit| ports >> (4 * digit) & 0xF != 0)
}

/// Whether the sound of a device may be opened at all. The picture of one that is not known as a card is only open
/// because the user said that it is one, or chose it by hand. The microphone of a known webcam stays closed.
pub(crate) fn may_be_heard(video: &DeviceInfo) -> bool {
    matches!(video.kind, DeviceKind::Card | DeviceKind::Unknown)
}

/// The one that is meant, if they are all in one device.
fn main_input(inputs: &[&AudioInput]) -> Option<AudioInput> {
    // The last part of the UID is the interface.
    let device = |input: &AudioInput| input.id.rsplit_once(':').map(|(d, _)| d.to_owned());
    let same = inputs.windows(2).all(|w| device(w[0]) == device(w[1]));
    let is_digital = |input: &&&AudioInput| {
        let name = input.name.to_lowercase();
        name.contains("hdmi") || name.contains("digital")
    };
    let mut digital = inputs.iter().filter(is_digital);
    match (inputs, digital.next(), digital.next()) {
        ([input], ..) => Some((*input).clone()),
        (_, Some(input), None) if same => Some((*input).clone()),
        _ => None,
    }
}

/// USB vendor and product.
type Model = (u16, u16);

/// From "UVC Camera VendorID_13407 ProductID_8498".
fn video_model(text: &str) -> Option<Model> {
    let number = |key: &str| {
        let part = text.split_whitespace().find_map(|p| p.strip_prefix(key));
        part?.parse().ok()
    };
    Some((number("VendorID_")?, number("ProductID_")?))
}

/// From "UHC08:345F:2132".
fn audio_model(text: &str) -> Option<Model> {
    let mut parts = text.rsplit(':');
    let mut number = || u16::from_str_radix(parts.next()?, 16).ok();
    let product = number()?;
    Some((number()?, product))
}

/// Where the device is plugged in, from an ID of the location, vendor and product, like "0x1100000345f2132".
fn video_location(video: &DeviceInfo) -> Option<u32> {
    let id = u64::from_str_radix(video.id.strip_prefix("0x")?, 16).ok()?;
    let model = ((id >> 16) as u16, id as u16);
    (video_model(&video.model) == Some(model)).then_some((id >> 32) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(location: &str) -> DeviceInfo {
        DeviceInfo {
            // USB location, vendor 0x345f and product 0x2132, as macOS writes them.
            id: format!("0x{location}345f2132"),
            name: "UHC08".to_owned(),
            model: "UVC Camera VendorID_13407 ProductID_8498".to_owned(),
            kind: DeviceKind::Card,
            modes: Vec::new(),
        }
    }

    fn input(id: &str, model: &str, usb: bool) -> AudioInput {
        AudioInput {
            id: id.to_owned(),
            name: "UHC08".to_owned(),
            model: model.to_owned(),
            usb,
            device: 0,
        }
    }

    const MODEL: &str = "UHC08:345F:2132";

    fn at(location: &str) -> AudioInput {
        let id = format!("AppleUSBAudioEngine:MACROSILICON:UHC08:{location}:3");
        input(&id, MODEL, true)
    }

    fn builtin() -> AudioInput {
        input("BuiltInMicrophoneDevice", "Digital Mic", false)
    }

    fn pair(video: &DeviceInfo, inputs: &[AudioInput]) -> Option<AudioInput> {
        pair_audio_input(video, std::slice::from_ref(video), inputs)
    }

    #[test]
    fn never_pairs_builtin_mic() {
        assert_eq!(pair(&card("1100000"), &[builtin()]), None);
        // Nor anything else that is not on USB, whatever it says about itself.
        let phone = AudioInput {
            usb: false,
            ..at("1100000")
        };
        assert_eq!(pair(&card("1100000"), &[phone, builtin()]), None);
        let inputs = [builtin(), at("1100000")];
        assert_eq!(pair(&card("1100000"), &inputs), Some(at("1100000")));
    }

    #[test]
    fn whatever_the_user_took_as_a_card_has_sound() {
        let inputs = [at("1100000")];
        for (kind, want) in [
            (DeviceKind::Card, true),
            // Its picture is only opened when the user says so.
            (DeviceKind::Unknown, true),
            (DeviceKind::Camera, false),
            (DeviceKind::Virtual, false),
        ] {
            let video = DeviceInfo {
                kind,
                ..card("1100000")
            };
            assert_eq!(may_be_heard(&video), want, "{kind:?}");
            assert_eq!(pair(&video, &inputs).is_some(), want, "{kind:?}");
        }
    }

    #[test]
    fn pairs_same_usb_device() {
        // By model, when the UID has a serial number in place of the location.
        let serial = at("20210623");
        assert_eq!(
            pair(&card("1100000"), &[builtin(), serial.clone()]),
            Some(serial)
        );
        // By location, when there are two of the same model.
        let videos = [card("1100000"), card("2140000")];
        for (video, location) in videos.iter().zip(["1100000", "2140000"]) {
            let inputs = [at("1100000"), at("02140000")];
            let found = pair_audio_input(video, &videos, &inputs).unwrap();
            assert!(found.id.contains(location), "{}", found.id);
        }
        // By location alone, when the model says nothing.
        let nameless = AudioInput {
            model: "UHC08".to_owned(),
            ..at("1100000")
        };
        let found = pair(&card("1100000"), std::slice::from_ref(&nameless));
        assert_eq!(found, Some(nameless));
    }

    #[test]
    fn the_input_of_another_card_of_the_same_model_is_left_alone() {
        // Only the sound of the other one is listed yet.
        let videos = [card("1100000"), card("2140000")];
        for id in ["2140000", "20210624"] {
            assert_eq!(pair_audio_input(&videos[0], &videos, &[at(id)]), None);
        }
    }

    #[test]
    fn a_device_that_is_not_listed_has_no_sound() {
        // It was unplugged a moment ago, and what is listed belongs to the one that is left.
        let gone = card("1100000");
        assert_eq!(pair_audio_input(&gone, &[], &[at("20210623")]), None);
        let left = [card("2140000")];
        assert_eq!(pair_audio_input(&gone, &left, &[at("1100000")]), None);
    }

    #[test]
    fn an_input_in_another_place_is_not_paired_by_model() {
        // The only video device of its model, so the model alone would do.
        assert_eq!(pair(&card("1100000"), &[at("2140000")]), None);
        assert_eq!(pair(&card("1100000"), &[at("02140000")]), None);
        // What is not a location may be a serial number.
        for serial in ["20210623", "1", "ABC123456"] {
            assert_eq!(pair(&card("1100000"), &[at(serial)]), Some(at(serial)));
        }
    }

    #[test]
    fn of_several_inputs_in_one_device_the_digital_one_is_used() {
        let named = |interface: &str, name: &str| AudioInput {
            id: format!("AppleUSBAudioEngine:MACROSILICON:UHC08:1100000:{interface}"),
            name: name.to_owned(),
            ..at("1100000")
        };
        let (line, hdmi) = (named("3", "UHC08 Line In"), named("5", "UHC08 HDMI Audio"));
        let video = card("1100000");
        assert_eq!(
            pair(&video, &[line.clone(), hdmi.clone()]),
            Some(hdmi.clone())
        );
        let digital = named("5", "Digital Audio Interface");
        assert_eq!(
            pair(&video, &[line.clone(), digital.clone()]),
            Some(digital.clone())
        );
        // Which one is meant? Rather none.
        assert_eq!(pair(&video, &[line, named("5", "UHC08 Mic In")]), None);
        assert_eq!(pair(&video, &[hdmi, digital]), None);
    }

    #[test]
    fn no_match_means_no_audio() {
        assert_eq!(pair(&card("1100000"), &[]), None);
        // A USB microphone.
        let mic = |location: &str| {
            let id = format!("AppleUSBAudioEngine:Blue:Yeti:{location}:1");
            input(&id, "Yeti:B58E:9E84", true)
        };
        assert_eq!(pair(&card("1100000"), &[mic("2140000")]), None);
        // Another USB device whose serial number happens to be the location.
        assert_eq!(pair(&card("1100000"), &[mic("1100000")]), None);
        // Two of the same model, and no way to tell which is which.
        let inputs = [at("20210623"), at("20210624")];
        assert_eq!(pair(&card("1100000"), &inputs), None);
        // A device that has neither location nor model.
        let nothing = DeviceInfo {
            id: "7626645E-4425-469E-9D8B-97E0FA59AC75".to_owned(),
            model: "Capture".to_owned(),
            ..card("1100000")
        };
        assert_eq!(pair(&nothing, &[at("1100000"), mic("2140000")]), None);
    }
}
