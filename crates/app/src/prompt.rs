//! Asks about a device that is not known, by its name. It is made when it is needed.

use std::rc::Rc;

use b30_media::DeviceInfo;
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly};
use objc2_app_kit::*;
use objc2_foundation::NSString;

use crate::controls::{COLUMN, Maker, ROW, Text, activate, glass, label, pad, stack};
use crate::text::{Answer, Question};

const WIDTH: f64 = 400.0;

pub struct Prompt {
    pub question: Question,
    root: Retained<NSView>,
    _maker: Maker,
}

impl Prompt {
    /// Asks in the middle of `view`.
    pub fn new(
        question: Question,
        view: &NSView,
        said: impl Fn(&DeviceInfo, Answer) + 'static,
    ) -> Prompt {
        let mtm = view.mtm();
        let (maker, said) = (Maker::new(mtm), Rc::new(said));
        let (title, detail) = texts(mtm, &question);
        let buttons = stack(mtm, ROW, 8.0, &[]);
        let add = |title: &str, name: &str, act: Box<dyn Fn()>| {
            let button = maker.button(title, name, act);
            button.setControlSize(NSControlSize::Large);
            buttons.addArrangedSubview(&button);
        };
        let Question(device) = &question;
        for (title, answer) in question.answers() {
            let (said, device) = (said.clone(), device.clone());
            let name = format!("{title}: {}", device.name);
            let act = move || said(&device, answer);
            add(title, &name, Box::new(act));
        }
        let column = stack(mtm, COLUMN, 8.0, &[&title, &detail, &buttons]);
        column.setCustomSpacing_afterView(16.0, &detail);
        let root = Retained::into_super(glass(mtm, &pad(mtm, &column, 20.0, 16.0), 14.0));
        root.setAccessibilityLabel(Some(&NSString::from_str(&question.title())));
        view.addSubview(&root);
        activate(&[
            root.centerXAnchor()
                .constraintEqualToAnchor(&view.centerXAnchor()),
            root.centerYAnchor()
                .constraintEqualToAnchor(&view.centerYAnchor()),
        ]);
        Prompt {
            question,
            root,
            _maker: maker,
        }
    }

    pub fn close(&self) {
        self.root.removeFromSuperview();
    }
}

fn texts(
    mtm: MainThreadMarker,
    question: &Question,
) -> (Retained<NSTextField>, Retained<NSTextField>) {
    let title = label(mtm, &question.title(), Text::Title);
    let detail = label(mtm, question.detail(), Text::Hint);
    detail.setTextColor(Some(&NSColor::labelColor()));
    for text in [&title, &detail] {
        text.setPreferredMaxLayoutWidth(WIDTH);
    }
    (title, detail)
}
