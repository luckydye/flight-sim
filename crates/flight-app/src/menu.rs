//! The menu a flight is set up in, and the card shown while it is made ready.
//! [`Menu`] is what was chosen and what a key or click does to it;
//! [`Menu::page`] and [`waiting`] only say how that looks.
use crate::interface::{BODY, BUTTON, HEADING, OPTION, TITLE};
use crate::launch::{Flight, Place};
use layout_engine::constraint::NodeId;
use layout_engine::document::{tab_sequence, Align, Document, Element, Extent, Hold, Justify, Layout, Role, Style};
use layout_engine::scenes::{block, column, fluid, hex, text};
use std::collections::BTreeMap;
use winit::keyboard::{Key, NamedKey};

/// The most characters a field takes.
const LONGEST: usize = 48;

/// The aircraft's paint: its navy and gold, over the white of its fuselage.
const NAVY: u32 = 0x0E1B30;
const GOLD: u32 = 0xE0B64C;
const WHITE: u32 = 0xF2F0EA;
const HAZE: u32 = 0xA9B5C8;
const WARNING: u32 = 0xFFB4A0;
const CARD: f64 = 424.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Field {
    Name,
    Room,
    Server,
}

/// What can be clicked, or reached with Tab.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Place(usize),
    Together(bool),
    Edit(Field),
    Headset(bool),
    Fly,
    Quit,
}

pub struct Menu {
    pub places: Vec<Place>,
    pub flight: Flight,
    /// A real place is the ground already, and only one fits in a run.
    pub settled: bool,
    /// Why there is no flight.
    pub error: Option<String>,
    pub focus: Option<Action>,
    pub hovered: Option<Action>,
}

impl Menu {
    pub fn field(&mut self, field: Field) -> &mut String {
        match field {
            Field::Name => &mut self.flight.name,
            Field::Room => &mut self.flight.room,
            Field::Server => &mut self.flight.server,
        }
    }

    /// Does `action`. Hands back what is the program's to do: to fly, once
    /// nothing is missing, and to quit.
    pub fn act(&mut self, action: Action) -> Option<Action> {
        self.focus = Some(action);
        match action {
            Action::Place(index) => self.flight.place = self.places[index].folder.clone(),
            Action::Together(together) => self.flight.together = together,
            Action::Edit(_) => {}
            Action::Headset(headset) => self.flight.headset = headset,
            Action::Quit => return Some(action),
            Action::Fly => {
                let fields = [(Field::Name, "your name"), (Field::Room, "a room"), (Field::Server, "a server")];
                for (field, missing) in fields {
                    if self.flight.together && self.field(field).trim().is_empty() {
                        self.error = Some(format!("Enter {missing} to fly together."));
                        self.focus = Some(Action::Edit(field));
                        return None;
                    }
                }
                return Some(action);
            }
        }
        self.error = None;
        None
    }

    /// Takes a key press, which types `typed` where there is something to type in.
    pub fn press(&mut self, key: &Key, typed: Option<&str>, backwards: bool) -> Option<Action> {
        let editing = match self.focus {
            Some(Action::Edit(field)) => Some(field),
            _ => None,
        };
        match (key, editing) {
            (Key::Named(NamedKey::Tab), _) => {
                let order = self.page([0.0; 2]).order();
                let at = order.iter().position(|action| Some(*action) == self.focus);
                let last = order.len() - 1;
                self.focus = Some(order[match (at, backwards) {
                    (None, false) => 0,
                    (None, true) | (Some(0), true) => last,
                    (Some(at), true) => at - 1,
                    (Some(at), false) => (at + 1) % order.len(),
                }]);
            }
            (Key::Named(NamedKey::Escape), _) => self.focus = None,
            (Key::Named(NamedKey::Backspace), Some(field)) => {
                self.field(field).pop();
            }
            // Enter flies, unless it is on something else.
            (Key::Named(NamedKey::Enter), Some(_)) => return self.act(Action::Fly),
            (Key::Named(NamedKey::Enter), None) => return self.act(self.focus.unwrap_or(Action::Fly)),
            (Key::Named(NamedKey::Space), None) => return self.focus.and_then(|focus| self.act(focus)),
            (_, Some(field)) => {
                // A room and a server are parts of an address.
                let fits = |c: &char| match field {
                    Field::Name => !c.is_control(),
                    Field::Room => c.is_ascii_alphanumeric() || "-_".contains(*c),
                    Field::Server => c.is_ascii_graphic(),
                };
                let value = self.field(field);
                let room = LONGEST.saturating_sub(value.chars().count());
                value.extend(typed.unwrap_or("").chars().filter(fits).take(room));
            }
            _ => {}
        }
        None
    }

    /// The menu on a window of `size` logical pixels.
    pub fn page(&self, size: [f64; 2]) -> Page {
        let mut page = Page::default();
        let flight = &self.flight;
        let card = page.card(size);
        page.heading(card, "Cessna 172", TITLE);

        let places = self.places.iter().enumerate().filter(|(_, place)| !self.settled || place.folder == flight.place);
        let places: Vec<_> = places.map(|(i, place)| (place.name.as_str(), Action::Place(i), place.folder == flight.place)).collect();
        page.choice(self, card, "Place", &places);
        if self.settled {
            page.note(card, "settled", "Restart the game to fly somewhere else.", HAZE);
        }
        page.choice(self, card, "Pilots", &[("Alone", Action::Together(false), !flight.together), ("Together", Action::Together(true), flight.together)]);
        if flight.together {
            let fields = page.add(Some(card), "fields", Element { layout: column(6.0), ..Element::new("") });
            page.field(self, fields, "Name", &flight.name, Field::Name);
            page.field(self, fields, "Room", &flight.room, Field::Room);
            page.field(self, fields, "Server", &flight.server, Field::Server);
        }
        if cfg!(xr) {
            page.choice(self, card, "View", &[("Screen", Action::Headset(false), !flight.headset), ("Headset", Action::Headset(true), flight.headset)]);
        }
        if let Some(error) = &self.error {
            page.note(card, "error", error, WARNING);
        }

        let row = Layout::Row { gap: 8.0, justify: Justify::Start, align: Align::Stretch };
        let row = page.add(Some(card), "actions", Element { layout: row, padding: [0.0, 6.0, 0.0, 0.0], ..Element::new("") });
        let gold = if self.hovered == Some(Action::Fly) { 0xEFC966 } else { GOLD };
        let fly = page.button(self, row, "fly", "Fly", BUTTON, hex(NAVY, 1.0), hex(gold, 1.0), Action::Fly);
        *page.document.element_mut(fly) = fluid(page.document.element(fly).clone(), 0);
        let shade = if self.hovered == Some(Action::Quit) { 0.16 } else { 0.08 };
        page.button(self, row, "quit", "Quit", BUTTON, hex(WHITE, 1.0), hex(WHITE, shade), Action::Quit);
        page
    }
}

/// What is shown at `title` while the flight there is made ready.
pub fn waiting(size: [f64; 2], title: &str, status: &str) -> Page {
    let mut page = Page::default();
    let card = page.card(size);
    page.heading(card, title, HEADING);
    page.note(card, "status", status, HAZE);
    page
}

/// A document, and what its elements do.
#[derive(Default)]
pub struct Page {
    pub document: Document,
    pub actions: BTreeMap<NodeId, Action>,
}

impl Page {
    /// Adds an element known by `name`. Pages are made anew for every change:
    /// the same name is the same element, which moves from the one to the other.
    pub fn add(&mut self, parent: Option<NodeId>, name: &str, element: Element) -> NodeId {
        // FNV-1a.
        let id = name.bytes().fold(0x811C_9DC5_u32, |hash, byte| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193));
        assert!(!self.document.elements.contains_key(&NodeId::from(id)), "two elements are called {name}");
        self.document.ids.next = id;
        self.document.add(parent, Element { name: name.into(), ..element })
    }

    /// What a click on `id` does: its own action, or that of what it is in.
    pub fn action(&self, id: NodeId) -> Option<Action> {
        self.actions.get(&id).copied().or_else(|| self.action(self.document.element(id).parent?))
    }

    /// Everything Tab reaches, in turn.
    pub fn order(&self) -> Vec<Action> {
        tab_sequence(&self.document).iter().map(|id| self.actions[id]).collect()
    }

    /// The card on the left, beside the aircraft.
    pub fn card(&mut self, size: [f64; 2]) -> NodeId {
        let root = self.add(None, "page", Element { size: size.map(Extent::px), ..Element::new("") });
        let style = Style { fill: hex(NAVY, 0.88), border: hex(WHITE, 0.12), border_width: 1.0, radius: 16.0, shadow: 48.0, ..Style::NONE };
        let card = Element {
            hold: [Hold::Start(48.0), Hold::Center(0.0)],
            size: [Extent::px(CARD), Extent::HUG],
            padding: [28.0, 24.0, 28.0, 28.0],
            layout: column(16.0),
            style,
            ..Element::new("")
        };
        self.add(Some(root), "card", card)
    }

    /// A title over the stripes along the aircraft's side.
    pub fn heading(&mut self, card: NodeId, content: &str, size: f32) {
        let heading = self.add(Some(card), "heading", Element { layout: column(8.0), ..Element::new("") });
        self.add(Some(heading), "title", text(content, size, hex(WHITE, 1.0), Role::Heading));
        let stripes = self.add(Some(heading), "stripes", Element { layout: column(2.0), ..Element::new("") });
        for (name, height, color) in [("blue", 4.0, 0x3567BD), ("gold", 2.0, GOLD)] {
            let stripe = block(name, 0.0, height, hex(color, 1.0));
            self.add(Some(stripes), name, Element { size: [Extent::CONTENT, Extent::px(height)], style: Style { radius: 1.0, ..stripe.style }, ..stripe });
        }
    }

    pub fn note(&mut self, card: NodeId, name: &str, content: &str, color: u32) {
        self.add(Some(card), name, text(content, BODY, hex(color, 1.0), Role::Paragraph));
    }

    /// One of a few, side by side.
    pub fn choice(&mut self, menu: &Menu, card: NodeId, label: &str, options: &[(&str, Action, bool)]) {
        let section = self.add(Some(card), label, Element { layout: column(6.0), ..Element::new("") });
        self.add(Some(section), &format!("{label}/label"), text(label, BODY, hex(HAZE, 1.0), Role::Paragraph));
        let track = Element {
            layout: Layout::Row { gap: 3.0, justify: Justify::Start, align: Align::Stretch },
            padding: [3.0; 4],
            style: Style { fill: hex(0x000000, 0.28), radius: 10.0, ..Style::NONE },
            ..Element::new("")
        };
        let track = self.add(Some(section), &format!("{label}/track"), track);
        for (i, &(name, action, chosen)) in options.iter().enumerate() {
            let shade = if menu.hovered == Some(action) { 0.10 } else { 0.0 };
            let (ink, fill) = if chosen { (hex(NAVY, 1.0), hex(WHITE, 1.0)) } else { (hex(WHITE, 1.0), hex(WHITE, shade)) };
            let option = self.button(menu, track, &format!("{label}/{i}"), name, OPTION, ink, fill, action);
            let element = fluid(self.document.element(option).clone(), 0);
            *self.document.element_mut(option) = Element { padding: [6.0, 8.0, 6.0, 8.0], ..element };
        }
    }

    pub fn button(&mut self, menu: &Menu, parent: NodeId, name: &str, label: &str, size: f32, ink: [f32; 4], fill: [f32; 4], action: Action) -> NodeId {
        let focused = menu.focus == Some(action);
        let mut button = Element {
            layout: Layout::Row { gap: 0.0, justify: Justify::Center, align: Align::Center },
            padding: [22.0, 12.0, 22.0, 12.0],
            style: Style { fill, border: hex(GOLD, 1.0), border_width: if focused { 2.0 } else { 0.0 }, radius: 8.0, ..Style::NONE },
            ..Element::new("")
        };
        (button.semantics.role, button.semantics.label, button.semantics.focusable) = (Role::Button, label.into(), true);
        let button = self.add(Some(parent), name, button);
        self.add(Some(button), &format!("{name}/text"), text(label, size, ink, Role::Paragraph));
        self.actions.insert(button, action);
        button
    }

    /// Something to type in.
    pub fn field(&mut self, menu: &Menu, parent: NodeId, label: &str, value: &str, field: Field) {
        let action = Action::Edit(field);
        let focused = menu.focus == Some(action);
        let centred = |gap| Layout::Row { gap, justify: Justify::Start, align: Align::Center };
        let row = self.add(Some(parent), label, Element { layout: centred(8.0), ..Element::new("") });
        let name = Element { size: [Extent::px(52.0), Extent::CONTENT], ..text(label, BODY, hex(HAZE, 1.0), Role::Paragraph) };
        self.add(Some(row), &format!("{label}/label"), name);
        let shade = if focused || menu.hovered == Some(action) { 0.42 } else { 0.28 };
        let mut input = Element {
            size: [Extent::CONTENT, Extent::px(36.0)],
            layout: centred(1.0),
            padding: [12.0, 0.0, 12.0, 0.0],
            style: Style { fill: hex(0x000000, shade), border: hex(GOLD, 1.0), border_width: if focused { 2.0 } else { 0.0 }, radius: 8.0, clip: true, ..Style::NONE },
            ..Element::new("")
        };
        (input.semantics.label, input.semantics.description, input.semantics.focusable) = (label.into(), value.into(), true);
        let input = self.add(Some(row), &format!("{label}/input"), fluid(input, 0));
        self.actions.insert(input, action);
        if !value.is_empty() {
            self.add(Some(input), &format!("{label}/value"), text(value, BODY, hex(WHITE, 1.0), Role::Paragraph));
        }
        if focused {
            self.add(Some(input), &format!("{label}/caret"), block("", 2.0, 18.0, hex(GOLD, 1.0)));
        }
    }
}
