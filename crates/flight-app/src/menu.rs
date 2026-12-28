//! The menu a flight is set up in, and the card shown while it is made ready.
//! [`Menu`] is what was chosen and what a key or click does to it;
//! [`Menu::page`] and [`waiting`] only say how that looks:
//! like the radios in the aircraft's panel, black units screwed into a rack one
//! over the other, with amber displays and push buttons whose lamps are lit.
use crate::interface::{BODY, BUTTON, HEADING, LEGEND, OPTION, TITLE};
use crate::launch::{Flight, Place};
use layout_engine::constraint::NodeId;
use layout_engine::document::{tab_sequence, Align, Document, Element, Extent, Hold, Justify, Layout, Role, Style};
use layout_engine::scenes::{block, column, fluid, hex, text};
use std::collections::BTreeMap;
use winit::keyboard::{Key, NamedKey};

/// The most characters a field takes.
const LONGEST: usize = 48;

/// The rack behind the units, their painted faces, and what is let into those.
const RACK: u32 = 0x0B0C0D;
const FACE: u32 = 0x282A2D;
const EDGE: u32 = 0x45484C;
const WELL: u32 = 0x060707;
/// A button's cap, and under the pointer.
const CAP: u32 = 0x17181A;
const CAP_HOVERED: u32 = 0x33363A;
const ENGRAVED: u32 = 0xE9E6DC;
/// A display's digits, lit and dimmed.
const AMBER: u32 = 0xFFA83D;
const DIMMED: u32 = 0x9A6426;
const RED: u32 = 0xFF6B57;
/// A button's lamp, lit and out.
const LAMP: u32 = 0x7BE58F;
const LAMP_OUT: u32 = 0x26302A;
/// The button that flies, and under the pointer.
const GO: u32 = 0xF0B23C;
const GO_HOVERED: u32 = 0xFFC658;
/// The ring round what the mouse can take.
const REACHED: u32 = 0xF4FDFF;
const SCREW: u32 = 0x74777A;
const CARD: f64 = 424.0;
/// How far a unit's meter reaches, as wide as its display.
const METER: f64 = 358.0;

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
    /// The place that is the ground already: only one fits in a run.
    pub open: String,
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
        let rack = page.rack(size);
        page.nameplate(rack, "Cessna 172", TITLE);

        let places = page.unit(rack, "Place", Some("Place"));
        for (i, place) in self.places.iter().enumerate() {
            page.line(self, places, &format!("place/{i}"), &place.name, place.folder == flight.place, Action::Place(i));
        }
        if flight.place != self.open {
            page.note(places, "elsewhere", "Fly keeps this for the next start of the game.", ENGRAVED);
        }
        let pilots = page.unit(rack, "Pilots", Some("Pilots"));
        page.choice(self, pilots, "Pilots", &[("Alone", Action::Together(false), !flight.together), ("Together", Action::Together(true), flight.together)]);
        if flight.together {
            page.field(self, pilots, "Name", &flight.name, Field::Name);
            page.field(self, pilots, "Room", &flight.room, Field::Room);
            page.field(self, pilots, "Server", &flight.server, Field::Server);
        }
        if cfg!(xr) {
            let view = page.unit(rack, "View", Some("View"));
            page.choice(self, view, "View", &[("Screen", Action::Headset(false), !flight.headset), ("Headset", Action::Headset(true), flight.headset)]);
        }
        let actions = page.unit(rack, "actions", None);
        if let Some(error) = &self.error {
            let display = page.display(actions, "error", false);
            page.note(display, "error/text", error, RED);
        }
        let row = Layout::Row { gap: 8.0, justify: Justify::Start, align: Align::Stretch };
        let row = page.add(Some(actions), "actions/row", Element { layout: row, ..Element::new("") });
        let lit = if self.hovered == Some(Action::Fly) { GO_HOVERED } else { GO };
        let fly = page.button(self, row, "fly", "Fly", BUTTON, RACK, lit, Action::Fly);
        *page.document.element_mut(fly) = fluid(page.document.element(fly).clone(), 0);
        // A page is closed, not quit.
        if cfg!(not(target_arch = "wasm32")) {
            let cap = if self.hovered == Some(Action::Quit) { CAP_HOVERED } else { CAP };
            page.button(self, row, "quit", "Quit", BUTTON, ENGRAVED, cap, Action::Quit);
        }
        page
    }
}

/// What is shown at `title` while the flight there is made ready.
/// `share` of it is done, where that is known.
pub fn waiting(size: [f64; 2], title: &str, status: &str, share: Option<f64>) -> Page {
    let mut page = Page::default();
    let rack = page.rack(size);
    page.nameplate(rack, title, HEADING);
    let unit = page.unit(rack, "waiting", None);
    let display = page.display(unit, "status", false);
    page.note(display, "status/text", status, AMBER);
    if let Some(share) = share {
        let track = Element { size: [Extent::px(METER), Extent::px(6.0)], ..block("", METER, 6.0, hex(WELL, 1.0)) };
        let track = page.add(Some(unit), "share", track);
        page.add(Some(track), "share/done", block("", METER * share.clamp(0.0, 1.0), 6.0, hex(AMBER, 1.0)));
    }
    page
}

/// The ring round a control, `radius` around `at`, that the mouse can take or
/// has `held`. Dark on both sides, so it stands out from what is bright too.
pub fn ring(size: [f64; 2], at: [f64; 2], radius: f64, held: bool) -> Page {
    let mut page = Page::default();
    let root = page.add(None, "page", Element { size: size.map(Extent::px), ..Element::new("") });
    let (color, width) = if held { (GO_HOVERED, 5.0) } else { (REACHED, 3.0) };
    let mut circle = |name: &str, radius: f64, color: [f32; 4], width: f32| {
        let style = Style { border: color, border_width: width, radius: radius as f32, ..Style::NONE };
        page.add(Some(root), name, Element { hold: at.map(|at| Hold::Start(at - radius)), size: [Extent::px(2.0 * radius); 2], style, ..Element::new("") });
    };
    circle("ring/edge", radius + 1.5, hex(RACK, 0.7), width + 3.0);
    circle("ring", radius, hex(color, 1.0), width);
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

    /// The rack on the left, beside the aircraft.
    pub fn rack(&mut self, size: [f64; 2]) -> NodeId {
        let root = self.add(None, "page", Element { size: size.map(Extent::px), ..Element::new("") });
        let style = Style { fill: hex(RACK, 1.0), border: hex(EDGE, 0.5), border_width: 1.0, radius: 8.0, shadow: 48.0, ..Style::NONE };
        let rack = Element {
            hold: [Hold::Start(48.0), Hold::Center(0.0)],
            size: [Extent::px(CARD), Extent::HUG],
            padding: [5.0; 4],
            layout: column(3.0),
            style,
            ..Element::new("")
        };
        self.add(Some(root), "rack", rack)
    }

    /// A unit in the `rack`, held by a screw in each corner, what it is for
    /// engraved over what is in it.
    pub fn unit(&mut self, rack: NodeId, name: &str, legend: Option<&str>) -> NodeId {
        let style = Style { fill: hex(FACE, 1.0), border: hex(EDGE, 1.0), border_width: 1.0, radius: 4.0, ..Style::NONE };
        let layout = Layout::Row { gap: 10.0, justify: Justify::Start, align: Align::Stretch };
        let unit = self.add(Some(rack), &format!("{name}/unit"), Element { layout, padding: [8.0; 4], style, ..Element::new("") });
        self.screws(unit, &format!("{name}/left"), [true, false]);
        let face = Element { layout: column(8.0), padding: [0.0, 6.0, 0.0, 6.0], ..Element::new("") };
        let face = self.add(Some(unit), &format!("{name}/face"), fluid(face, 0));
        self.screws(unit, &format!("{name}/right"), [false, true]);
        if let Some(legend) = legend {
            self.engrave(face, &format!("{name}/legend"), legend);
        }
        face
    }

    /// The two screws down one side of a unit, their slots as `level` as
    /// whoever drove them in left them.
    pub fn screws(&mut self, unit: NodeId, name: &str, level: [bool; 2]) {
        let side = Layout::Column { gap: 0.0, justify: Justify::SpaceBetween, align: Align::Center };
        let side = self.add(Some(unit), name, Element { layout: side, ..Element::new("") });
        for (i, level) in level.into_iter().enumerate() {
            let head = Element {
                size: [Extent::px(10.0); 2],
                layout: Layout::Row { gap: 0.0, justify: Justify::Center, align: Align::Center },
                style: Style { fill: hex(SCREW, 1.0), border: hex(RACK, 1.0), border_width: 1.0, radius: 5.0, ..Style::NONE },
                ..Element::new("")
            };
            let head = self.add(Some(side), &format!("{name}/{i}"), head);
            let [width, height] = if level { [7.0, 1.5] } else { [1.5, 7.0] };
            let slot = block("", width, height, hex(RACK, 1.0));
            self.add(Some(head), &format!("{name}/{i}/slot"), Element { style: Style { radius: 0.0, ..slot.style }, ..slot });
        }
    }

    /// Engraved in capitals, as everything on a panel is.
    pub fn engrave(&mut self, parent: NodeId, name: &str, content: &str) -> NodeId {
        self.add(Some(parent), name, text(&content.to_uppercase(), LEGEND, hex(ENGRAVED, 1.0), Role::Paragraph))
    }

    /// The unit on top, with the title engraved in it.
    pub fn nameplate(&mut self, rack: NodeId, content: &str, size: f32) {
        let face = self.unit(rack, "nameplate", None);
        self.add(Some(face), "title", text(content, size, hex(ENGRAVED, 1.0), Role::Heading));
    }

    pub fn note(&mut self, parent: NodeId, name: &str, content: &str, color: u32) {
        self.add(Some(parent), name, text(content, BODY, hex(color, 1.0), Role::Paragraph));
    }

    /// A window with something lit behind it.
    pub fn display(&mut self, parent: NodeId, name: &str, focused: bool) -> NodeId {
        let display = Element {
            layout: Layout::Row { gap: 1.0, justify: Justify::Start, align: Align::Center },
            padding: [12.0, 7.0, 12.0, 7.0],
            style: Style { fill: hex(WELL, 1.0), border: hex(if focused { AMBER } else { EDGE }, 1.0), border_width: if focused { 2.0 } else { 1.0 }, radius: 3.0, clip: true, ..Style::NONE },
            ..Element::new("")
        };
        self.add(Some(parent), name, display)
    }

    /// One of several on displays one over the other, the `chosen` one bright.
    pub fn line(&mut self, menu: &Menu, parent: NodeId, name: &str, content: &str, chosen: bool, action: Action) {
        let line = self.display(parent, name, menu.focus == Some(action));
        let semantics = &mut self.document.element_mut(line).semantics;
        (semantics.role, semantics.label, semantics.focusable) = (Role::Button, content.into(), true);
        let color = if chosen || menu.hovered == Some(action) { AMBER } else { DIMMED };
        self.add(Some(line), &format!("{name}/text"), text(content, HEADING, hex(color, 1.0), Role::Paragraph));
        self.actions.insert(line, action);
    }

    /// One of a few, side by side, a lamp lit over the chosen one.
    pub fn choice(&mut self, menu: &Menu, parent: NodeId, label: &str, options: &[(&str, Action, bool)]) {
        let row = Layout::Row { gap: 8.0, justify: Justify::Start, align: Align::Stretch };
        let row = self.add(Some(parent), &format!("{label}/row"), Element { layout: row, ..Element::new("") });
        for (i, &(name, action, chosen)) in options.iter().enumerate() {
            let cap = if menu.hovered == Some(action) { CAP_HOVERED } else { CAP };
            let id = format!("{label}/{i}");
            let option = self.button(menu, row, &id, name, OPTION, ENGRAVED, cap, action);
            let element = fluid(self.document.element(option).clone(), 0);
            let layout = Layout::Row { gap: 10.0, justify: Justify::Center, align: Align::Center };
            *self.document.element_mut(option) = Element { layout, padding: [10.0, 9.0, 10.0, 9.0], ..element };
            let lamp = block("", 18.0, 5.0, hex(if chosen { LAMP } else { LAMP_OUT }, 1.0));
            let glow = if chosen { 6.0 } else { 0.0 };
            self.add(Some(option), &format!("{id}/lamp"), Element { style: Style { radius: 1.5, shadow: glow, ..lamp.style }, ..lamp });
        }
    }

    pub fn button(&mut self, menu: &Menu, parent: NodeId, name: &str, label: &str, size: f32, ink: u32, cap: u32, action: Action) -> NodeId {
        let focused = menu.focus == Some(action);
        let mut button = Element {
            layout: Layout::Row { gap: 0.0, justify: Justify::Center, align: Align::Center },
            padding: [22.0, 12.0, 22.0, 12.0],
            style: Style { fill: hex(cap, 1.0), border: hex(if focused { AMBER } else { RACK }, 1.0), border_width: 2.0, radius: 5.0, shadow: 6.0, ..Style::NONE },
            ..Element::new("")
        };
        (button.semantics.role, button.semantics.label, button.semantics.focusable) = (Role::Button, label.into(), true);
        let button = self.add(Some(parent), name, button);
        self.add(Some(button), &format!("{name}/text"), text(&label.to_uppercase(), size, hex(ink, 1.0), Role::Paragraph));
        self.actions.insert(button, action);
        button
    }

    /// Something to type in.
    pub fn field(&mut self, menu: &Menu, parent: NodeId, label: &str, value: &str, field: Field) {
        let action = Action::Edit(field);
        let focused = menu.focus == Some(action);
        let row = self.add(Some(parent), label, Element { layout: Layout::Row { gap: 8.0, justify: Justify::Start, align: Align::Center }, ..Element::new("") });
        let legend = self.engrave(row, &format!("{label}/legend"), label);
        self.document.element_mut(legend).size[0] = Extent::px(52.0);
        let input = self.display(row, &format!("{label}/input"), focused);
        let mut element = fluid(self.document.element(input).clone(), 0);
        (element.semantics.label, element.semantics.description, element.semantics.focusable) = (label.into(), value.into(), true);
        element.size[1] = Extent::px(34.0);
        *self.document.element_mut(input) = Element { padding: [12.0, 0.0, 12.0, 0.0], ..element };
        self.actions.insert(input, action);
        if !value.is_empty() {
            let color = if focused || menu.hovered == Some(action) { 0xFFC172 } else { AMBER };
            self.add(Some(input), &format!("{label}/value"), text(value, OPTION, hex(color, 1.0), Role::Paragraph));
        }
        if focused {
            self.add(Some(input), &format!("{label}/caret"), block("", 2.0, 18.0, hex(AMBER, 1.0)));
        }
    }
}
