//! The NMOS node (`mxl-nmos`, §3.1): one Device, `MIXER_INPUT_FLOWS` audio
//! receivers and per input two IS-07 tally receivers (Program, Preview; the
//! Livemotion fork, `docs/tally-is07.md` there). The senders of published
//! outputs are in [`crate::outputs`].

use std::path::PathBuf;

use mxl_nmos::{
    media_types, Device, EventReceiver, Format, MxlDomain, Node, NodeImplementation, Receiver,
    ReceiverCaps, Role,
};
use nmos_events::EventsClient;
use serde_json::json;
use tokio::sync::mpsc::UnboundedSender;

use crate::config::Config;
use crate::inputs::{InputConfig, Route};
use crate::mxlio::domain;

pub const DEVICE_KEY: &str = "mixer";
pub const DEVICE_NAME: &str = "Audio Mixer";

/// A receiver activation for the input manager.
pub struct RouteRequest {
    pub index: usize,
    pub route: Option<Route>,
}

pub fn receiver_key(index: usize) -> String {
    format!("in-{}", index + 1)
}

pub fn input_index(key: &str) -> Option<usize> {
    key.strip_prefix("in-")?
        .parse::<usize>()
        .ok()?
        .checked_sub(1)
}

/// Program or Preview: the two IS-07 tally receivers of an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TallyKind {
    Program,
    Preview,
}

impl TallyKind {
    pub const ALL: [TallyKind; 2] = [TallyKind::Program, TallyKind::Preview];

    /// `Program` or `Preview`, as in the receivers' labels and descriptions.
    pub fn name(self) -> &'static str {
        match self {
            TallyKind::Program => "Program",
            TallyKind::Preview => "Preview",
        }
    }

    fn key_suffix(self) -> &'static str {
        match self {
            TallyKind::Program => "tally-program",
            TallyKind::Preview => "tally-preview",
        }
    }
}

/// The key of an input's tally receiver: `in-<n>-tally-program` / `-preview`
/// (`index` from 0).
pub fn tally_key(index: usize, kind: TallyKind) -> String {
    format!("in-{}-{}", index + 1, kind.key_suffix())
}

/// The input (from 0) and kind of a tally receiver key.
pub fn tally_of_key(key: &str) -> Option<(usize, TallyKind)> {
    let rest = key.strip_prefix("in-")?;
    let (n, suffix) = rest.split_once('-')?;
    let kind = TallyKind::ALL
        .into_iter()
        .find(|k| k.key_suffix() == suffix)?;
    Some((n.parse::<usize>().ok()?.checked_sub(1)?, kind))
}

/// An input's IS-07 tally receiver (boolean, WebSocket transport). The label
/// follows the input's (`Input 3 Tally Program`, or `<track> Tally Program` once
/// the stack renamed the input); the description `MXL audio input <n> Tally
/// Program` stays, as the audio receiver's does, so the stack matches it.
pub fn tally_receiver(input: &InputConfig, kind: TallyKind) -> EventReceiver {
    let mut r = EventReceiver::boolean(tally_key(input.input - 1, kind), DEVICE_KEY)
        .label(format!("{} Tally {}", input.label, kind.name()))
        .description(format!(
            "MXL audio input {} Tally {}",
            input.input,
            kind.name()
        ));
    mxl_nmos::add_group_hint(&mut r.tags, &input.label, &format!("Tally {}", kind.name()));
    r
}

/// Insert (or update, keeping their connections) the audio receiver and the two
/// tally receivers of `input`.
pub fn insert_input(node: &Node, input: &InputConfig) -> Result<(), mxl_nmos::Error> {
    node.insert_receiver(receiver(input))?;
    for kind in TallyKind::ALL {
        node.insert_event_receiver(tally_receiver(input, kind))?;
    }
    Ok(())
}

/// The receiver of an input (BCP-004-01 caps: float32, 1–64 channels, 48 kHz).
pub fn receiver(input: &InputConfig) -> Receiver {
    let mut r = Receiver::mxl(
        receiver_key(input.input - 1),
        DEVICE_KEY,
        Format::Audio,
        vec![media_types::AUDIO_FLOAT32.into()],
    );
    r.label = input.label.clone();
    r.description = format!("MXL audio input {}", input.input);
    r.caps = ReceiverCaps {
        media_types: vec![media_types::AUDIO_FLOAT32.into()],
        constraint_sets: vec![json!({
            "urn:x-nmos:cap:format:channel_count": {"minimum": 1, "maximum": 64},
            "urn:x-nmos:cap:format:sample_rate": {"enum": [{"numerator": 48000, "denominator": 1}]},
            "urn:x-nmos:cap:format:sample_depth": {"enum": [32]}
        })],
        version: None,
    };
    mxl_nmos::add_group_hint(&mut r.tags, &input.label, "Audio");
    r
}

/// The control side for the IS-05 loop check (D1), set once it exists.
pub type LoopCheck =
    std::sync::Arc<std::sync::OnceLock<std::sync::Arc<std::sync::Mutex<crate::control::Control>>>>;

/// Build the node. Activations of receivers go to `routes`; the callback accepts
/// at once and never waits for media (§3.1). Activations of the tally receivers
/// subscribe `events` (keys from [`tally_key`]).
pub fn build(
    config: &Config,
    inputs: &[InputConfig],
    routes: UnboundedSender<RouteRequest>,
    connections_path: PathBuf,
    loop_check: LoopCheck,
    events: EventsClient,
) -> Result<Node, mxl_nmos::Error> {
    let scan = config.scan_path.clone();
    let own = config.output_domain_dir.clone();
    let implementation = NodeImplementation::new(move |activation| {
        let routes = routes.clone();
        let loop_check = loop_check.clone();
        Box::pin(async move {
            if activation.role == Role::Receiver {
                if let Some(index) = input_index(&activation.key) {
                    // A route to an own output flow that carries this input would
                    // close a loop through MXL (D1): IS-05 answers 500 with why.
                    if let (true, Some(flow), Some(control)) = (
                        activation.master_enable,
                        activation.mxl_flow_id,
                        loop_check.get(),
                    ) {
                        let c = control.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(why) = c.own_loop(&c.mix, index + 1, flow) {
                            return Err(mxl_nmos::Rejected(why));
                        }
                    }
                    let route = match (
                        activation.master_enable,
                        activation.domain_path,
                        activation.mxl_flow_id,
                    ) {
                        (true, Some(domain), Some(flow)) => Some(Route { domain, flow }),
                        _ => None,
                    };
                    let _ = routes.send(RouteRequest { index, route });
                }
            }
            Ok(())
        })
    })
    .domains(move || {
        domain::scan(&scan, &own)
            .into_iter()
            .map(|d| MxlDomain {
                id: d.id,
                label: d.label,
                path: d.path,
            })
            .collect()
    })
    .on_connections_changed(move |all| {
        if let Err(err) = crate::state::save_connections(&connections_path, &all) {
            tracing::error!("saving the IS-05 connections failed: {err}");
        }
    })
    .events_client(events);
    let node = Node::new(config.nmos_settings(), implementation)?;
    node.insert_device(Device::new(DEVICE_KEY, DEVICE_NAME).description("MXL audio mixer"))?;
    for input in inputs {
        insert_input(&node, input)?;
    }
    Ok(node)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        assert_eq!(receiver_key(0), "in-1");
        assert_eq!(input_index("in-16"), Some(15));
        assert_eq!(input_index("in-0"), None);
        assert_eq!(input_index("out-1"), None);
        assert_eq!(input_index("in-3-tally-program"), None);
        assert_eq!(tally_key(2, TallyKind::Program), "in-3-tally-program");
        assert_eq!(tally_key(0, TallyKind::Preview), "in-1-tally-preview");
        assert_eq!(
            tally_of_key("in-12-tally-preview"),
            Some((11, TallyKind::Preview))
        );
        assert_eq!(tally_of_key("in-0-tally-program"), None);
        assert_eq!(tally_of_key("in-1"), None);
        assert_eq!(tally_of_key("in-1-tally-amber"), None);
    }

    #[test]
    fn tally_receivers_are_labelled_by_input_and_described_by_number() {
        let mut input = InputConfig::default_for(2);
        let r = tally_receiver(&input, TallyKind::Program);
        assert_eq!(r.key, "in-3-tally-program");
        assert_eq!(r.label, format!("{} Tally Program", input.label));
        assert_eq!(r.description, "MXL audio input 3 Tally Program");
        input.label = "Presenter".into();
        let r = tally_receiver(&input, TallyKind::Preview);
        assert_eq!(r.label, "Presenter Tally Preview");
        assert_eq!(r.description, "MXL audio input 3 Tally Preview");
    }
}
