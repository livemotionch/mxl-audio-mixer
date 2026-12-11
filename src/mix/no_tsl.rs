//! TSL is not in the Livemotion fork (1.7.3-lm.11): the mixer's tally is the
//! IS-07 tally of its inputs (`crate::tally_is07`), and the stack takes TSL
//! from outside and delivers it over IS-07 (lm-mxl-stack `docs/tally-is07.md`).
//!
//! A mix saved or exported by 1.7.3-lm.10 or older (or by upstream) may hold
//! what TSL used: a strip's `tally_index`, and logic blocks of type `tally`
//! (a TSL index on air) and `tsl-out`. [`remove`] takes them out of the mix's
//! JSON before it is parsed, with the wires of those blocks, so such a mix
//! loads as it is (no load warning: nothing the operator can act on is lost).

use serde_json::Value;

/// The logic block types that were TSL's.
pub const BLOCK_TYPES: [&str; 2] = ["tally", "tsl-out"];

/// What [`remove`] took out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Removed {
    /// Strips that had a `tally_index`.
    pub tally_indexes: usize,
    /// `tally` and `tsl-out` blocks (graphs and macros).
    pub blocks: usize,
}

impl Removed {
    pub fn any(&self) -> bool {
        self.tally_indexes + self.blocks > 0
    }
}

/// Take TSL's fields and logic blocks out of the JSON of a mix (see the module).
pub fn remove(mix: &mut Value) -> Removed {
    let mut removed = Removed::default();
    if let Some(strips) = mix.get_mut("strips").and_then(Value::as_array_mut) {
        for s in strips.iter_mut().filter_map(Value::as_object_mut) {
            if s.remove("tally_index").is_some() {
                removed.tally_indexes += 1;
            }
        }
    }
    for key in ["logic", "logic_macros"] {
        if let Some(graphs) = mix.get_mut(key).and_then(Value::as_array_mut) {
            for g in graphs.iter_mut() {
                removed.blocks += remove_blocks(g);
            }
        }
    }
    removed
}

/// Take the TSL blocks of one graph or macro out, with their wires.
fn remove_blocks(graph: &mut Value) -> usize {
    let Some(blocks) = graph.get_mut("blocks").and_then(Value::as_array_mut) else {
        return 0;
    };
    let mut ids = Vec::new();
    blocks.retain(|b| {
        let tsl = b
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| BLOCK_TYPES.contains(&t));
        if tsl {
            ids.push(
                b.get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            );
        }
        !tsl
    });
    if let Some(wires) = graph.get_mut("wires").and_then(Value::as_array_mut) {
        wires.retain(|w| {
            !["from_block", "to_block"].iter().any(|end| {
                w.get(end)
                    .and_then(Value::as_str)
                    .is_some_and(|id| ids.iter().any(|t| t == id))
            })
        });
    }
    ids.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A mix of 1.7.3-lm.10 with every TSL field: a strip's tally index, a
    /// `tally` block and a `tsl-out` block in a graph, a `tsl-out` in a macro.
    fn lm10_mix() -> Value {
        use crate::mix::model::{Bus, Strip};
        use crate::mix::{Format, Mix};
        let mut m = Mix::default();
        m.strips.push(Strip::new("vox", Format::Mono));
        m.strips.push(Strip::new("gtr", Format::Mono));
        m.buses.push(Bus::new("main", Format::Stereo));
        let mut v = serde_json::to_value(&m).unwrap();
        v["strips"][0]["tally_index"] = json!(3);
        v["strips"][0]["afv"] =
            json!({"enabled": true, "depth_db": "-inf", "fade_in_ms": 0, "fade_out_ms": 0});
        v["logic"] = json!([{
            "id": "g", "name": "G",
            "blocks": [
                {"id": "t", "type": "tally", "index": 3},
                {"id": "b", "type": "button"},
                {"id": "m", "type": "set-mute", "signal": "gtr"},
                {"id": "o", "type": "tsl-out", "index": 7}
            ],
            "wires": [
                {"from_block": "t", "from_port": "out", "to_block": "m", "to_port": "in"},
                {"from_block": "b", "from_port": "out", "to_block": "o", "to_port": "left"},
                {"from_block": "b", "from_port": "out", "to_block": "m", "to_port": "in"}
            ]
        }]);
        v["logic_macros"] = json!([{
            "id": "mac", "name": "Mac",
            "blocks": [
                {"id": "i", "type": "macro-in", "name": "on", "value_type": "boolean"},
                {"id": "o", "type": "tsl-out", "index": null}
            ],
            "wires": [
                {"from_block": "i", "from_port": "out", "to_block": "o", "to_port": "left"}
            ]
        }]);
        v
    }

    #[test]
    fn a_mix_of_lm10_loads_without_its_tsl() {
        let mut v = lm10_mix();
        // As it is, this version refuses it.
        assert!(serde_json::from_value::<crate::mix::Mix>(v.clone()).is_err());
        let removed = remove(&mut v);
        assert_eq!(
            removed,
            Removed {
                tally_indexes: 1,
                blocks: 3
            }
        );
        let mix: crate::mix::Mix = serde_json::from_value(v.clone()).unwrap();
        assert!(mix.strips[0].afv.is_some_and(|a| a.enabled));
        let g = &mix.logic[0];
        assert_eq!(
            g.blocks.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(),
            ["b", "m"]
        );
        assert_eq!(g.wires.len(), 1);
        assert_eq!(g.wires[0].from_block, "b");
        assert_eq!(mix.logic_macros[0].blocks.len(), 1);
        assert!(mix.logic_macros[0].wires.is_empty());
        assert_eq!(crate::mix::logic::issues(&mix), vec![]);
        // Nothing left: a second pass removes nothing.
        assert!(!remove(&mut v).any());
    }

    #[test]
    fn the_tolerant_load_drops_tsl_without_a_warning() {
        let (mix, dropped) = crate::mix::tolerant::mix(lm10_mix()).unwrap();
        assert_eq!(dropped, Vec::<String>::new());
        assert_eq!(mix.logic[0].blocks.len(), 2);
    }
}
