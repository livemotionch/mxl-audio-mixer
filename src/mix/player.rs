//! Audio players and cart pages in the show (Livemotion fork, lm-mxl-stack
//! `docs/audio-player.md` §4): how many players, their names, load mode and
//! crossfade, the clip each has loaded, and the cart pages. The transport
//! (playing, position) is operating state and lives in [`crate::player`].

use serde::{Deserialize, Serialize};

/// Most players of a mix.
pub const MAX_PLAYERS: usize = crate::engine::player::MAX_PLAYERS;
/// Most cart pages and keys per page.
pub const MAX_CART_PAGES: usize = 64;
pub const MAX_CART_KEYS: usize = 128;
/// The longest crossfade of a player.
pub const MAX_CROSSFADE_MS: f64 = 30_000.0;
/// Players of a new show.
pub const DEFAULT_PLAYERS: usize = 4;

/// What a load does while the player plays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoadMode {
    #[default]
    Cut,
    Crossfade,
}

fn default_crossfade() -> f64 {
    500.0
}

/// A player of the show: `pl-<k>`, k from 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayerConfig {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub load_mode: LoadMode,
    #[serde(default = "default_crossfade")]
    pub crossfade_ms: f64,
    /// The clip it has loaded (`c-<n>` of the pool); after a restart it is
    /// loaded again, stopped at its in point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip: Option<String>,
}

impl PlayerConfig {
    /// Player `k` (from 1) with its default name.
    pub fn new(k: usize) -> Self {
        Self {
            id: player_id(k),
            name: format!("Player {k}"),
            load_mode: LoadMode::Cut,
            crossfade_ms: default_crossfade(),
            clip: None,
        }
    }
}

/// The id of player `k` (from 1).
pub fn player_id(k: usize) -> String {
    format!("pl-{k}")
}

/// The slot (from 0) of a player id `pl-<k>`.
pub fn player_slot(id: &str) -> Option<usize> {
    let k: usize = id.strip_prefix("pl-")?.parse().ok()?;
    (1..=MAX_PLAYERS).contains(&k).then(|| k - 1)
}

/// A cart key: a clip and the player it plays on (`None`: the page's).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CartKey {
    pub clip: String,
    #[serde(default)]
    pub player: Option<String>,
}

/// A named page of cart keys; an empty place is `null`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CartPage {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub player: Option<String>,
    #[serde(default)]
    pub keys: Vec<Option<CartKey>>,
}

impl CartPage {
    /// The player key `index` plays on.
    pub fn key_player(&self, index: usize) -> Option<&str> {
        let key = self.keys.get(index)?.as_ref()?;
        key.player.as_deref().or(self.player.as_deref())
    }
}

/// The players and carts of `mix` are consistent: ids `pl-1` … `pl-n` in
/// order, at most [`MAX_PLAYERS`], cart pages naming players that exist.
pub fn validate(mix: &super::Mix) -> Result<(), String> {
    if mix.players.len() > MAX_PLAYERS {
        return Err(format!("at most {MAX_PLAYERS} players"));
    }
    for (i, p) in mix.players.iter().enumerate() {
        if p.id != player_id(i + 1) {
            return Err(format!(
                "player {} must be {} (players are pl-1 to pl-n)",
                p.id,
                player_id(i + 1)
            ));
        }
        if p.name.trim().is_empty() || p.name.len() > 64 {
            return Err(format!("player {}: name must be 1 to 64 characters", p.id));
        }
        if !(0.0..=MAX_CROSSFADE_MS).contains(&p.crossfade_ms) {
            return Err(format!(
                "player {}: crossfade_ms must be 0 to {MAX_CROSSFADE_MS}",
                p.id
            ));
        }
    }
    let known = |id: &str| mix.players.iter().any(|p| p.id == id);
    if mix.carts.len() > MAX_CART_PAGES {
        return Err(format!("at most {MAX_CART_PAGES} cart pages"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for page in &mix.carts {
        if page.id.is_empty() || page.id.len() > 32 || !ids.insert(page.id.as_str()) {
            return Err(format!(
                "cart page id {:?} is empty, too long or used twice",
                page.id
            ));
        }
        if page.keys.len() > MAX_CART_KEYS {
            return Err(format!(
                "cart page {}: at most {MAX_CART_KEYS} keys",
                page.id
            ));
        }
        if let Some(p) = page.player.as_deref().filter(|p| !known(p)) {
            return Err(format!("cart page {}: player {p} does not exist", page.id));
        }
        for key in page.keys.iter().flatten() {
            if let Some(p) = key.player.as_deref().filter(|p| !known(p)) {
                return Err(format!("cart page {}: player {p} does not exist", page.id));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_and_ids() {
        assert_eq!(player_slot("pl-1"), Some(0));
        assert_eq!(player_slot("pl-16"), Some(15));
        assert_eq!(player_slot("pl-17"), None);
        assert_eq!(player_slot("pl-0"), None);
        assert_eq!(player_slot("x"), None);
        assert_eq!(player_id(3), "pl-3");
    }

    #[test]
    fn cart_json_shape() {
        let page: CartPage = serde_json::from_value(serde_json::json!({
            "id": "p-1", "name": "Jingles", "player": "pl-1",
            "keys": [{"clip": "c-1", "player": null}, null, {"clip": "c-2", "player": "pl-2"}]
        }))
        .unwrap();
        assert_eq!(page.key_player(0), Some("pl-1"));
        assert_eq!(page.key_player(1), None);
        assert_eq!(page.key_player(2), Some("pl-2"));
        let back = serde_json::to_value(&page).unwrap();
        assert_eq!(
            back["keys"][0],
            serde_json::json!({"clip": "c-1", "player": null})
        );
    }

    /// A show with players, carts and strips reading a player.
    fn show() -> crate::mix::Mix {
        use crate::mix::model::{Patch, PatchPoint, PlayerPoint, Strip};
        use crate::mix::{Format, Mix};
        let mut m = Mix::fresh();
        m.players[0].clip = Some("c-1".into());
        m.players[1].name = "Bed".into();
        m.players[1].load_mode = LoadMode::Crossfade;
        m.carts.push(CartPage {
            id: "p-1".into(),
            name: "Jingles".into(),
            player: Some("pl-1".into()),
            keys: vec![
                Some(CartKey {
                    clip: "c-1".into(),
                    player: None,
                }),
                None,
                Some(CartKey {
                    clip: "c-2".into(),
                    player: Some("pl-2".into()),
                }),
            ],
        });
        let pl = |player: &str, channel| {
            Some(Patch::Player(PlayerPoint {
                player: player.into(),
                channel,
            }))
        };
        let mut a = Strip::new("jingles", Format::Stereo);
        a.patch = vec![pl("pl-1", 1), pl("pl-1", 2)];
        let mut b = Strip::new("mic", Format::Stereo);
        b.patch = vec![
            Some(Patch::Input(PatchPoint {
                input: 1,
                channel: 1,
            })),
            None,
        ];
        b.patch_b = vec![pl("pl-2", 1), pl("pl-2", 2)];
        m.strips.push(a);
        m.strips.push(b);
        m
    }

    #[test]
    fn a_show_with_players_round_trips() {
        let m = show();
        assert_eq!(m.validate(2, 96), Ok(()));
        let saved = crate::mix::rollback::for_saving(&m);
        let (back, dropped) = crate::mix::tolerant::mix(saved.clone()).unwrap();
        assert!(dropped.is_empty(), "{dropped:?}");
        assert_eq!(back, m);
        // The player channels are `null` for older versions, exact beside.
        let s = &saved["strips"][0];
        assert_eq!(s["patch"], serde_json::json!([null, null]));
        assert_eq!(
            s["patch_players"][1],
            serde_json::json!({"player": "pl-1", "channel": 2})
        );
        assert_eq!(
            saved["strips"][1]["patch_b"],
            serde_json::json!([null, null])
        );
        assert_eq!(
            saved["strips"][1]["patch"][0],
            serde_json::json!({"input": 1, "channel": 1})
        );
    }

    /// What 1.7.3-lm.1 does with it: it restores `patch_exact` and drops the
    /// fields it does not know (`players`, `carts`, `patch_players`,
    /// `patch_b_players`, D279). What is left must parse with its model: no
    /// player patch anywhere.
    #[test]
    fn an_older_version_reads_the_players_as_silent_channels() {
        let mut m = show();
        // A strip with a signal patch too: 1.6 writes it to `patch_exact`.
        let mut c = crate::mix::model::Strip::new("both", crate::mix::Format::Stereo);
        c.patch = vec![
            Some(crate::mix::model::Patch::Signal(
                crate::mix::model::SignalPoint {
                    signal: "jingles".into(),
                    tap: None,
                    channel: 1,
                },
            )),
            Some(crate::mix::model::Patch::Player(
                crate::mix::model::PlayerPoint {
                    player: "pl-3".into(),
                    channel: 2,
                },
            )),
        ];
        m.strips.push(c);
        assert_eq!(m.validate(2, 96), Ok(()));
        let mut v = crate::mix::rollback::for_saving(&m);
        let o = v.as_object_mut().unwrap();
        o.remove("players");
        o.remove("carts");
        for s in v["strips"].as_array_mut().unwrap() {
            let s = s.as_object_mut().unwrap();
            s.remove("patch_players");
            s.remove("patch_b_players");
            if let Some(exact) = s.remove("patch_exact") {
                s.insert("patch".into(), exact);
            }
        }
        let text = v.to_string();
        assert!(!text.contains("\"player\""), "{text}");
        // Parses here too (no players: the strips' channels are unpatched).
        let old: crate::mix::Mix = serde_json::from_value(v).unwrap();
        assert!(old.players.is_empty());
        assert_eq!(old.strips[2].patch[1], None);
        assert!(old.strips[2].patch[0].is_some());
    }

    #[test]
    fn an_older_show_loads_without_players() {
        let mut m = crate::mix::Mix::default();
        m.strips.push(crate::mix::model::Strip::new(
            "vox",
            crate::mix::Format::Mono,
        ));
        let v = serde_json::to_value(&m).unwrap();
        assert!(v.get("players").is_none() && v.get("carts").is_none());
        let (back, dropped) = crate::mix::tolerant::mix(v).unwrap();
        assert!(dropped.is_empty());
        assert_eq!(back, m);
        assert!(back.players.is_empty());
    }

    #[test]
    fn validation() {
        use crate::mix::model::{Patch, PlayerPoint, Strip};
        let mut m = show();
        m.players[1].id = "pl-7".into();
        assert!(m.validate(2, 96).is_err());
        let mut m = show();
        m.players.truncate(1);
        assert!(m.validate(2, 96).unwrap_err().contains("pl-2"));
        let mut m = show();
        let mut s = Strip::new("x", crate::mix::Format::Mono);
        s.patch = vec![Some(Patch::Player(PlayerPoint {
            player: "pl-1".into(),
            channel: 3,
        }))];
        m.strips.push(s);
        assert!(m.validate(2, 96).unwrap_err().contains("channel 3"));
        // The untagged JSON form.
        let p: Patch =
            serde_json::from_value(serde_json::json!({"player": "pl-1", "channel": 1})).unwrap();
        assert_eq!(
            p,
            Patch::Player(PlayerPoint {
                player: "pl-1".into(),
                channel: 1
            })
        );
        assert!(show().strips[0].reads_player());
        assert!(!show().strips[1].reads_player(), "set A is heard");
    }
}
