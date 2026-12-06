#!/usr/bin/env bash
# Tally and audio-follows-video (§10.3) through MXL: TSL UMD 5.0 over UDP and TCP
# (tsl_send.py, UTF-16 labels), TSL_SCREEN, an AFV strip closed without tally,
# opened when its index is on air (sample-exact), closed on preview only, its fade,
# the tally API and metric; per-send AFV (follow/ignore) and the mixer's
# transition time (equal-power fades). Then IS-07 (the Livemotion fork): input 1's tally
# receivers activated over IS-05 against is07-fake-source (is07-kit, $IS07_FAKE_SOURCE
# and $IS07_PROBE or on the PATH) take precedence over TSL, open the strip on
# Program, hold it while the link is lost, and hand back to TSL when deactivated.
# shellcheck source=tests/integration/lib.sh
source "$(dirname "$0")/lib.sh"

FLOW=88888888-8888-4888-8888-888888888888
DOMAIN=99999999-9999-4999-8999-999999999999
UDP=${TSL_TEST_UDP:-8920}
TCP=${TSL_TEST_TCP:-8921}
SEND="$(dirname "$0")/tsl_send.py"
start_tone "$WORK/mxl/tones" "$FLOW" --domain-id "$DOMAIN" --channels 2
wait_until 10 "tone flow" test -d "$WORK/mxl/tones/$FLOW.mxl-flow"
start_mixer NMOS_SEED=it-tally TSL_ENABLE=true TSL_UDP_PORT="$UDP" TSL_TCP_PORT="$TCP" TSL_SCREEN=2
route 1 "$DOMAIN" "$FLOW"
wait_until 5 "input 1 running" is_state 1 running

# vox (tone 1, −20 dBFS) hard left into a stereo bus, following tally index 3.
api POST /api/v1/strips '{"id": "vox", "format": "mono", "pan": -1, "patch": [{"input": 1, "channel": 1}], "tally_index": 3, "afv": {"enabled": true, "depth_db": "-inf", "fade_in_ms": 0, "fade_out_ms": 0}}' >/dev/null
api POST /api/v1/buses '{"id": "main", "name": "Main", "format": "stereo"}' >/dev/null
api PUT /api/v1/sends/vox/main >/dev/null
api PUT /api/v1/outputs/main >/dev/null
OUT_FLOW=$(json "$WEB/api/v1/outputs/main" "d['mxl_flow_id']")
OWN=$(json "$WEB/api/v1/status" "d['mxl']['output_domain_dir']")
sleep 0.3
probe 1 1:1:0 2:1:0
pass "AFV strip without tally: closed"

tally() { json "$WEB/api/v1/tally" "$1"; }
python3 "$SEND" udp 127.0.0.1 "$UDP" 1 3 1 0 "other screen"
sleep 0.3
[[ "$(tally "d['strips']['vox']['on_air']")" == False ]] || fail "screen 1 was not ignored"
python3 "$SEND" udp 127.0.0.1 "$UDP" 2 3 1 0 "Kamera 3 Zürich"
wait_until 3 "vox on air" test "$(tally "d['strips']['vox']['afv_open']")" == True
[[ "$(tally "d['lamps']['3']['label']")" == "Kamera 3 Zürich" ]] || fail "label $(tally "d['lamps']['3']['label']")"
sleep 0.2
probe 1 1:1:1 2:1:0
pass "UDP: index 3 on air on screen 2 (UTF-16 label): vox open, sample-exact"

python3 "$SEND" tcp 127.0.0.1 "$TCP" 2 3 0 2 "Kamera 3"
wait_until 3 "vox off air" test "$(tally "d['strips']['vox']['afv_open']")" == False
[[ "$(tally "d['strips']['vox']['preview']")" == True ]] || fail "preview"
sleep 0.2
probe 1 1:1:0 2:1:0
pass "TCP (DLE/STX): index 3 on preview only: vox closed"

# Per-send AFV (Livemotion fork, D341), vox closed: a post-pan send set to
# `ignore` stays open, a pre-fader send set to `follow` closes with the strip.
api POST /api/v1/buses '{"id": "rec", "name": "Rec", "format": "stereo"}' >/dev/null
api POST /api/v1/buses '{"id": "n1", "name": "N-1", "format": "mono"}' >/dev/null
api PUT /api/v1/sends/vox/rec '{"tap": "post-pan", "afv": "ignore"}' >/dev/null
api PUT /api/v1/sends/vox/n1 '{"tap": "pre-fader", "afv": "follow"}' >/dev/null
api PUT /api/v1/outputs/rec >/dev/null
api PUT /api/v1/outputs/n1 >/dev/null
[[ "$(json "$WEB/api/v1/mix" "[s.get('afv') for s in d['sends'] if s['from'] == 'vox']")" == "[None, 'ignore', 'follow']" ]] ||
    fail "sends' afv: $(json "$WEB/api/v1/mix" "d['sends']")"
code=$(curl -s -o /dev/null -w '%{http_code}' -X PUT -H 'content-type: application/json' -d '{"afv": "follow"}' "$WEB/api/v1/sends/main/rec")
[[ "$code" == 400 ]] || fail "afv on a bus's send: HTTP $code"
MAIN_FLOW=$OUT_FLOW
REC_FLOW=$(json "$WEB/api/v1/outputs/rec" "d['mxl_flow_id']")
N1_FLOW=$(json "$WEB/api/v1/outputs/n1" "d['mxl_flow_id']")
sleep 0.3
OUT_FLOW=$REC_FLOW probe 1 1:1:1 2:1:0
OUT_FLOW=$N1_FLOW probe 1 1:1:0
OUT_FLOW=$MAIN_FLOW probe 1 1:1:0 2:1:0
pass "vox closed: its send set to ignore (post-pan) open, to follow (pre-fader) closed, the default (post-pan) closed"
python3 "$SEND" udp 127.0.0.1 "$UDP" 2 3 1 0 "Kamera 3"
wait_until 3 "vox on air" test "$(tally "d['strips']['vox']['afv_open']")" == True
sleep 0.2
OUT_FLOW=$N1_FLOW probe 1 1:1:1
OUT_FLOW=$MAIN_FLOW
pass "vox on air: the pre-fader send set to follow opens"

# The mixer's transition time (D339): in the mix document always (null while
# unset), checked, a speed for the whole way; the strip's own times are ignored.
[[ "$(json "$WEB/api/v1/mix" "'afv_transition_ms' in d and d['afv_transition_ms'] is None")" == True ]] ||
    fail "afv_transition_ms not in the mix"
[[ "$(api GET /api/v1/afv)" == '{"transition_ms":null}' ]] || fail "GET /afv: $(api GET /api/v1/afv)"
for body in '{"transition_ms": 10001}' '{"transition_ms": -5}' '{}' '{"transition_ms": 100, "x": 1}'; do
    code=$(curl -s -o /dev/null -w '%{http_code}' -X PUT -H 'content-type: application/json' -d "$body" "$WEB/api/v1/afv")
    [[ "$code" == 400 ]] || fail "PUT /afv $body: HTTP $code"
done
put_afv() { # <body>: prints the mix revision after it
    curl -fsS -D - -o /dev/null -X PUT -H 'content-type: application/json' -d "$1" "$WEB/api/v1/afv" |
        tr -d '\r' | sed -n 's/^x-mix-revision: //Ip'
}
swaps=$(curl -fsS "$WEB/metrics" | sed -n 's/^mxl_audio_mixer_plan_swaps_total \(.*\)/\1/p')
rev0=$(put_afv '{"transition_ms": null}')
rev1=$(put_afv '{"transition_ms": 1000}')
((rev1 > rev0)) || fail "PUT /afv: revision $rev0 → $rev1"
[[ "$(json "$WEB/api/v1/mix" "d['afv_transition_ms']")" == 1000 ]] || fail "transition not in the mix"
[[ "$(api GET /api/v1/afv)" == '{"transition_ms":1000}' ]] || fail "GET /afv: $(api GET /api/v1/afv)"
swaps_after=$(curl -fsS "$WEB/metrics" | sed -n 's/^mxl_audio_mixer_plan_swaps_total \(.*\)/\1/p')
[[ "$swaps" == "$swaps_after" ]] || fail "PUT /afv swapped the plan ($swaps → $swaps_after)"
# Off air with fade_out_ms 0 but a 1 s transition: still part-way open after 0.4 s.
python3 "$SEND" udp 127.0.0.1 "$UDP" 2 3 0 0 "Kamera 3"
sleep 0.4
# The strip's meter reads before AFV (D349): the fade is read on main (vox hard left).
json "$WEB/api/v1/meters" "d['main']['peak_dbfs'][0]" >/dev/null # the peak since now
sleep 0.1
mid=$(json "$WEB/api/v1/meters" "d['main']['peak_dbfs'][0]")
sleep 1.0
probe 1 1:1:0 2:1:0
python3 -c "exit(0 if -30 < $mid < -20.5 else 1)" || fail "fade out at the transition time: $mid dBFS after 0.5 s"
pass "transition time 1 s (strip's fade_out_ms 0 ignored): $mid dBFS after 0.5 s (equal power: −23 dB), closed after 1.5 s"
closed=$(json "$WEB/api/v1/meters" "d['vox']['peak_dbfs'][0]")
python3 -c "exit(0 if abs($closed + 20) < 0.1 else 1)" || fail "closed vox's meter: $closed dBFS"
pass "vox closed: its meter reads before AFV ($closed dBFS, D349)"
api PUT /api/v1/afv '{"transition_ms": null}' >/dev/null
[[ "$(api GET /api/v1/afv)" == '{"transition_ms":null}' ]] || fail "unset"
pass "transition time unset again"

# A 1 s fade in: part-way after 0.4 s, full after 1.2 s.
api PATCH /api/v1/strips/vox '{"afv": {"enabled": true, "depth_db": "-inf", "fade_in_ms": 1000, "fade_out_ms": 0}}' >/dev/null
python3 "$SEND" udp 127.0.0.1 "$UDP" 2 3 1 0 "Kamera 3"
sleep 0.4
mid=$(json "$WEB/api/v1/meters" "d['main']['peak_dbfs'][0]")
sleep 0.8
full=$(json "$WEB/api/v1/meters" "d['main']['peak_dbfs'][0]")
python3 -c "exit(0 if -27 < $mid < -21 and abs($full + 20) < 0.1 else 1)" || fail "fade in: $mid dBFS after 0.4 s, $full after 1.2 s"
pass "AFV fade in over 1 s (equal power, −24.6 dBFS at 0.4 s): $mid dBFS after 0.4 s, $full dBFS after 1.2 s"

# Off: AFV no longer touches the strip.
api PATCH /api/v1/strips/vox '{"afv": null}' >/dev/null
python3 "$SEND" udp 127.0.0.1 "$UDP" 2 3 0 0 ""
sleep 0.3
probe 1 1:1:1 2:1:0
packets=$(curl -fsS "$WEB/metrics" | sed -n 's/^mxl_audio_mixer_tally_packets_total \(.*\)/\1/p')
((packets >= 5)) || fail "tally_packets_total $packets"
pass "AFV removed: vox follows its fader only; $packets packets counted"

# ---- IS-07 (Livemotion fork) ----------------------------------------------------
FAKE=${IS07_FAKE_SOURCE:-$(command -v is07-fake-source || true)}
IS07PROBE=${IS07_PROBE:-$(command -v is07-probe || true)}
if [[ -z "$FAKE" || -z "$IS07PROBE" ]]; then
    [[ -n "${CI:-}" ]] && fail "is07-kit is not installed (cargo install --git https://github.com/livemotionch/mxl-nmos --tag v0.2.0-lm.1 is07-kit)"
    log "SKIP: IS-07 part (is07-kit not installed)"
else
    FAKE_PORT=${IS07_TEST_PORT:-8925}
    api PATCH /api/v1/strips/vox '{"afv": {"enabled": true, "depth_db": "-inf", "fade_in_ms": 0, "fade_out_ms": 0}}' >/dev/null
    python3 "$SEND" udp 127.0.0.1 "$UDP" 2 3 1 0 "Kamera 3"
    wait_until 3 "vox open by TSL" test "$(tally "d['strips']['vox']['afv_open']")" == True
    [[ "$(tally "d['strips']['vox']['tally_state']['path']")" == tsl ]] || fail "path before IS-07"

    "$FAKE" --port "$FAKE_PORT" --host "$HOST_IP" "Cam 1 Program" "Cam 1 Preview" \
        >"$WORK/fake.json" 2>>"$IT_OUT/tally-fake-source.log" &
    FAKE_PID=$!
    PIDS+=("$FAKE_PID")
    wait_until 10 "is07-fake-source" http_ok "http://127.0.0.1:$FAKE_PORT/fake/sources"
    sender() { python3 -c "import json,sys; print([j['sender_id'] for j in map(json.loads, open('$WORK/fake.json')) if j['name'] == sys.argv[1]][0])" "$1"; }
    tally_receiver() { json "$NMOS/x-nmos/node/v1.3/receivers" "[r['id'] for r in d if r['description'] == 'MXL audio input 1 Tally $1'][0]"; }
    PGM_RX=$(tally_receiver Program)
    PVW_RX=$(tally_receiver Preview)
    [[ "$(json "$NMOS/x-nmos/node/v1.3/receivers/$PGM_RX" "d['label']")" == "Input 1 Tally Program" ]] || fail "label"
    "$IS07PROBE" connect "$NMOS/x-nmos/connection/v1.2/single/receivers/$PGM_RX" \
        "http://127.0.0.1:$FAKE_PORT/x-nmos/connection/v1.2/single/senders/$(sender "Cam 1 Program")" >/dev/null
    "$IS07PROBE" connect "$NMOS/x-nmos/connection/v1.2/single/receivers/$PVW_RX" \
        "http://127.0.0.1:$FAKE_PORT/x-nmos/connection/v1.2/single/senders/$(sender "Cam 1 Preview")" >/dev/null
    wait_until 5 "IS-07 path" test "$(tally "d['strips']['vox']['tally_state']['path']")" == is07
    wait_until 3 "vox closed (TSL ignored)" test "$(tally "d['strips']['vox']['afv_open']")" == False
    [[ "$(tally "d['inputs']['1']['tally_state']['link']")" == ok ]] || fail "link $(tally "d['inputs']['1']")"
    sleep 0.2
    probe 1 1:1:0 2:1:0
    pass "IS-07 activated over IS-05: Program off, vox closed although TSL index 3 is on air"

    set_fake() { curl -fsS -X PUT -H 'content-type: application/json' -d "{\"value\": $2}" "http://127.0.0.1:$FAKE_PORT/fake/sources/${1// /%20}" >/dev/null; }
    set_fake "Cam 1 Preview" true
    wait_until 3 "preview" test "$(tally "d['strips']['vox']['tally_state']['preview']")" == True
    set_fake "Cam 1 Program" true
    wait_until 3 "vox open by IS-07" test "$(tally "d['strips']['vox']['afv_open']")" == True
    [[ "$(tally "d['strips']['vox']['on_air']")" == True ]] || fail "on_air"
    sleep 0.2
    probe 1 1:1:1 2:1:0
    count=$(curl -fsS "$WEB/metrics" | sed -n 's/^mxl_audio_mixer_tally_latency_seconds_count \(.*\)/\1/p')
    ((count >= 2)) || fail "tally_latency_seconds_count $count"
    pass "IS-07 Program on: vox open, sample-exact; Preview shown; $count latencies"

    kill -TERM "$FAKE_PID"
    wait "$FAKE_PID" 2>/dev/null || true
    wait_until 15 "link lost" test "$(tally "d['strips']['vox']['tally_state']['link']")" == lost
    [[ "$(tally "d['strips']['vox']['afv_open']")" == True ]] || fail "AFV did not hold"
    probe 1 1:1:1 2:1:0
    pass "IS-07 source gone: link lost, vox holds open (D58)"

    "$IS07PROBE" disconnect "$NMOS/x-nmos/connection/v1.2/single/receivers/$PGM_RX" >/dev/null
    "$IS07PROBE" disconnect "$NMOS/x-nmos/connection/v1.2/single/receivers/$PVW_RX" >/dev/null
    wait_until 3 "back to TSL" test "$(tally "d['strips']['vox']['tally_state']['path']")" == tsl
    [[ "$(tally "d['inputs']")" == "{}" ]] || fail "inputs $(tally "d['inputs']")"
    pass "IS-07 deactivated: vox follows TSL index 3 again"
fi

rc=0
stop_mixer || rc=$?
[[ $rc == 143 ]] || fail "exit code $rc"
pass tally
