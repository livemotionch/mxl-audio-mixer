#!/usr/bin/env python3
"""An update without interruption, end to end (src/handover.rs).

Mixer A mixes a ramp (`mxl-mixer-tone --ramp`: every sample says the index
it was written at) into the published bus `main` and a looping player clip
(a ramp of its own: every sample says its position in the clip) into the
published bus `fx`. Mixer B starts as a standby on the same output domain,
seed and state directory (as the orchestrator starts the new version), takes
over A's state and A's flows at a block, and A stops. Before: a standby
alone starts active; a standby next to a mixer that writes no output flow
is a standby (the presence lock). `mxl-mixer-probe
--dump` reads both outputs over the whole handover; every sample is checked:

- `main` carries the ramp at one constant index shift, exactly (what one
  mixer writes): no sample missing (a range nobody wrote holds older ring
  samples, at another shift), none written twice with other content, no
  failed read;
- `fx` plays the clip on, one position per sample, across the handover
  (looping at the out point): the standby's player is where A's is.

    MIXER_BIN=target/release/mxl-audio-mixer TONE_BIN=… PROBE_BIN=… \\
        LD_LIBRARY_PATH=/opt/mxl/lib python3 tests/integration/handover.py [/tmp/mixer-handover]

`MIXER_BIN_A` is the running mixer's binary (default `MIXER_BIN`): an older
version hands over to this one. Both get TSL settings (`TSL_*`); this version
has no TSL (1.7.3-lm.11) and ignores them. When A has TSL (1.7.3-lm.10 or
older), its show gets a strip with a TSL tally index (lit over UDP, so the
snapshot carries TSL lamps) and a logic graph with `tally` and `tsl-out`
blocks: B loads it without warnings, without them and with the rest.

Exit status 0 when every check passes. The flows go below the given
directory (default /tmp/mixer-handover; a small /dev/shm is too small).
"""
import json, math, os, shutil, signal, socket, struct, subprocess, sys, time, urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MIXER = os.environ.get("MIXER_BIN", f"{ROOT_DIR}/target/release/mxl-audio-mixer")
MIXER_A = os.environ.get("MIXER_BIN_A", MIXER)
TONE = os.environ.get("TONE_BIN", f"{ROOT_DIR}/target/release/mxl-mixer-tone")
PROBE = os.environ.get("PROBE_BIN", f"{ROOT_DIR}/target/release/mxl-mixer-probe")
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mixer-handover"
# web, NMOS, MediaMTX RTSP, WHEP, ICE: B has ports of its own (as the orchestrator gives it).
PORTS = {"a": (18291, 13451, 18954, 18599, 18199), "b": (18292, 13453, 18955, 18600, 18200)}
FLOW = "66666666-6666-4666-8666-666666666601"
DOMAIN = "77777777-7777-4777-8777-777777777701"
CLIP_LEN = 48_000  # 1 s, looping: position k carries k / 65536
PROBE_S = 14
TSL_UDP, TSL_TCP = 18910, 18911
procs, failures = [], []


def call(method, url, body=None, ok=(200,), raw=None, ctype="application/json"):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(url, data, {"content-type": ctype}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read()
            return r.status, (json.loads(text) if text[:1] in (b"{", b"[") else text.decode())
    except urllib.error.HTTPError as e:
        text = e.read().decode()
        if e.code in ok:
            return e.code, json.loads(text) if text[:1] == "{" else text
        raise RuntimeError(f"{method} {url}: {e.code} {text}")


def api(m, path):
    return f"http://127.0.0.1:{PORTS[m][0]}/api/v1{path}"


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""), flush=True)
    if not ok:
        failures.append(name)


def wait(what, f, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        try:
            v = f()
            if v:
                return v
        except Exception:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {what}")


def host_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    finally:
        s.close()


def tsl_packet(index, lh, label):
    """A TSL UMD 5.0 packet: one display message, `lh` the left lamp."""
    text = label.encode()
    body = struct.pack("<BBH", 0, 0, 0) + struct.pack("<HHH", index, lh << 4 | 3 << 6, len(text)) + text
    return struct.pack("<H", len(body)) + body


def mixer(name, env, extra=None):
    web, nmos, rtsp, whep, ice = PORTS[name]
    e = dict(env)
    e.update({"WEB_PORT": str(web), "NMOS_PORT": str(nmos), "MEDIAMTX_RTSP_PORT": str(rtsp),
              "MEDIAMTX_WHEP_PORT": str(whep), "MEDIAMTX_ICE_UDP_PORT": str(ice)})
    e.update(extra or {})
    binary = MIXER_A if name == "a" else MIXER
    p = subprocess.Popen([binary], env=e, stderr=subprocess.STDOUT, stdout=open(f"{ROOT}/{name}.log", "a"))
    procs.append(p)
    wait(f"mixer {name}", lambda: call("GET", f"http://127.0.0.1:{web}/livez")[0] == 200, 60)
    return p


def stop(p, timeout=20):
    p.send_signal(signal.SIGTERM)
    p.wait(timeout)
    procs.remove(p)


def wav_ramp(n):
    """A mono float32 WAV at 48 kHz whose sample k is k / 65536."""
    data = struct.pack(f"<{n}f", *[k / 65536 for k in range(n)])
    fmt = struct.pack("<HHIIHH", 3, 1, 48000, 48000 * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def misses(m):
    """The mixer's missed DSP deadlines (each skipped block gets silence)."""
    text = call("GET", f"http://127.0.0.1:{PORTS[m][0]}/metrics")[1]
    for line in text.splitlines():
        if line.startswith("mxl_audio_mixer_dsp_deadline_misses_total "):
            return int(float(line.split()[1]))
    return 0


def dump(path):
    out = []
    for line in open(path):
        i, v = line.split()
        # The probe prints each f32 in its shortest form: back to that f32.
        v = float(v)
        out.append((int(i), v if math.isnan(v) else struct.unpack("<f", struct.pack("<f", v))[0]))
    return out


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(f"{ROOT}/state")
    tone = subprocess.Popen([TONE, "--domain", f"{ROOT}/tones", "--flow", FLOW, "--domain-id", DOMAIN,
                             "--channels", "2", "--ramp"], stdout=open(f"{ROOT}/tone.log", "w"),
                            stderr=subprocess.STDOUT)
    procs.append(tone)
    wait("tone flow", lambda: os.path.isdir(f"{ROOT}/tones/{FLOW}.mxl-flow"))
    env = dict(os.environ)
    for k in ["NMOS_REGISTRY_ADDRESS", "NMOS_REGISTRY_PORT", "PREVIEW_PUBLISH_URL", "LM_HANDOVER",
              "MEDIAMTX_API_URL"]:
        env.pop(k, None)
    env.update({
        "HOST_ID": "ho", "NMOS_HOST_ADDRESS": host_ip(), "MXL_DOMAIN_SCAN_PATH": ROOT,
        "MXL_OUTPUT_DOMAIN_DIR": f"{ROOT}/mixer", "MIXER_STATE_DIR": f"{ROOT}/state",
        "MIXER_INPUT_FLOWS": "2", "NMOS_SEED": "handover-audio", "LOG_LEVEL": "info",
        "MXL_CLEANUP_ON_EXIT": "true",
        # TSL of an older version's instance: only an A with TSL uses them.
        "TSL_ENABLE": "true", "TSL_UDP_PORT": str(TSL_UDP), "TSL_TCP_PORT": str(TSL_TCP),
        "TSL_SCREEN": "-1", "TSL_MAP": "3:3", "TSL_OUT_TARGET": "127.0.0.1:18912", "TSL_OUT_SCREEN": "0",
    })

    # A standby with no other mixer on its flows starts active.
    lonely = mixer("b", env, {"LM_HANDOVER": "standby"})
    phase = call("GET", api("b", "/handover"))[1]["phase"]
    check("a standby without another mixer starts active", phase in ("active", "activating"), phase)
    stop(lonely)
    shutil.rmtree(f"{ROOT}/state")
    shutil.rmtree(f"{ROOT}/mixer", ignore_errors=True)
    os.makedirs(f"{ROOT}/state")

    # A standby next to a running mixer that writes no output flow is a
    # standby all the same: it sees it by the presence lock (mxl-handover 0.3).
    quiet = mixer("a", env)
    written = [f for f in os.listdir(f"{ROOT}/mixer") if f.endswith(".mxl-flow")] \
        if os.path.isdir(f"{ROOT}/mixer") else []
    check("the running mixer writes no output flow", not written, written)
    check("it holds the presence lock file", os.path.exists(f"{ROOT}/state/.mxl-handover.lock"))
    standby = mixer("b", env, {"LM_HANDOVER": "standby"})
    st = call("GET", api("b", "/handover"))[1]
    check("a standby next to a mixer without output flows is a standby",
          st["phase"] == "standby" and not st["registered"], st)
    stop(standby)
    stop(quiet)
    shutil.rmtree(f"{ROOT}/state")
    shutil.rmtree(f"{ROOT}/mixer", ignore_errors=True)
    os.makedirs(f"{ROOT}/state")

    a = mixer("a", env)
    node = f"http://127.0.0.1:{PORTS['a'][1]}"
    receiver = wait("receivers", lambda: [r for r in call("GET", f"{node}/x-nmos/node/v1.3/receivers")[1]
                                          if r["label"] == "Input 1"])[0]
    call("PATCH", f"{node}/x-nmos/connection/v1.2/single/receivers/{receiver['id']}/staged", {
        "master_enable": True, "activation": {"mode": "activate_immediate"},
        "transport_params": [{"mxl_domain_id": DOMAIN, "mxl_flow_id": FLOW}]})
    # A fixed input delay: an automatic change would move the outputs' index
    # (a fade) by itself, handover or not.
    call("PATCH", api("a", "/inputs/1"), {"extra_delay": 5})
    wait("input 1 running", lambda: call("GET", api("a", "/inputs/1"))[1]["state"] == "running")
    call("POST", api("a", "/strips"), {"id": "music", "format": "stereo",
                                       "patch": [{"input": 1, "channel": 1}, {"input": 1, "channel": 2}]})
    call("POST", api("a", "/buses"), {"id": "main", "format": "stereo"})
    call("PUT", api("a", "/sends/music/main"))
    call("PUT", api("a", "/outputs/main"))
    clip = call("POST", api("a", "/pool/clips?name=ramp.wav"), raw=wav_ramp(CLIP_LEN), ctype="audio/wav")[1]
    clip_id = clip["id"]
    call("POST", api("a", "/strips"), {"id": "jingle", "format": "stereo",
                                       "patch": [{"player": "pl-1", "channel": 1}, {"player": "pl-1", "channel": 2}]})
    call("POST", api("a", "/buses"), {"id": "fx", "format": "stereo"})
    call("PUT", api("a", "/sends/jingle/fx"))
    call("PUT", api("a", "/outputs/fx"))
    call("POST", api("a", "/players/pl-1/load"), {"clip": clip_id})
    call("POST", api("a", "/players/pl-1/loop"), {"on": True})
    call("POST", api("a", "/players/pl-1/play"), {})
    call("POST", api("a", "/players/pl-2/load"), {"clip": clip_id})
    call("POST", api("a", "/players/pl-2/loop"), {"on": True})
    call("POST", api("a", "/players/pl-2/play"), {})
    flows = {o: call("GET", api("a", f"/outputs/{o}"))[1]["mxl_flow_id"] for o in ("main", "fx")}
    # An A with TSL: a strip following TSL index 3 (lit), logic with TSL blocks.
    code, _ = call("POST", api("a", "/strips"), {
        "id": "cam", "format": "mono", "patch": [{"input": 1, "channel": 1}], "tally_index": 3,
        "afv": {"enabled": True, "depth_db": "-inf", "fade_in_ms": 0, "fade_out_ms": 0}}, ok=(400,))
    old_tsl = code in (200, 201)
    print(f"     A {call('GET', api('a', '/status'))[1].get('version')}: "
          f"{'with TSL' if old_tsl else 'without TSL'}", flush=True)
    if old_tsl:
        call("POST", api("a", "/logic"), {
            "id": "tsl", "name": "TSL", "blocks": [
                {"id": "t", "type": "tally", "index": 3},
                {"id": "m", "type": "set-mute", "signal": "cam"},
                {"id": "b", "type": "button"},
                {"id": "o", "type": "tsl-out", "index": 7},
                {"id": "n", "type": "not"},
            ], "wires": [
                {"from_block": "t", "from_port": "out", "to_block": "n", "to_port": "in"},
                {"from_block": "n", "from_port": "out", "to_block": "m", "to_port": "in"},
                {"from_block": "b", "from_port": "out", "to_block": "o", "to_port": "left"},
            ]})
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.sendto(tsl_packet(3, 1, "Cam 3"), ("127.0.0.1", TSL_UDP))
        udp.close()
        wait("A's TSL lamp 3", lambda: call("GET", api("a", "/tally"))[1]["lamps"]["3"]["lh"] == 1, 5)
    time.sleep(1.5)

    b = mixer("b", env, {"LM_HANDOVER": "standby"})
    st = call("GET", api("b", "/handover"))[1]
    check("B is a standby", st["phase"] == "standby", st["phase"])
    check("B does not register in NMOS", not st["registered"])
    code, _ = call("PATCH", api("b", "/strips/music"), {"mute": True}, ok=(503,))
    check("a standby refuses control", code == 503, code)
    st_a = call("GET", api("a", "/handover"))[1]
    check("A is active, its grain the block (48000/96 a second)",
          st_a["phase"] == "active" and st_a["grain_rate"] == {"numerator": 48000, "denominator": 96}, st_a)

    # B's start (its plan, its pool) took CPU from A: settled first.
    time.sleep(2)
    missed = {"a": misses("a"), "b": misses("b")}
    # Every output sample from now on, over the whole handover.
    probes = {o: subprocess.Popen([PROBE, "--domain", f"{ROOT}/mixer", "--flow", f, "--seconds", str(PROBE_S),
                                   "--behind-ms", "100", "--dump", f"{ROOT}/{o}.dump"],
                                  stdout=subprocess.PIPE, text=True) for o, f in flows.items()}
    procs.extend(probes.values())
    time.sleep(2)

    # Something moving: no freeze until it ended (a player's fade).
    call("POST", api("a", "/players/pl-2/fade"), {"ms": 1500})
    code, body = call("POST", api("a", "/handover/freeze"), {}, ok=(409,))
    check("no freeze while a player fades", code == 409 and body.get("code") == "busy", body)
    wait("the fade to end", lambda: not call("GET", api("a", "/handover"))[1]["busy"])

    t0 = time.time()
    snap = call("POST", api("a", "/handover/freeze"), {"timeout_ms": 20000})[1]
    code, _ = call("PATCH", api("a", "/strips/music"), {"mute": True}, ok=(503,))
    check("a frozen mixer refuses control", code == 503, code)
    live = snap["snapshot"]["live"]
    check("the snapshot has the playing player",
          live["players"][0]["state"] == "playing" and live["players"][0]["clip"] == clip_id, live["players"][:1])
    if old_tsl:
        show = snap["snapshot"]["show"]
        check("A's snapshot carries TSL: lamps, a tally index, TSL blocks, TSL settings",
              "3" in live.get("tsl", {})
              and any(s.get("tally_index") == 3 for s in show["mix"]["strips"])
              and {b["type"] for b in show["mix"]["logic"][0]["blocks"]} >= {"tally", "tsl-out"}
              and show["settings"].get("TSL_ENABLE") == "true",
              live.get("tsl"))
    loaded = call("POST", api("b", "/handover/load"), snap["snapshot"])[1]
    check("state loaded without warnings", loaded["warnings"] == [], loaded["warnings"])
    wait("B ready", lambda: call("GET", api("b", "/handover"))[1]["ready"], 30)
    st = call("GET", api("a", "/handover"))[1]
    rate = st["grain_rate"]
    at = st["index"] + math.ceil(rate["numerator"] / rate["denominator"])
    call("POST", api("a", "/handover/release"), {"at": at})
    call("POST", api("b", "/handover/activate"), {"at": at})
    wait("B writes", lambda: call("GET", api("b", "/handover"))[1]["last_written"] >= at)
    st_a = call("GET", api("a", "/handover"))[1]
    check("A released at the block", st_a["phase"] == "released" and st_a["last_written"] == at - 1, st_a)
    missed["a"] = misses("a") - missed["a"]
    stop(a)
    call("POST", api("b", "/handover/register"), {})
    took = time.time() - t0
    st_b = call("GET", api("b", "/handover"))[1]
    check("B is active and registered", st_b["phase"] == "active" and st_b["registered"], st_b)
    check("the output domain and the flows stayed",
          all(os.path.isdir(f"{ROOT}/mixer/{f}.mxl-flow") for f in flows.values()))
    print(f"     handover at block {at}, {took:.2f} s from freeze to register", flush=True)

    mix = call("GET", api("b", "/mix"))[1]
    check("B has A's show", {s["id"] for s in mix["strips"]} >= {"music", "jingle"})
    if old_tsl:
        g = mix["logic"][0]
        check("B has A's show without TSL: no tally index, the TSL blocks and their wires gone, the rest kept",
              all("tally_index" not in s for s in mix["strips"])
              and [b["id"] for b in g["blocks"]] == ["m", "b", "n"]
              and [(w["from_block"], w["to_block"]) for w in g["wires"]] == [("n", "m")],
              (g["blocks"], g["wires"]))
        cam = call("GET", api("b", "/strips/cam"))[1]
        check("B: the strip keeps its AFV, without a tally", cam["afv"]["enabled"] and "tally_index" not in cam, cam)
        tally = call("GET", api("b", "/tally"))[1]
        check("B: no TSL in its tally status", "lamps" not in tally and "packets" not in tally, sorted(tally))
        b_log = open(f"{ROOT}/b.log").read()
        tsl_warnings = [l for l in b_log.splitlines()
                        if "tsl" in l.lower() and ("warn" in l.lower() or "error" in l.lower())]
        check("B ignored A's TSL settings and show without warnings", not tsl_warnings, tsl_warnings[:3])
    p1 = call("GET", api("b", "/players/pl-1"))[1]
    check("B's player 1 plays the clip", p1["state"] == "playing" and p1["clip"] == clip_id, p1)

    outs = {}
    for o, p in probes.items():
        out, _ = p.communicate(timeout=PROBE_S + 30)
        procs.remove(p)
        outs[o] = json.loads(out)
    missed["b"] = misses("b") - missed["b"]
    # A missed deadline is silence for the blocks skipped (as without a
    # handover); it is no handover fault but is counted here.
    allowed = 96 * (missed["a"] + missed["b"])
    print(f"     missed DSP deadlines while probing: A {missed['a']}, B {missed['b']} "
          f"({allowed} samples of silence allowed)", flush=True)
    b_block = 96
    for o in ("main", "fx"):
        boundary = at * b_block - live["offsets"][o]
        rows = dump(f"{ROOT}/{o}.dump")
        idx = [i for i, _ in rows]
        check(f"{o}: samples across the handover", idx and idx[0] < boundary - 48_000 and idx[-1] > boundary + 48_000,
              f"{idx[:1]}..{idx[-1:]}, the handover at sample {boundary}")
        nan = [i for i, v in rows if math.isnan(v)]
        check(f"{o}: no failed read", not nan and outs[o]["failed_reads"] == 0,
              f"{outs[o]['failed_reads']} failed reads, first NaN at {nan[:1]}")
        gaps = [(p, n) for p, n in zip(idx, idx[1:]) if n != p + 1]
        check(f"{o}: every index read once", not gaps, gaps[:3])
        if o == "main":
            # Sample j carries ramp((j − shift) mod 65536) = that / 131072.
            vals = [(i, v) for i, v in rows if not math.isnan(v)]
            k0 = round(vals[len(vals) // 2][1] * 131072)
            shift = (vals[len(vals) // 2][0] - k0) % 65536
            bad = [(i, v) for i, v in vals if v != ((i - shift) % 65536) / 131072]
            silent = all(v == 0.0 for _, v in bad)
            near = [b for b in bad if abs(b[0] - boundary) <= 48_000]
            check(f"main: the {sum(abs(i - boundary) <= 48_000 for i, _ in vals)} samples within 1 s of the handover "
                  f"are the ramp at one shift ({shift} samples), exactly", not near, f"{len(near)} differ, {near[:3]}")
            check(f"main: {len(vals)} samples are the ramp, exactly, but for missed deadlines' silence",
                  len(bad) <= allowed and silent, f"{len(bad)} differ (all silence: {silent}), first {bad[:3]}")
            near = [(i, v) for i, v in vals if abs(i - boundary) <= 4800]
            check("main: the 9600 samples around the handover are there", len(near) == 9601, len(near))
        else:
            vals = [(i, round(v * 65536), v) for i, v in rows if not math.isnan(v)]
            bad = [(i, k, v) for i, k, v in vals if abs(v - k / 65536) > 1e-7 or not 0 <= k < CLIP_LEN]
            jumps = [(i0, k0, k1) for (i0, k0, _), (_, k1, _) in zip(vals, vals[1:])
                     if k1 != k0 + 1 and not (k0 == CLIP_LEN - 1 and k1 == 0)]
            near = [j for j in jumps if abs(j[0] - boundary) <= 48_000]
            check("fx: within 1 s of the handover the clip plays on, one position per sample", not bad and not near,
                  f"{len(bad)} not the clip {bad[:3]}, jumps {near[:3]}")
            # A missed deadline's silence (0, the clip's position 0 too)
            # shows as a jump to 0 and one back.
            check(f"fx: {len(vals)} samples play the clip on (loops included), but for missed deadlines",
                  not bad and len(jumps) <= allowed + missed["a"] + missed["b"], f"{len(jumps)} jumps, {jumps[:3]}")
        print(f"     {o}: {len(rows)} samples read from {idx[0]} to {idx[-1]}, handover at {boundary}", flush=True)

    code, _ = call("PATCH", api("b", "/strips/music"), {"mute": True})
    check("B takes control", code == 200)
    log = open(f"{ROOT}/a.log").read()
    check("A left the state and the flows to B", "leaving the state, the flows" in log)
    status = call("GET", api("b", "/status"))[1]
    check("B started with TSL_* set (ignored)", status.get("version") is not None, status.get("version"))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        failures.append(str(e))
        print(f"FAIL {e}", flush=True)
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(15)
            except Exception:
                p.kill()
    print(f"{len(failures)} failure(s)")
    sys.exit(1 if failures else 0)
