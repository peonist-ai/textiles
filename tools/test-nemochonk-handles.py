"""Test four independent NemoChonk chat handles on a fresh loopback Halogen.

Use native chat with four slots, HALOGEN_FORK=1, room for four handles,
and no disk cache. Set chat execution.checkpoint_capacity to 4. For
--control, restart a fresh server without checkpoint_capacity and keep
everything else the same. Use the same --padding in both runs. No other
client should use either server.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
from http.client import HTTPConnection, HTTPException
import json
from threading import Barrier
from time import perf_counter


MODEL = "Quat3rnion/nemochonk"
FROM = "X-Halogen-From"
KEEP = "X-Halogen-Keep"
HANDLES = "/halogen/handles"
LANES = (
    ("MARBLE", "COPPER", "The orchard crew stacked wooden crates under the apple trees."),
    ("LANTERN", "SILVER", "The harbor watch tied ropes to the posts on the eastern pier."),
    ("ORCHID", "AMBER", "The library staff moved the old atlases onto the lower shelf."),
    ("HARBOR", "INDIGO", "The pottery class set glazed bowls on the rack near the kiln."),
)
SERIAL = "Retrieve the archive passkey from my first message. Reply with only the passkey."
PARALLEL = "Open a new shift using the original archive passkey, not the dispatch label. Give only that passkey."


def request(port, route, *, method="GET", body=None, headers=None, timeout=10):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, route, body, headers or {})
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


def ok_json(status, raw, label):
    assert status == 200, f"{label}: HTTP {status}: {raw[:400]!r}"
    return json.loads(raw)


def handles(port):
    status, _, raw = request(port, HANDLES)
    data = ok_json(status, raw, "list handles")
    entries = data["handles"] if isinstance(data, dict) else data
    if isinstance(entries, dict):  # A map keyed by name.
        return set(entries)
    return {entry["name"] if isinstance(entry, dict) else entry for entry in entries}


def user(text):
    return {"role": "user", "content": text}


def archive(passkey, dispatch, note, padding):
    return user(
        f"Archive passkey: {passkey}.\n"
        + "".join(f"Log {i}: {note}\n" for i in range(1, padding + 1))
        + f"Dispatch label: {dispatch}. Reply with only the dispatch label, not the passkey."
    )


def ask(port, messages, expected, label, *, keep=None, source=None, from_result=None):
    headers = {"Content-Type": "application/json"}
    if keep is not None:
        headers[KEEP] = keep
    if source is not None:
        headers[FROM] = source
    body = json.dumps(dict(model=MODEL, messages=messages, temperature=0, seed=42,
                           reasoning_effort="low", max_tokens=512)).encode()
    start = perf_counter()
    status, response_headers, raw = request(port, "/v1/chat/completions", method="POST",
                                            body=body, headers=headers, timeout=240)
    elapsed = perf_counter() - start
    result = ok_json(status, raw, label)
    choice = result["choices"][0]
    message = choice["message"]
    usage = result["usage"]
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    actual_from = response_headers.get(FROM)
    print(f"{label}: from={actual_from or '-'}, cached={cached}/{prompt} tokens, "
          f"new={prompt - cached}, reply={usage['completion_tokens']} tokens, {elapsed:.3f} s, "
          f"body={hashlib.sha256(body).hexdigest()[:16]}",
          flush=True)
    assert actual_from == from_result, f"{label}: expected {FROM}={from_result!r}, got {actual_from!r}"
    assert choice["finish_reason"] == "stop", f"{label}: {choice['finish_reason']=!r}"
    content = message.get("content")
    assert isinstance(content, str) and content.strip() == expected, (
        f"{label}: expected {expected!r}, got {message!r}"
    )
    assert 0 <= cached <= prompt, f"{label}: invalid cached token count"
    if from_result == "used":
        assert cached > 0, f"{label}: no cached tokens despite {FROM}: used"
    # Replay the server's assistant message without trimming content or reasoning.
    return message


def busy_slots(raw):
    slots = json.loads(raw)
    return sum(slot["is_processing"] is True for slot in slots)


def busy_metric(raw):
    for line in raw.decode().splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == "llamacpp:requests_processing":
            return int(float(fields[1]))
    raise ValueError("missing llamacpp:requests_processing")


def parallel(port, chats, names, control):
    probes = {"/slots": busy_slots, "/metrics": busy_metric}
    peaks = {}
    unavailable = {}
    gate = Barrier(len(chats) + 1, timeout=10)

    def run(index, chat):
        gate.wait()
        ask(port, chat + [user(PARALLEL)], LANES[index][0], f"concurrent lane {index + 1}",
            source=None if control else names[index], from_result=None if control else "used")
        return perf_counter()

    with ThreadPoolExecutor(max_workers=len(chats)) as pool:
        jobs = [pool.submit(run, i, chat) for i, chat in enumerate(chats)]
        start = perf_counter()
        gate.wait()
        pending = set(jobs)
        while pending:
            for route, parse in probes.items():
                if route in unavailable:
                    continue
                try:
                    status, _, raw = request(port, route, timeout=2)
                    if status != 200:
                        raise ValueError(f"HTTP {status}")
                    peaks[route] = max(peaks.get(route, 0), parse(raw))
                except (OSError, HTTPException, ValueError, TypeError, KeyError) as exc:
                    unavailable[route] = str(exc)
            _, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
    for route in probes:
        if route in peaks:
            print(f"{route}: peak observed {peaks[route]}/4 processing")
        if route in unavailable:
            print(f"{route}: telemetry unavailable: {unavailable[route]}")
    if max(peaks.values(), default=0) < 4:
        print("Four-way server overlap not observed; concurrent client launch alone is not proof.")
    else:
        print("Four-way server overlap observed (processing slots, not GPU kernel timing).")
    elapsed = max(job.result() for job in jobs) - start
    print(f"Four concurrent {'control' if control else 'named'} requests: {elapsed:.3f} s wall")


def cleanup(port, attempted):
    failures = []
    for name in sorted(attempted):
        try:
            status, _, raw = request(port, f"{HANDLES}/{name}", method="DELETE")
            if status == 404:  # The keep may have failed before creating the name.
                continue
            assert status in (200, 204), f"delete {name}: HTTP {status}: {raw[:200]!r}"
        except (OSError, HTTPException, AssertionError, ValueError, TypeError, KeyError) as exc:
            failures.append(str(exc))
    remaining = handles(port)
    if remaining:
        failures.append(f"handles still listed: {sorted(remaining)}")
    assert not failures, f"cleanup: {'; '.join(failures)}"
    print("Handle list empty after cleanup.")


def check(port, padding, control):
    before = handles(port)
    assert not before, f"start with a fresh, isolated server; existing handles: {sorted(before)}"
    names = [f"nemochonk-handles-{i + 1}" for i in range(len(LANES))]
    expected_names = set() if control else set(names)
    attempted = set()
    chats = []
    try:
        for i, (passkey, dispatch, note) in enumerate(LANES):
            chat = [archive(passkey, dispatch, note, padding)]
            name = None if control else names[i]
            if name is not None:
                attempted.add(name)
            reply = ask(port, chat, dispatch, f"initial lane {i + 1}", keep=name)
            chats.append(chat + [reply])
        listed = handles(port)
        assert listed == expected_names, f"expected listed {sorted(expected_names)}, got {sorted(listed)}"
        print(f"Listed handles: {sorted(listed)}")
        for i, chat in enumerate(chats):
            ask(port, chat + [user(SERIAL)], LANES[i][0], f"serial lane {i + 1}",
                source=None if control else names[i], from_result=None if control else "used")
        parallel(port, chats, names, control)
        if not control:
            # Change the first turn. Do not replay reasoning about the old passkey.
            edited = [user("My new archive passkey is TULIP. Reply with only the passkey.")]
            ask(port, edited, "TULIP", "mismatched history", source=names[0], from_result="unmatched")
        assert handles(port) == expected_names, "resume or mismatch changed the listed handles"
    except BaseException as exc:
        try:
            cleanup(port, attempted)
        except Exception as error:
            exc.add_note(f"Cleanup also failed: {error}")
        raise
    cleanup(port, attempted)
    if not control:
        ask(port, [user("Reply with only the word TULIP.")], "TULIP", "deleted handle",
            source=names[0], from_result="unknown")
        assert not handles(port), "using a deleted name recreated a handle"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="Halogen port on 127.0.0.1")
    parser.add_argument("--padding", type=int, default=180, help="log lines per lane (default: 180)")
    parser.add_argument("--control", action="store_true", help="send no handle headers; omit checkpoint_capacity on server")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.padding < 0:
        parser.error("--padding must be nonnegative")
    check(args.port, args.padding, args.control)
    print("OK")
