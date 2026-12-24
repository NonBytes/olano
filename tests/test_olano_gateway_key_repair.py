"""A refused gateway key: repaired for every live model, and the call answers.

What these tests exist for. On 2026-12-24 the public demo's key stopped being
accepted by the model gateway. The runtime noticed, obtained a working key and
gave it to exactly one model, the one whose call had just been refused, and it
allowed one such repair a minute for the whole process. The box has one model
object per agent, so after a single key change each of its three agents failed
a first message before it worked again: six failures in three minutes, every
one a reply telling the visitor to send the message again.

Four properties, then. A repair reaches every live model. Only re-enrollment
(which rotates the key) is spaced out, never the handing over of a key the box
already holds. The call that was refused is sent again once the key has
changed. And a key the control plane issued a moment ago is given the moment it
needs: it is minted with a zero budget and armed just after, so the gateway
refuses it as a spent balance at first, which a run against a real proxy showed
and a stand-in that simply accepted the new key had hidden. Together: a key
change costs no failed message at all.

The two end-to-end tests run real clients (the gateway's ``ChatOpenAI``
subclass, the openai SDK, httpx and its response hooks, the repair thread)
against a local stand-in for the gateway that answers ``401`` to every key but
one. Only the control plane's enrollment endpoint is faked.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from olano.deployment import gateway_key as gk
from olano.models import olano_gateway as og


class _Client:
    def __init__(self, key: str) -> None:
        self.api_key = key


class _Model:
    """The two attributes of a gateway model that a key swap touches."""

    def __init__(self, key: str) -> None:
        self.root_client = _Client(key)
        self.root_async_client = _Client(key)

    @property
    def key(self) -> str:
        assert self.root_client.api_key == self.root_async_client.api_key
        return self.root_client.api_key


def _live(*keys: str) -> list[_Model]:
    models = [_Model(key) for key in keys]
    for model in models:
        og._remember_model(model)
    return models


def _must_not_enroll() -> str:  # pragma: no cover - the assertion
    raise AssertionError("must not re-enroll: that rotates the key")


# ── the repair reaches every live model ──────────────────────────────────────


def test_a_re_enrolled_key_reaches_every_live_model(monkeypatch) -> None:
    """THE FAILURE THIS FIXES: the minted key went only to the model whose call
    was refused, so every other agent on the box was left holding a key the
    control plane had just revoked."""
    monkeypatch.setattr(gk, "gateway_key", lambda: "sk-dead")
    monkeypatch.setattr(gk, "refresh_gateway_key", lambda: "sk-fresh")

    ava, quill, tempo = _live("sk-dead", "sk-dead", "sk-dead")
    og._refresh_and_swap(refused="sk-dead")

    assert [m.key for m in (ava, quill, tempo)] == ["sk-fresh"] * 3


def test_a_key_the_box_already_holds_reaches_every_live_model(monkeypatch) -> None:
    """The vault moved on while built models kept the old value: no minting is
    needed, and one refusal repairs the whole box."""
    monkeypatch.setattr(gk, "gateway_key", lambda: "sk-current")
    monkeypatch.setattr(gk, "refresh_gateway_key", _must_not_enroll)

    ava, quill, tempo = _live("sk-old", "sk-old", "sk-old")
    og._refresh_and_swap(refused="sk-old")

    assert [m.key for m in (ava, quill, tempo)] == ["sk-current"] * 3


def test_handing_over_a_held_key_is_never_spaced_out(monkeypatch) -> None:
    """The one-minute window is for re-enrollment. Applied to the cheap repair
    as well, it made the third agent wait out a minute of refusals for a key
    that sat one lookup away."""
    monkeypatch.setattr(gk, "gateway_key", lambda: "sk-current")
    monkeypatch.setattr(gk, "refresh_gateway_key", _must_not_enroll)
    # A re-enrollment happened a moment ago: the window is closed.
    monkeypatch.setattr(og, "_last_self_heal", time.monotonic())

    (tempo,) = _live("sk-old")
    og._refresh_and_swap(refused="sk-old")

    assert tempo.key == "sk-current"


def test_re_enrollment_is_spaced_out(monkeypatch) -> None:
    """Minting rotates the key and calls the control plane, so a box whose
    fresh key is still refused must not mint on every refused call."""
    minted: list[str] = []

    def enroll() -> str:
        minted.append("x")
        return "sk-dead"  # the control plane keeps handing back a refused key

    monkeypatch.setattr(gk, "gateway_key", lambda: "sk-dead")
    monkeypatch.setattr(gk, "refresh_gateway_key", enroll)

    _live("sk-dead")
    og._refresh_and_swap(refused="sk-dead")
    og._refresh_and_swap(refused="sk-dead")
    og._refresh_and_swap(refused="sk-dead")

    assert len(minted) == 1


def test_a_late_refusal_of_the_old_key_never_rotates_the_new_one(monkeypatch) -> None:
    """A request sent just before the repair is refused just after it. Judged
    against what the model holds NOW, that reads as "the new key is dead" and
    mints again, revoking a key that works. Judged against the key the request
    carried, it is plainly stale."""
    monkeypatch.setattr(gk, "gateway_key", lambda: "sk-new")
    monkeypatch.setattr(gk, "refresh_gateway_key", _must_not_enroll)

    (model,) = _live("sk-new")
    og._refresh_and_swap(refused="sk-old")

    assert model.key == "sk-new"


def test_a_refusal_of_an_unreadable_key_still_repairs(monkeypatch) -> None:
    """The watcher could not read which key the request carried. If any model
    holds something other than the box's key, handing that over is the repair;
    if they all hold it already, it is the key that was refused."""
    monkeypatch.setattr(gk, "gateway_key", lambda: "sk-current")
    monkeypatch.setattr(gk, "refresh_gateway_key", _must_not_enroll)
    (behind,) = _live("sk-old")
    og._refresh_and_swap()
    assert behind.key == "sk-current"

    monkeypatch.setattr(gk, "refresh_gateway_key", lambda: "sk-fresh")
    og._refresh_and_swap()
    assert behind.key == "sk-fresh"


def test_the_refused_key_is_read_off_the_request() -> None:
    request = httpx.Request("POST", "https://gw.test/v1/chat/completions")
    request.headers["Authorization"] = "Bearer sk-presented"
    assert og._presented_key(httpx.Response(401, request=request)) == "sk-presented"
    # Anything else is "unknown", and the repair falls back to the model's key.
    bare = httpx.Request("POST", "https://gw.test/v1/chat/completions")
    assert og._presented_key(httpx.Response(401, request=bare)) is None
    assert og._presented_key(object()) is None


def test_one_repair_runs_at_a_time(monkeypatch) -> None:
    """A burst of refusals (three agents answering at once) starts one repair.
    The others need none of their own: the running one updates every model."""
    release = threading.Event()
    started: list[str | None] = []

    def slow_repair(model: Any = None, refused: str | None = None) -> None:
        started.append(refused)
        release.wait(5)

    monkeypatch.setattr(og, "_refresh_and_swap", slow_repair)
    try:
        og._spawn_self_heal("sk-dead")
        og._spawn_self_heal("sk-dead")
        og._spawn_self_heal("sk-dead")
        assert not og._heal_idle.is_set()
    finally:
        release.set()
    assert og._heal_idle.wait(5)
    assert started == ["sk-dead"]


# ── the registry and the watchers, against real model objects ────────────────


def test_a_real_gateway_model_is_tracked(monkeypatch) -> None:
    """THE OTHER FAILURE THIS FIXES. The registry was a ``WeakSet``; a set
    hashes its members and the gateway model is a pydantic object, which is
    unhashable, so adding one raised ``TypeError`` and the ``except`` meant for
    something else swallowed it. The registry was empty on every box, and a
    delivered, pasted or re-enrolled key reached no running agent. Every test
    of it used a plain stand-in object, which hashes."""
    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-old")
    with pytest.raises(TypeError):
        hash(og.build_olano_model("turbo"))  # why identity, not a set

    ava, quill = og.build_olano_model("turbo"), og.build_olano_model("pro")
    tracked = list(og._live_models.values())
    assert any(model is ava for model in tracked)
    assert any(model is quill for model in tracked)

    assert og.swap_live_models("sk-new") >= 2
    assert [og._held_key(ava), og._held_key(quill)] == ["sk-new", "sk-new"]
    # Both clients of a model: tools invoke on one, the agent turn streams on
    # the other.
    assert ava.root_client.api_key == ava.root_async_client.api_key == "sk-new"


def test_a_discarded_gateway_model_is_freed(monkeypatch) -> None:
    """The 401 watcher was a closure per model, appended to a synchronous HTTP
    client that langchain-openai caches and shares between models. Each closure
    held its model and the list never shrank, so no gateway model built in a
    process was ever collected."""
    import gc
    import weakref

    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-old")
    model = og.build_olano_model("turbo")
    ghost = weakref.ref(model)
    del model
    gc.collect()

    assert ghost() is None
    assert all(tracked is not None for tracked in og._live_models.values())


def test_the_watchers_are_attached_once_per_client(monkeypatch) -> None:
    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-old")
    models = [og.build_olano_model("turbo") for _ in range(3)]

    for model in models:
        sync_hooks = model.root_client._client.event_hooks["response"]
        async_hooks = model.root_async_client._client.event_hooks["response"]
        assert sync_hooks.count(og._on_gateway_response) == 1
        assert async_hooks.count(og._on_gateway_response_async) == 1


# ── enrollment hands the key to models already built ─────────────────────────


@pytest.fixture
def control_plane(monkeypatch):
    """A control plane that enrolls; returns the keys it has minted so far."""
    from olano.deployment import sources

    for name in (
        "_memory_key",
        "_memory_url",
        "_pending_nonce",
        "_last_error",
        "_last_attempt_wall",
        "_last_success_wall",
        "_dead_env_digest",
    ):
        monkeypatch.setattr(gk, name, None)
    monkeypatch.setattr(gk, "_next_attempt_at", float("-inf"))
    monkeypatch.setattr(gk, "_consecutive_failures", 0)
    monkeypatch.setattr(gk, "_dead_env_loaded", True)
    monkeypatch.setattr(gk, "_vault_get", lambda name: None)
    monkeypatch.setattr(gk, "_writable_vault", lambda: None)
    monkeypatch.setattr(gk, "_confirm_receipt", lambda *a, **k: None)
    monkeypatch.setattr(gk, "_background_enrollment", False)
    monkeypatch.setattr(sources, "deployment_token", lambda: "olano_dep_tok")
    monkeypatch.setattr(sources, "cloud_api_url", lambda: "https://cloud.example.test")
    for name in (gk.GATEWAY_KEY_ENV, gk.LEGACY_GATEWAY_KEY_ENV, gk.ACCOUNT_KEY_ENV):
        monkeypatch.delenv(name, raising=False)
    gk.reset_account_key_memo()

    minted: list[str] = []

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        minted.append("sk-new")
        return httpx.Response(200, json={"key": "sk-new"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    return minted


def test_enrollment_hands_the_key_to_models_already_built(control_plane) -> None:
    """Agents boot before a key exists and hold the placeholder. The background
    loop then enrolls, and until now nothing told the models: each one failed
    its first call to find the key out for itself."""
    ava, quill = _live(gk.UNENROLLED_SENTINEL, gk.UNENROLLED_SENTINEL)

    assert gk.enroll_gateway_key() == "sk-new"

    assert [ava.key, quill.key] == ["sk-new", "sk-new"]


# ── the refused call is sent again ───────────────────────────────────────────


def _key_refused() -> Exception:
    """What the gateway answers to a key it does not know."""
    return Exception(
        "Error code: 401 - {'error': {'message': 'Authentication Error, Invalid "
        "proxy server token passed. Unable to find token in cache or "
        "`LiteLLM_VerificationTokenTable`', 'type': 'token_not_found_in_db', 'code': '401'}}"
    )


@pytest.fixture
def gateway_model(monkeypatch):
    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-old")
    return og.build_olano_model("turbo")


def test_a_refused_call_answers_once_the_key_is_replaced(monkeypatch, gateway_model) -> None:
    from langchain_openai import ChatOpenAI

    presented: list[str | None] = []

    def refused_then_fine(self, *args, **kwargs):
        presented.append(og._held_key(self))
        if og._held_key(self) == "sk-old":
            og._swap_key(self, "sk-new")  # the repair, finished before the raise
            raise _key_refused()
        return "the answer"

    monkeypatch.setattr(ChatOpenAI, "_generate", refused_then_fine)

    assert gateway_model._generate([]) == "the answer"
    assert presented == ["sk-old", "sk-new"]


async def test_a_refused_stream_answers_once_the_key_is_replaced(
    monkeypatch, gateway_model
) -> None:
    """The agent turn streams, and a refused key is refused before any output,
    so sending the call again cannot repeat half an answer."""
    from langchain_openai import ChatOpenAI

    presented: list[str | None] = []

    async def refused_then_fine(self, *args, **kwargs):
        presented.append(og._held_key(self))
        if og._held_key(self) == "sk-old":
            og._swap_key(self, "sk-new")
            raise _key_refused()
        yield "the answer"

    monkeypatch.setattr(ChatOpenAI, "_astream", refused_then_fine)

    assert [chunk async for chunk in gateway_model._astream([])] == ["the answer"]
    assert presented == ["sk-old", "sk-new"]


def test_a_refusal_nothing_repaired_is_not_sent_again(monkeypatch, gateway_model) -> None:
    """Same key, same answer: a second try would only delay the message that
    tells the person what happened."""
    from langchain_openai import ChatOpenAI

    calls: list[int] = []

    def refused(self, *args, **kwargs):
        calls.append(1)
        raise _key_refused()

    monkeypatch.setattr(ChatOpenAI, "_generate", refused)

    started = time.monotonic()
    with pytest.raises(Exception, match="Authentication Error"):
        gateway_model._generate([])
    assert len(calls) == 1
    # No repair was running, so nothing was waited for.
    assert time.monotonic() - started < og._KEY_REPAIR_WAIT_SECONDS / 2


def test_a_replaced_key_is_tried_once_only(monkeypatch, gateway_model) -> None:
    """A box whose every new key is refused must not chain repair after repair
    inside one call."""
    from langchain_openai import ChatOpenAI

    calls: list[int] = []

    def always_refused(self, *args, **kwargs):
        calls.append(1)
        og._swap_key(self, f"sk-attempt-{len(calls)}")
        raise _key_refused()

    monkeypatch.setattr(ChatOpenAI, "_generate", always_refused)

    with pytest.raises(Exception, match="Authentication Error"):
        gateway_model._generate([])
    assert len(calls) == 2


def test_the_retry_kill_switch_covers_a_refused_key_too(monkeypatch, gateway_model) -> None:
    """``LIONCLAW_OLANO_GATEWAY_RETRIES`` is the total attempt count."""
    from langchain_openai import ChatOpenAI

    monkeypatch.setenv("LIONCLAW_OLANO_GATEWAY_RETRIES", "1")
    calls: list[int] = []

    def refused(self, *args, **kwargs):
        calls.append(1)
        og._swap_key(self, "sk-new")
        raise _key_refused()

    monkeypatch.setattr(ChatOpenAI, "_generate", refused)

    with pytest.raises(Exception, match="Authentication Error"):
        gateway_model._generate([])
    assert len(calls) == 1


def test_a_refused_call_waits_for_the_repair_it_triggered(monkeypatch, gateway_model) -> None:
    """The repair runs in a thread while the refused call unwinds; the call has
    to wait for it, or it gives up a moment before the key arrives."""
    from langchain_openai import ChatOpenAI

    def repair_in_a_moment(model: Any = None, refused: str | None = None) -> None:
        time.sleep(0.3)
        og.swap_live_models("sk-new")

    monkeypatch.setattr(og, "_refresh_and_swap", repair_in_a_moment)

    def refused_then_fine(self, *args, **kwargs):
        if og._held_key(self) == "sk-old":
            og._spawn_self_heal("sk-old")  # what the 401 watcher does
            raise _key_refused()
        return "the answer"

    monkeypatch.setattr(ChatOpenAI, "_generate", refused_then_fine)

    assert gateway_model._generate([]) == "the answer"


# ── a key issued a moment ago has no budget yet ──────────────────────────────


def _budget_refused() -> Exception:
    """What the gateway answers on a key whose budget is zero (HTTP 422)."""
    return Exception(
        "Error code: 422 - {'error': {'message': 'Budget has been exceeded! "
        "Key=dep-0000-abc (sk-...EwLg) Current cost: 0.0, Max budget: 0.0', "
        "'type': 'budget_exceeded', 'param': None, 'code': '422'}}"
    )


@pytest.fixture
def quick_arming(monkeypatch):
    """The real schedule waits up to 15s in all; a test needs none of it."""
    monkeypatch.setattr(og, "_FRESH_KEY_DELAYS", (0.01, 0.01, 0.01))


def test_a_key_issued_a_moment_ago_is_given_time_to_be_armed(
    monkeypatch, gateway_model, quick_arming
) -> None:
    """Seen against a real proxy and the real enrollment route: the call sent
    again on the new key came back "Budget has been exceeded ... Max budget:
    0.0", and so did the next agent's first call, and a person with credits was
    told they had none."""
    from langchain_openai import ChatOpenAI

    monkeypatch.setattr(gk, "_key_issued_at", time.monotonic())
    calls: list[int] = []

    def not_armed_yet(self, *args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise _budget_refused()
        return "the answer"

    monkeypatch.setattr(ChatOpenAI, "_generate", not_armed_yet)

    assert gateway_model._generate([]) == "the answer"
    assert len(calls) == 3


async def test_a_streamed_call_on_a_new_key_is_given_time_too(
    monkeypatch, gateway_model, quick_arming
) -> None:
    from langchain_openai import ChatOpenAI

    monkeypatch.setattr(gk, "_key_issued_at", time.monotonic())
    calls: list[int] = []

    async def not_armed_yet(self, *args, **kwargs):
        calls.append(1)
        if len(calls) < 2:
            raise _budget_refused()
        yield "the answer"

    monkeypatch.setattr(ChatOpenAI, "_astream", not_armed_yet)

    assert [chunk async for chunk in gateway_model._astream([])] == ["the answer"]
    assert len(calls) == 2


def test_a_spent_balance_on_an_established_key_is_still_never_retried(
    monkeypatch, gateway_model, quick_arming
) -> None:
    """The rule the arming wait must not erode: with no key issued lately, a
    spent balance is a spent balance, and retrying only delays saying so."""
    from langchain_openai import ChatOpenAI

    assert gk.seconds_since_key_issued() > og._FRESH_KEY_WINDOW_SECONDS
    calls: list[int] = []

    def spent(self, *args, **kwargs):
        calls.append(1)
        raise _budget_refused()

    monkeypatch.setattr(ChatOpenAI, "_generate", spent)

    with pytest.raises(Exception, match="Budget has been exceeded"):
        gateway_model._generate([])
    assert len(calls) == 1


def test_a_new_key_that_stays_unarmed_ends_in_the_honest_message(
    monkeypatch, gateway_model, quick_arming
) -> None:
    """A deployment that really has no credits also reads zero and zero on a
    new key. The wait is bounded, and what is raised at the end is the
    spent-balance refusal itself."""
    from langchain_openai import ChatOpenAI

    monkeypatch.setattr(gk, "_key_issued_at", time.monotonic())
    calls: list[int] = []

    def spent(self, *args, **kwargs):
        calls.append(1)
        raise _budget_refused()

    monkeypatch.setattr(ChatOpenAI, "_generate", spent)

    with pytest.raises(Exception, match="Budget has been exceeded"):
        gateway_model._generate([])
    assert len(calls) == 1 + len(og._FRESH_KEY_DELAYS)


def test_enrolling_and_a_delivered_key_both_start_the_arming_window(control_plane) -> None:
    assert gk.seconds_since_key_issued() > og._FRESH_KEY_WINDOW_SECONDS
    assert gk.enroll_gateway_key() == "sk-new"
    assert gk.seconds_since_key_issued() < 5

    gk._key_issued_at = float("-inf")
    assert gk.adopt_delivered_key("sk-delivered") is True
    assert gk.seconds_since_key_issued() < 5


# ── end to end, against a stand-in gateway ───────────────────────────────────


class _Gateway:
    """An OpenAI-compatible endpoint that accepts exactly one key.

    Enough of the wire for the real clients: the 401 body the gateway gives an
    unknown key, the 422 it gives a key whose budget is still zero (the first
    ``unarmed_calls`` requests on the accepted key, as after a real mint), a
    chat completion, and the same answer as an event stream. The two refusal
    bodies are copied from a real proxy. ``seen`` records ``(key, status)`` per
    request, which is how a test counts the refusals a visitor would have met.
    """

    def __init__(self, accepts: str, unarmed_calls: int = 0) -> None:
        self.accepts = accepts
        self.unarmed_calls = unarmed_calls
        self.seen: list[tuple[str, int]] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output clean
                pass

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                key = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                if key != gateway.accepts:
                    gateway.seen.append((key, 401))
                    refusal = {
                        "error": {
                            "message": (
                                "Authentication Error, Invalid proxy server token passed. "
                                "Unable to find token in cache or `LiteLLM_VerificationTokenTable`"
                            ),
                            "type": "token_not_found_in_db",
                            "param": "key",
                            "code": "401",
                        }
                    }
                    self._send(401, json.dumps(refusal).encode(), "application/json")
                    return
                if gateway.unarmed_calls > 0:
                    gateway.unarmed_calls -= 1
                    gateway.seen.append((key, 422))
                    refusal = {
                        "error": {
                            "message": (
                                "Budget has been exceeded! Key=dep-0000-abc (sk-...EwLg) "
                                "Current cost: 0.0, Max budget: 0.0"
                            ),
                            "type": "budget_exceeded",
                            "param": None,
                            "code": "422",
                        }
                    }
                    self._send(422, json.dumps(refusal).encode(), "application/json")
                    return
                gateway.seen.append((key, 200))
                base = {"id": "chatcmpl-1", "created": 1, "model": payload.get("model")}
                usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
                if payload.get("stream"):
                    chunk = {**base, "object": "chat.completion.chunk"}
                    events = [
                        {
                            **chunk,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": "hello "},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            **chunk,
                            "choices": [
                                {"index": 0, "delta": {"content": "again"}, "finish_reason": "stop"}
                            ],
                        },
                        {**chunk, "choices": [], "usage": usage},
                    ]
                    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
                    self._send(200, (body + "data: [DONE]\n\n").encode(), "text/event-stream")
                    return
                completion = {
                    **base,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hello again"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                }
                self._send(200, json.dumps(completion).encode(), "application/json")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def refusals(self, status: int = 401) -> int:
        return sum(1 for _, seen_status in self.seen if seen_status == status)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@pytest.fixture
def gateway(monkeypatch):
    stand_in = _Gateway(accepts="sk-new")
    monkeypatch.setenv(gk.GATEWAY_URL_ENV, stand_in.url)
    # A developer's proxy settings must not sit between the client and loopback.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    try:
        yield stand_in
    finally:
        stand_in.close()


def _text(message: Any) -> str:
    return str(getattr(message, "content", message))


async def test_one_key_change_costs_a_three_agent_box_no_failed_message(
    gateway, control_plane, monkeypatch, quick_arming
) -> None:
    """The demo, replayed. Three agents hold a key the gateway no longer
    accepts. The first message to the first agent is refused once on the wire,
    the box re-enrolls, the new key is refused twice more while its budget is
    being set, and from there every message answers: that first one included,
    and the other two agents' first messages without ever presenting the old
    key."""
    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-old")
    gateway.unarmed_calls = 2
    ava, quill, tempo = (og.build_olano_model("turbo") for _ in range(3))

    assert _text(await ava.ainvoke("Say hello in five words.")) == "hello again"
    assert gateway.seen == [("sk-old", 401), ("sk-new", 422), ("sk-new", 422), ("sk-new", 200)]
    assert control_plane == ["sk-new"]

    # quill is not streamed, tempo is: the agent turn streams, tools invoke.
    assert _text(await quill.ainvoke("Say hello in five words.")) == "hello again"
    streamed = "".join([_text(chunk) async for chunk in tempo.astream("Say hello in five words.")])
    assert streamed == "hello again"

    assert gateway.refusals() == 1
    assert control_plane == ["sk-new"]  # one enrollment, not one per agent
    # The env value the control plane revoked no longer wins the resolution.
    assert gk.gateway_key() == "sk-new"


def test_a_box_that_already_holds_the_new_key_never_re_enrolls(
    gateway, control_plane, monkeypatch
) -> None:
    """The other way a box ends up here: its stored key moved on while the
    models built earlier kept the old one. One refusal on the wire, no
    enrollment (that would revoke the key the box holds and works with), and
    no waiting for the re-enrollment window, which is closed in this test."""
    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-old")
    ava, quill, tempo = (og.build_olano_model("turbo") for _ in range(3))
    monkeypatch.setenv(gk.GATEWAY_KEY_ENV, "sk-new")
    monkeypatch.setattr(og, "_last_self_heal", time.monotonic())

    assert _text(tempo.invoke("Say hello in five words.")) == "hello again"
    assert _text(ava.invoke("Say hello in five words.")) == "hello again"
    assert "".join(_text(chunk) for chunk in quill.stream("hi")) == "hello again"

    assert gateway.seen[0] == ("sk-old", 401)
    assert gateway.refusals() == 1
    assert control_plane == []
