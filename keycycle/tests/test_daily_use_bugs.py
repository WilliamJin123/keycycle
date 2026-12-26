"""Regressions seen in daily use: fake keys, fake HTTP transport."""

import asyncio
from unittest.mock import patch

import httpx
import pytest

from keycycle import MultiClientWrapper, MultiProviderWrapper, ProviderEnvConfig
from keycycle.core.utils import is_dead_key_error, load_api_keys
from keycycle.key_rotation.rotating_mixin import RotatingCredentialsMixin

KEYS = ["sk-fake-aaaaaaaaaaaaaaaaaaaa1111", "sk-fake-bbbbbbbbbbbbbbbbbbbb2222"]


class StatusError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture(autouse=True)
def no_pause():
    with (
        patch("keycycle.adapters.openai_adapter.KEY_ROTATION_DELAY_SECONDS", 0),
        patch("keycycle.adapters.generic_adapter.KEY_ROTATION_DELAY_SECONDS", 0),
    ):
        yield


def make_wrapper():
    return MultiProviderWrapper("groq", KEYS, "m", track_usage=False)


def pending(wrapper):
    return [sum(b.pending_tokens for b in k.buckets.values()) for k in wrapper.manager.keys]


@pytest.mark.parametrize("status", [429, 401])
@pytest.mark.parametrize("is_async", [False, True])
def test_openai_rotation_releases_reservation(status, is_async):
    def handler(request):
        return httpx.Response(status, json={"error": {"message": "limit per-minute"}})

    wrapper = make_wrapper()
    transport = httpx.MockTransport(handler)
    if is_async:
        client = wrapper.get_async_openai_client()
        client.client_kwargs["http_client"] = httpx.AsyncClient(transport=transport)
    else:
        client = wrapper.get_openai_client()
        client.client_kwargs["http_client"] = httpx.Client(transport=transport)
    client.max_retries = 1
    client.client_kwargs["max_retries"] = 0

    with pytest.raises(Exception, match="limit per-minute"):
        call = client.chat.completions.create(messages=[])
        if is_async:
            asyncio.run(call)

    assert pending(wrapper) == [0, 0]
    wrapper.manager.stop()


def test_generic_rotation_releases_reservation():
    class Client:
        def __init__(self, api_key):
            pass

        def run(self, **kwargs):
            raise StatusError(429, "limit per-minute")

    wrapper = make_wrapper()
    with pytest.raises(StatusError):
        wrapper.get_rotating_client(Client, max_retries=1).run()

    assert pending(wrapper) == [0, 0]
    wrapper.manager.stop()


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "invoke_stream", "ainvoke_stream"])
@pytest.mark.parametrize("status", [429, 500])
def test_agno_failure_releases_reservation(method, status):
    def fail():
        raise StatusError(status, "boom per-minute")

    class Model:
        def invoke(self):
            fail()

        async def ainvoke(self):
            fail()

        def invoke_stream(self):
            fail()

        async def ainvoke_stream(self):
            fail()
            yield

    class Rotating(RotatingCredentialsMixin, Model):
        pass

    wrapper = make_wrapper()
    model = Rotating(model_id="m", wrapper=wrapper)

    async def drain():
        async for _ in model.ainvoke_stream():
            pass

    with pytest.raises(StatusError):
        if method == "invoke":
            model.invoke()
        elif method == "ainvoke":
            asyncio.run(model.ainvoke())
        elif method == "invoke_stream":
            list(model.invoke_stream())
        else:
            asyncio.run(drain())

    assert pending(wrapper) == [0, 0]
    wrapper.manager.stop()


@pytest.mark.parametrize(
    "message",
    ["you requested 134029 tokens", "max is 40100 tokens", "the uploaded file URL has expired"],
)
def test_bad_request_does_not_kill_the_key(message):
    assert not is_dead_key_error(StatusError(400, message))


@pytest.mark.parametrize(
    "message",
    [
        "API key expired. Please renew.",
        "Invalid API Key",
        "API key not valid. Please pass a valid API key.",
    ],
)
def test_bad_request_naming_the_key_still_kills_it(message):
    assert is_dead_key_error(StatusError(400, message))


def test_from_env_reads_db_url_from_env_file(tmp_path, monkeypatch):
    # setenv first so monkeypatch also removes what load_dotenv adds
    for name in ("TIDB_DB_URL", "NUM_GROQ", "GROQ_API_KEY_1"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    env = tmp_path / ".env"
    env.write_text(
        f"NUM_GROQ=1\nGROQ_API_KEY_1={KEYS[0]}\nTIDB_DB_URL=sqlite:///{tmp_path}/usage.db\n"
    )

    wrapper = MultiClientWrapper.from_env({"groq": ProviderEnvConfig()}, env_file=str(env))

    assert wrapper.db is not None
    wrapper.stop()


@pytest.mark.parametrize("count", ["0", "-1"])
def test_key_count_below_one_is_refused(count, tmp_path, monkeypatch):
    monkeypatch.setenv("NUM_FAKE", count)
    monkeypatch.setenv("FAKE_API_KEY_1", KEYS[0])
    monkeypatch.setenv("FAKE_API_KEY_2", KEYS[1])

    with pytest.raises(ValueError, match="NUM_FAKE.*at least 1"):
        load_api_keys("fake", env_file=str(tmp_path / "none.env"))


@pytest.mark.parametrize("is_async", [False, True])
def test_methods_without_a_model_argument_work(is_async):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"object": "list", "data": []})

    wrapper = make_wrapper()
    transport = httpx.MockTransport(handler)
    if is_async:
        client = wrapper.get_async_openai_client()
        client.client_kwargs["http_client"] = httpx.AsyncClient(transport=transport)
        asyncio.run(client.models.list())
    else:
        client = wrapper.get_openai_client()
        client.client_kwargs["http_client"] = httpx.Client(transport=transport)
        client.models.list()

    assert seen == ["/openai/v1/models"]
    wrapper.manager.stop()
