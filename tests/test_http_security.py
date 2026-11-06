"""Bounded HTTP parsing against entirely synthetic, in-memory responses."""
import asyncio
import json
import time

import httpx
import pytest

from modelbench import backends
from modelbench.models import BackendError, RunConfig, Sample


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch):
    # Replace the mapping rather than inspect any configured credential value.
    monkeypatch.setattr(backends.os, 'environ', {})


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.reads = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def aclose(self):
        self.closed = True


def event(text='ok', usage=None):
    value = {'model': 'synthetic', 'choices': [
        {'index': 0, 'delta': {'content': text}, 'finish_reason': 'stop'}]}
    if usage is not None:
        value['usage'] = usage
    return ('data: ' + json.dumps(value, ensure_ascii=False) + '\n\ndata: [DONE]\n\n').encode()


def generate(handler, timeout_s=1):
    backend = backends.OpenAIBackend(RunConfig(backend='openai', model='synthetic', timeout_s=timeout_s),
                                    transport=httpx.MockTransport(handler))
    return backend.generate(Sample('one', 'test', 'unused'))


@pytest.mark.parametrize('encoding', ['gzip', 'deflate', 'br', 'identity, gzip', 'unknown'])
def test_compressed_response_is_rejected_before_consuming_any_body(encoding):
    stream = ChunkStream([b'not consumed'])
    with pytest.raises(BackendError, match='^unsupported_encoding$'):
        generate(lambda request: httpx.Response(200, headers={'Content-Encoding': encoding}, stream=stream))
    assert stream.reads == 0
    assert stream.closed


def test_client_requests_identity_encoding():
    def handle(request):
        assert request.headers['Accept-Encoding'] == 'identity'
        assert 'Authorization' not in request.headers
        return httpx.Response(200, stream=ChunkStream([event()]))
    assert generate(handle).text == 'ok'


def test_identity_stream_preserves_utf8_crlf_across_raw_chunks():
    raw = event('你好').replace(b'\n', b'\r\n')
    stream = ChunkStream([bytes([value]) for value in raw])
    assert generate(lambda request: httpx.Response(200, stream=stream)).text == '你好'
    assert stream.closed


def test_small_stream_chunks_are_not_buffered_until_end_before_ttft(monkeypatch):
    clock = {'now': 100.0}
    monkeypatch.setattr(backends.time, 'perf_counter', lambda: clock['now'])
    class TimedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            clock['now'] = 101.0
            yield b'data: {"model":"synthetic","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
            clock['now'] = 105.0
            yield b'data: {"model":"synthetic","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    result = generate(lambda request: httpx.Response(200, stream=TimedStream()), timeout_s=60)
    assert result.ttft_s == 1
    assert result.elapsed_s == 5


def test_raw_stream_keeps_four_mib_total_limit_and_closes_response():
    stream = ChunkStream([b'x' * 65536] * 65)
    with pytest.raises(BackendError, match='^response_too_large$'):
        generate(lambda request: httpx.Response(200, stream=stream))
    assert stream.closed


def test_sse_parser_checks_deadline_while_processing_one_buffer(monkeypatch):
    # Every check advances the clock. There is no await, data event or new chunk
    # between these lines, so only a hot-loop deadline check can stop in time.
    checks = []
    def clock():
        checks.append(1)
        return len(checks) / 10
    monkeypatch.setattr(backends.time, 'perf_counter', clock)
    async def consume():
        response = httpx.Response(200, stream=ChunkStream([b'\n' * 1000 + event()]))
        try:
            return [part async for part in backends._sse_events(response, deadline=.5)]
        finally:
            await response.aclose()
    with pytest.raises(BackendError, match='^timeout$'):
        asyncio.run(consume())
    assert len(checks) <= 10


def test_many_empty_lines_do_not_copy_the_remaining_buffer_quadratically():
    # The old parser takes multiple seconds for this sub-limit body. A two-second
    # request must still complete with ample margin using the linear parser.
    body = b'\n' * (512 * 1024) + event()
    started = time.perf_counter()
    result = generate(lambda request: httpx.Response(200, stream=ChunkStream([body])), timeout_s=2)
    assert result.text == 'ok'
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize('body,code', [(b'data:\n\n', 'invalid_response'),
                                    (b'data: [DONE]\n\n', 'stream_interrupted')])
def test_empty_data_and_premature_done_remain_explicit_errors(body, code):
    with pytest.raises(BackendError, match='^' + code + '$'):
        generate(lambda request: httpx.Response(200, stream=ChunkStream([body])))


def test_unterminated_final_done_line_is_preserved():
    assert generate(lambda request: httpx.Response(200, stream=ChunkStream([event().rstrip(b'\n')]))).text == 'ok'


@pytest.mark.parametrize('field', ['prompt_tokens', 'completion_tokens'])
@pytest.mark.parametrize('value', [True, -1, 2**31, 10**400], ids=['bool', 'negative', 'int32_overflow', 'huge_int'])
def test_out_of_range_usage_is_rejected_before_it_can_poison_reports(field, value):
    usage = {'prompt_tokens': 1, 'completion_tokens': 1, field: value}
    with pytest.raises(BackendError, match='^invalid_response$'):
        generate(lambda request: httpx.Response(200, stream=ChunkStream([event(usage=usage)])))


@pytest.mark.parametrize('value', [0, 2**31 - 1])
def test_supported_token_count_boundaries_are_preserved(value):
    result = generate(lambda request: httpx.Response(200, stream=ChunkStream([
        event(usage={'prompt_tokens': value, 'completion_tokens': value})])))
    assert result.input_tokens == result.output_tokens == value
