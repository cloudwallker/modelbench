import asyncio
import json
import sys
import time

import httpx
import pytest

from modelbench.models import BackendError, RunConfig, Sample


def backend_module():
    from modelbench import backends
    return backends


def sse(*events):
    return ''.join('data: ' + (event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)) + '\n\n' for event in events).encode()


def chunk(text='', finish=None, **extra):
    return {'model': 'returned-model', 'choices': [{'index': 0, 'delta': {'content': text}, 'finish_reason': finish}], **extra}


def http_backend(handler, **kwargs):
    config = RunConfig(backend='openai', model='requested-model', **kwargs)
    return backend_module().OpenAIBackend(config, transport=httpx.MockTransport(handler))


def test_fixture_cannot_copy_expected_answer():
    backend = backend_module().build_backend(RunConfig())
    echoed = backend.generate(Sample('a', 'Echo: actual', 'wrong'))
    other = backend.generate(Sample('b', 'What is the answer?', 'secret answer'))
    assert echoed.text == 'actual'
    assert other.text == 'unsupported'
    assert echoed.metadata['fixture'] is True
    assert echoed.input_tokens is None and echoed.output_tokens is None
    assert echoed.ttft_s is None
    backend.close()


def test_stream_uses_returned_model_usage_and_first_content(monkeypatch):
    monkeypatch.setenv('MODELBENCH_API_KEY', 'unit-test-placeholder')
    def handle(request):
        body = json.loads(request.content)
        assert request.url.path == '/v1/chat/completions'
        assert request.headers['authorization'] == 'Bearer unit-test-placeholder'
        assert body['stream'] is True and body['stream_options']['include_usage'] is True
        assert body['messages'] == [{'role': 'user', 'content': 'hello'}]
        return httpx.Response(200, content=sse(chunk(None), chunk('hel'), chunk('lo', 'stop'),
            {'model': 'returned-model', 'choices': [], 'usage': {'prompt_tokens': 7, 'completion_tokens': 2}}, '[DONE]'))
    backend = http_backend(handle)
    result = backend.generate(Sample('1', 'hello', 'unused'))
    assert result.text == 'hello'
    assert result.model == 'returned-model'
    assert result.input_tokens == 7 and result.output_tokens == 2
    assert 0 <= result.ttft_s <= result.elapsed_s
    assert result.metadata['finish_reason'] == 'stop'
    assert 'unit-test-placeholder' not in repr(result)


def test_missing_usage_is_unknown_not_estimated():
    result = http_backend(lambda _: httpx.Response(200, content=sse(chunk('ok', 'length'), '[DONE]'))).generate(Sample('1', 'hello', 'ok'))
    assert result.input_tokens is None and result.output_tokens is None


def test_missing_returned_model_is_unknown_not_copied_from_request():
    event = chunk('ok', 'stop')
    del event['model']
    result = http_backend(lambda _: httpx.Response(200, content=sse(event, '[DONE]'))).generate(Sample('1', 'hello', 'ok'))
    assert result.model == 'unknown'
    assert result.metadata['model_identity_matches_request'] is None
    assert result.metadata['model_identity_verified'] is False


def test_mismatching_returned_model_preserves_name_and_marks_identity_incomplete():
    result = http_backend(lambda _: httpx.Response(200, content=sse(chunk('ok', 'stop'), '[DONE]'))).generate(Sample('1', 'hello', 'ok'))
    assert result.model == 'returned-model'
    assert result.metadata['model_identity_matches_request'] is False
    assert result.metadata['model_identity_verified'] is False


def test_matching_model_name_does_not_claim_verified_weights():
    event = chunk('ok', 'stop', model='requested-model')
    result = http_backend(lambda _: httpx.Response(200, content=sse(event, '[DONE]'))).generate(Sample('1', 'hello', 'ok'))
    assert result.model == 'requested-model'
    assert result.metadata['model_identity_matches_request'] is True
    assert 'model_identity_verified' not in result.metadata


def test_changing_model_name_within_a_stream_is_invalid():
    body = sse(chunk('first', model='model-a'), chunk('second', 'stop', model='model-b'), '[DONE]')
    with pytest.raises(BackendError, match='^invalid_response$'):
        http_backend(lambda _: httpx.Response(200, content=body)).generate(Sample('1', 'hello', 'unused'))


@pytest.mark.parametrize('body,code', [
    (b'', 'empty_response'),
    (sse(chunk('partial')), 'stream_interrupted'),
    (sse(chunk('partial', 'stop')), 'stream_interrupted'),
    (sse(chunk('partial'), '[DONE]'), 'stream_interrupted'),
    (sse(chunk('', 'stop'), '[DONE]'), 'empty_response'),
    (sse('{malformed', '[DONE]'), 'invalid_response'),
    (sse({'error': {'message': 'PRIVATE'}}), 'remote_error'),
    (sse(chunk('ok', 'stop', usage={'prompt_tokens': -2, 'completion_tokens': 1}), '[DONE]'), 'invalid_response'),
])
def test_incomplete_or_malformed_stream_never_succeeds(body, code):
    backend = http_backend(lambda _: httpx.Response(200, content=body))
    with pytest.raises(BackendError) as error:
        backend.generate(Sample('1', 'hello', 'unused'))
    assert error.value.code == code
    assert 'PRIVATE' not in str(error.value)


@pytest.mark.parametrize('status,code', [(401, 'authentication_error'), (403, 'authentication_error'), (429, 'rate_limited'), (500, 'http_error')])
def test_http_errors_do_not_leak_body_or_headers(status, code):
    backend = http_backend(lambda _: httpx.Response(status, content=b'PRIVATE', headers={'x-secret': 'PRIVATE'}))
    with pytest.raises(BackendError) as error:
        backend.generate(Sample('1', 'hello', 'unused'))
    assert str(error.value) == code


def test_network_error_is_sanitized():
    def handle(_):
        raise httpx.ConnectError('PRIVATE')
    with pytest.raises(BackendError, match='^connection_error$'):
        http_backend(handle).generate(Sample('1', 'hello', 'unused'))


def test_total_deadline_applies_even_to_regular_stream_activity():
    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(10):
                await asyncio.sleep(0.2)
                yield sse(chunk('x'))
    backend = http_backend(lambda _: httpx.Response(200, stream=SlowStream()), timeout_s=1)
    with pytest.raises(BackendError, match='^timeout$'):
        backend.generate(Sample('1', 'hello', 'unused'))


def test_deadline_cannot_report_success_after_blocking_response_processing():
    def handle(_):
        time.sleep(1.05)
        return httpx.Response(200, content=sse(chunk('late', 'stop'), '[DONE]'))
    with pytest.raises(BackendError, match='^timeout$'):
        http_backend(handle, timeout_s=1).generate(Sample('1', 'x', 'x'))


def test_stream_parses_utf8_and_crlf_split_across_network_chunks():
    class SplitStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            payload = (': ping\r\n\r\n' + sse(chunk('你好', 'stop'), '[DONE]').decode()).replace('\n', '\r\n').encode()
            for value in payload:
                yield bytes([value])
    result = http_backend(lambda _: httpx.Response(200, stream=SplitStream())).generate(Sample('1', 'x', 'x'))
    assert result.text == '你好'


def test_read_failure_after_content_is_not_a_success():
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield sse(chunk('partial'))
            raise httpx.RemoteProtocolError('PRIVATE')
    with pytest.raises(BackendError, match='^stream_interrupted$'):
        http_backend(lambda _: httpx.Response(200, stream=BrokenStream())).generate(Sample('1', 'x', 'x'))


def test_oversized_response_is_rejected():
    with pytest.raises(BackendError, match='^response_too_large$'):
        http_backend(lambda _: httpx.Response(200, content=b'x' * (4 * 1024 * 1024 + 1))).generate(Sample('1', 'x', 'x'))


def test_redirect_does_not_forward_authorization(monkeypatch):
    monkeypatch.setenv('MODELBENCH_API_KEY', 'unit-test-placeholder')
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(307, headers={'location': 'http://unrelated.invalid/'})
    with pytest.raises(BackendError, match='^http_error$'):
        http_backend(handle).generate(Sample('1', 'x', 'x'))
    assert len(requests) == 1


def test_transformers_missing_dependency_is_explicit(monkeypatch):
    monkeypatch.setitem(sys.modules, 'transformers', None)
    with pytest.raises(BackendError, match='^dependency_missing$'):
        backend_module().build_backend(RunConfig(backend='transformers', model='local-test'))


@pytest.mark.parametrize('chat_template', [None, 'declared-template'])
def test_transformer_formats_user_message_without_duplicate_special_tokens(chat_template):
    """Mock only the optional tensor/model boundary; exercise actual generate()."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    tokenized, formatted = [], []
    class Tokens:
        shape = (1, 2)
        def to(self, _device):
            return self
        def sum(self):
            return SimpleNamespace(item=lambda: 2)
    class Output:
        def __getitem__(self, _index):
            return SimpleNamespace(shape=(1,))
    class Tokenizer:
        pad_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            formatted.append((messages, kwargs))
            return '<user>question</user><assistant>'
        def __call__(self, text, **kwargs):
            tokenized.append((text, kwargs))
            return {'input_ids': Tokens(), 'attention_mask': Tokens()}
        def decode(self, _tokens, **_kwargs):
            return 'answer'
    backend = backend_module().TransformersBackend.__new__(backend_module().TransformersBackend)
    backend.config = RunConfig(backend='transformers', model='local-test', device='cpu')
    backend.device, backend.input_limit = 'cpu', 128
    backend.torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(OutOfMemoryError=MemoryError))
    backend.stopping_base, backend.stopping_list = object, list
    backend.model = SimpleNamespace(config=SimpleNamespace(), generate=lambda **_kwargs: Output())
    backend.tokenizer = Tokenizer()
    backend.tokenizer.chat_template = chat_template
    result = backend.generate(Sample('1', 'question', 'unused'))
    assert result.text == 'answer'
    if chat_template:
        assert formatted == [([{'role': 'user', 'content': 'question'}], {'tokenize': False, 'add_generation_prompt': True})]
        assert tokenized[0][0] == '<user>question</user><assistant>'
        assert tokenized[0][1]['add_special_tokens'] is False
        assert result.metadata['prompt_format'] == 'chat_template'
    else:
        assert formatted == []
        assert tokenized[0][0] == 'question'
        assert tokenized[0][1]['add_special_tokens'] is True
        assert result.metadata['prompt_format'] == 'raw'


def test_real_tiny_transformer_inference_without_download(tmp_path):
    """Optional actual tensor/model path; skips when the GPU extra is not installed."""
    pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    tokenizers = pytest.importorskip('tokenizers')
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {'[UNK]': 0, '[EOS]': 1, '[PAD]': 2, 'hello': 3, 'world': 4}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]',
                                               eos_token='[EOS]', pad_token='[PAD]')
    fast.save_pretrained(tmp_path)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=5, n_embd=16, n_layer=1, n_head=1, n_positions=32,
        eos_token_id=1, pad_token_id=2, bos_token_id=1))
    model.save_pretrained(tmp_path)
    backend = backend_module().build_backend(RunConfig(backend='transformers', model=str(tmp_path),
                                                       max_new_tokens=2, device='cpu'))
    try:
        result = backend.generate(Sample('1', 'hello world', 'unused'))
        assert result.input_tokens == 2
        assert 1 <= result.output_tokens <= 2
        assert result.ttft_s is None
        assert result.metadata['device'] == 'cpu'
        assert result.metadata['peak_memory_bytes'] is None
        assert result.metadata['fixture'] is False
        assert backend.model.training is False
        with pytest.raises(BackendError, match='^input_too_long$'):
            backend.generate(Sample('2', 'hello ' * 33, 'unused'))
    finally:
        backend.close()
