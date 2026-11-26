"""Batch contracts, with an optional real local CPU tensor/model check."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from modelbench.backends import TransformersBackend
from modelbench.models import BackendError, Generation, RunConfig, Sample


class Vector:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),)

    def tolist(self):
        return self.values[:]


class Matrix:
    """Small external tensor double; catches incorrect row/column selection."""
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def sum(self, dim):
        assert dim == 1
        return Vector([sum(row) for row in self.rows])

    def __getitem__(self, key):
        rows, columns = key
        if isinstance(rows, int):
            return Vector(self.rows[rows][columns])
        return Matrix([self.rows[index][columns] for index in rows])

    def to(self, device):
        assert device in {'cpu', 'cuda'}
        return self


def fake_backend(*, outputs=None, eos=(2,), fail=None, device='cpu', template=False):
    """The model/tokenizer boundary is fake; generate_batch itself remains real."""
    state = {'tokenize': [], 'generate': [], 'templates': [], 'syncs': 0, 'resets': 0, 'inference': False}
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = 'left'
        chat_template = 'template' if template else None

        def apply_chat_template(self, messages, **kwargs):
            state['templates'].append((messages, kwargs))
            return '<user> ' + messages[0]['content'] + ' <assistant>'

        def __call__(self, prompts, **kwargs):
            state['tokenize'].append((list(prompts), kwargs))
            assert isinstance(prompts, list) and kwargs['padding'] is True
            assert kwargs['return_attention_mask'] is True and self.padding_side == 'left'
            rows = [[10 + i] * min(len(text.split()), kwargs['max_length']) for i, text in enumerate(prompts)]
            width = max(map(len, rows))
            return {'input_ids': Matrix([[0] * (width - len(row)) + row for row in rows]),
                    'attention_mask': Matrix([[0] * (width - len(row)) + [1] * len(row) for row in rows])}

        def decode(self, tokens, **kwargs):
            assert kwargs['skip_special_tokens'] is True
            return ' '.join(str(value) for value in tokens if value not in {0, 2, 3})

    def generate(**kwargs):
        assert state['inference'] is True
        state['generate'].append(kwargs)
        if fail is not None:
            raise fail
        rows = kwargs['input_ids'].rows
        appended = outputs or [[7, 2, 0, 0] for _ in rows]
        return Matrix([row + extra for row, extra in zip(rows, appended)])

    @contextmanager
    def inference_mode():
        state['inference'] = True
        try:
            yield
        finally:
            state['inference'] = False

    def synchronize():
        state['syncs'] += 1

    def reset():
        state['resets'] += 1

    backend = TransformersBackend.__new__(TransformersBackend)
    backend.config = RunConfig(backend='transformers', model='local-test', max_new_tokens=4, device=device)
    backend.device, backend.input_limit = device, 4
    backend.tokenizer = Tokenizer()
    backend.stopping_base, backend.stopping_list = object, list
    backend.torch = SimpleNamespace(inference_mode=inference_mode, cuda=SimpleNamespace(
        OutOfMemoryError=MemoryError, synchronize=synchronize, reset_peak_memory_stats=reset,
        max_memory_allocated=lambda: 123456))
    backend.model = SimpleNamespace(config=SimpleNamespace(_commit_hash='test-revision'),
                                   generation_config=SimpleNamespace(eos_token_id=list(eos)), generate=generate)
    return backend, state


def test_batch_uses_one_model_call_and_left_padding_with_real_per_row_lengths():
    backend, state = fake_backend(outputs=[[7, 2, 0, 0], [8, 9, 3, 0]], eos=(2, 3))
    results = backend.generate_batch([Sample('a', 'short', 'unused'), Sample('b', 'three word input', 'unused')])
    assert [row.text for row in results] == ['7', '8 9']
    assert [row.input_tokens for row in results] == [1, 3]
    assert [row.output_tokens for row in results] == [2, 3]
    assert len(state['tokenize']) == len(state['generate']) == 1
    assert state['generate'][0]['input_ids'].rows == [[0, 0, 10], [11, 11, 11]]
    assert state['generate'][0]['attention_mask'].rows == [[0, 0, 1], [1, 1, 1]]
    assert results[0].elapsed_s == results[1].elapsed_s
    for row in results:
        assert row.ttft_s is None
        assert row.metadata['batch_latency_s'] == row.elapsed_s
        assert row.metadata['batch_size'] == 2
        assert row.metadata['padded_input_tokens'] == 3
        assert row.metadata['batch_padded_input_tokens'] == 6
        assert row.metadata['batch_members'] == ['a', 'b']
        assert row.metadata['timing_scope'] == 'batch_tokenization_and_generation'
    assert results[0].metadata['batch_id'] == results[1].metadata['batch_id']


def test_overlong_sample_isolated_and_padding_retrimmed_for_valid_rows():
    backend, state = fake_backend(outputs=[[7, 2, 0, 0], [8, 2, 0, 0]])
    results = backend.generate_batch([Sample('a', 'short', 'unused'),
        Sample('bad', 'this input has too many words', 'unused'), Sample('b', 'two words', 'unused')])
    assert isinstance(results[0], Generation) and isinstance(results[2], Generation)
    assert results[1].code == 'input_too_long'
    assert len(state['tokenize']) == len(state['generate']) == 1
    assert state['generate'][0]['input_ids'].rows == [[0, 10], [12, 12]]
    assert state['generate'][0]['attention_mask'].rows == [[0, 1], [1, 1]]
    assert results[2].metadata['batch_members'] == ['a', 'b']
    assert results[2].metadata['batch_size'] == 2
    assert results[2].metadata['requested_batch_size'] == 3


def test_all_overlong_samples_do_not_call_model():
    backend, state = fake_backend()
    results = backend.generate_batch([Sample('a', 'one two three four five', 'unused')])
    assert [row.code for row in results] == ['input_too_long']
    assert state['generate'] == []


@pytest.mark.parametrize('failure,code', [(MemoryError('PRIVATE'), 'out_of_memory'), (RuntimeError('PRIVATE'), 'generation_error')])
def test_model_failure_marks_all_valid_rows_without_overwriting_input_errors(failure, code):
    backend, _state = fake_backend(fail=failure)
    results = backend.generate_batch([Sample('a', 'a', 'unused'), Sample('bad', 'one two three four five', 'unused'),
                                      Sample('b', 'b', 'unused')])
    assert [row.code for row in results] == [code, 'input_too_long', code]
    assert 'PRIVATE' not in repr(results)


def test_batch_records_cuda_synchronization_and_peak_memory():
    backend, state = fake_backend(device='cuda')
    result = backend.generate_batch([Sample('a', 'a', 'unused')])[0]
    assert result.metadata['peak_memory_bytes'] == 123456
    assert state['syncs'] == 2 and state['resets'] == 1


def test_chat_template_is_applied_per_sample_before_one_batch_tokenization():
    backend, state = fake_backend(template=True)
    results = backend.generate_batch([Sample('a', 'hello', 'unused'), Sample('b', 'hello world', 'unused')])
    assert all(isinstance(row, Generation) for row in results)
    assert len(state['templates']) == 2 and len(state['tokenize']) == 1
    assert state['tokenize'][0][1]['add_special_tokens'] is False
    assert all(row.metadata['prompt_format'] == 'chat_template' for row in results)


def test_empty_batch_does_no_work():
    backend, state = fake_backend()
    assert backend.generate_batch([]) == []
    assert state['tokenize'] == state['generate'] == []


def test_batch_over_thirty_two_samples_is_rejected_before_tensor_allocation():
    backend, state = fake_backend()
    results = backend.generate_batch([Sample(str(i), 'a', 'unused') for i in range(33)])
    assert len(results) == 33
    assert all(row.code == 'invalid_batch' for row in results)
    assert state['tokenize'] == state['generate'] == []


@pytest.mark.parametrize('outputs', [[], [[7]], [[], []], [[7, 8, 9, 10, 11], [7, 8, 9, 10, 11]]])
def test_malformed_model_output_fails_every_valid_row(outputs):
    backend, _state = fake_backend()
    def malformed(**kwargs):
        rows = kwargs['input_ids'].rows
        return Matrix([row + extra for row, extra in zip(rows, outputs)])
    backend.model.generate = malformed
    results = backend.generate_batch([Sample('a', 'a', 'unused'), Sample('b', 'b', 'unused')])
    assert [row.code for row in results] == ['generation_error', 'generation_error']


def test_batch_elapsed_is_not_divided_by_number_of_samples(monkeypatch):
    backend, _state = fake_backend()
    clock = iter([100.0, 104.0])
    monkeypatch.setattr('modelbench.backends.time.perf_counter', lambda: next(clock))
    results = backend.generate_batch([Sample('a', 'a', 'unused'), Sample('b', 'b', 'unused')])
    assert [row.elapsed_s for row in results] == [4.0, 4.0]


def test_batch_exceeding_deadline_returns_timeout_for_each_valid_sample(monkeypatch):
    backend, _state = fake_backend()
    clock = iter([100.0, 161.0])
    monkeypatch.setattr('modelbench.backends.time.perf_counter', lambda: next(clock))
    results = backend.generate_batch([Sample('a', 'a', 'unused'), Sample('b', 'b', 'unused')])
    assert [row.code for row in results] == ['timeout', 'timeout']


def test_missing_eos_counts_all_generated_tokens_without_guessing_padding():
    backend, _state = fake_backend(outputs=[[7, 0, 8, 9]], eos=())
    result = backend.generate_batch([Sample('a', 'a', 'unused')])[0]
    assert result.output_tokens == 4


def test_real_tiny_cpu_model_performs_one_padded_batch(tmp_path, monkeypatch):
    """No model download or GPU; optional torch extra exercises actual tensors."""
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
    backend = TransformersBackend(RunConfig(backend='transformers', model=str(tmp_path),
                                            max_new_tokens=2, device='cpu'))
    calls = []
    original_generate = backend.model.generate
    def tracked_generate(**kwargs):
        calls.append(kwargs['attention_mask'].tolist())
        return original_generate(**kwargs)
    monkeypatch.setattr(backend.model, 'generate', tracked_generate)
    try:
        results = backend.generate_batch([Sample('short', 'hello', 'unused'),
                                           Sample('long', 'hello world', 'unused')])
        assert all(isinstance(row, Generation) for row in results)
        assert [row.input_tokens for row in results] == [1, 2]
        assert all(1 <= row.output_tokens <= 2 for row in results)
        assert calls == [[[0, 1], [1, 1]]]
        assert all(row.metadata['batch_size'] == 2 for row in results)
        assert all(row.metadata['peak_memory_bytes'] is None for row in results)
    finally:
        backend.close()
