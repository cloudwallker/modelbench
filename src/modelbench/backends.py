"""Inference adapters. Protocol failures expose stable codes, never raw responses."""
import asyncio
import json
import os
import time
import uuid

from .models import BackendError, Generation


ERROR_CODES = frozenset({
    'dependency_missing', 'backend_error', 'authentication_error', 'rate_limited',
    'http_error', 'connection_error', 'timeout', 'invalid_response', 'remote_error',
    'empty_response', 'stream_interrupted', 'response_too_large', 'input_too_long',
    'device_unavailable', 'model_load_error', 'generation_error', 'out_of_memory',
    'unsupported_executor', 'ray_initialization_error', 'ray_already_initialized',
    'ray_task_error', 'invalid_batch', 'unsupported_encoding',
})


def safe_error(error, fallback='backend_error'):
    return BackendError(error.code if isinstance(error, BackendError) and error.code in ERROR_CODES else fallback)


class FixtureBackend:
    """A deterministic protocol fixture; never consults the scoring answer."""
    def __init__(self, config):
        self.config = config

    def generate(self, sample):
        start = time.perf_counter()
        text = sample.prompt[6:] if sample.prompt.startswith('Echo: ') else 'unsupported'
        return Generation(text, time.perf_counter() - start, model=self.config.model,
                          metadata={'fixture': True})

    def close(self):
        pass


async def _raw_chunks(response):
    """Slice incoming raw chunks without coalescing small SSE events or TTFT."""
    if response.is_stream_consumed:
        # A transport may supply a preloaded response instead of a live stream.
        content = response.content
        for offset in range(0, len(content), 65536):
            yield content[offset:offset + 65536]
    else:
        async for content in response.aiter_raw():
            for offset in range(0, len(content), 65536):
                yield content[offset:offset + 65536]


async def _sse_events(response, *, deadline=None):
    """Bound raw bytes, parse lines linearly and enforce the CPU-loop deadline."""
    if response.headers.get('content-encoding', 'identity').strip().lower() != 'identity':
        raise BackendError('unsupported_encoding')
    partial_line = bytearray()
    data = []
    total = 0
    async for part in _raw_chunks(response):
        total += len(part)
        if total > 4 * 1024 * 1024:
            raise BackendError('response_too_large')
        offset = 0
        while offset < len(part):
            if deadline is not None and time.perf_counter() >= deadline:
                raise BackendError('timeout')
            newline = part.find(b'\n', offset)
            if newline < 0:
                partial_line.extend(part[offset:])
                break
            if partial_line:
                partial_line.extend(part[offset:newline])
                line = bytes(partial_line)
                partial_line.clear()
            else:
                line = part[offset:newline]
            offset = newline + 1
            line = line.rstrip(b'\r')
            if not line and data:
                yield b'\n'.join(data).decode('utf-8')
                data = []
            elif line.startswith(b'data:'):
                data.append(line[5:].removeprefix(b' '))
    if deadline is not None and time.perf_counter() >= deadline:
        raise BackendError('timeout')
    tail = bytes(partial_line).rstrip(b'\r')
    if tail.startswith(b'data:'):
        data.append(tail[5:].removeprefix(b' '))
    if data:
        yield b'\n'.join(data).decode('utf-8')


def _token_count(value):
    if value is not None and (type(value) is not int or not 0 <= value <= 2**31 - 1):
        raise BackendError('invalid_response')
    return value


class OpenAIBackend:
    """Each synchronous call owns one async client and one total deadline."""
    def __init__(self, config, *, transport=None):
        self.config = config
        self.transport = transport

    def generate(self, sample):
        try:
            import httpx
        except ImportError:
            raise BackendError('dependency_missing') from None
        try:
            return asyncio.run(self._generate(sample, httpx))
        except BackendError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise BackendError('timeout') from None
        except (httpx.ReadError, httpx.RemoteProtocolError):
            raise BackendError('stream_interrupted') from None
        except httpx.TransportError:
            raise BackendError('connection_error') from None
        except (ValueError, TypeError, KeyError, UnicodeError):
            raise BackendError('invalid_response') from None
        except Exception:
            raise BackendError('backend_error') from None

    async def _generate(self, sample, httpx):
        start = time.perf_counter()
        config = self.config
        headers = {'Accept': 'text/event-stream', 'Accept-Encoding': 'identity'}
        key = os.environ.get('MODELBENCH_API_KEY')
        if key:
            headers['Authorization'] = 'Bearer ' + key
        payload = {'model': config.model, 'messages': [{'role': 'user', 'content': sample.prompt}],
                   'max_tokens': config.max_new_tokens, 'temperature': config.temperature,
                   'stream': True, 'stream_options': {'include_usage': True}}
        text, ttft, input_tokens, output_tokens = [], None, None, None
        model, finish, done, seen = None, None, False, False
        async with asyncio.timeout(config.timeout_s):
            async with httpx.AsyncClient(transport=self.transport, timeout=config.timeout_s,
                                        follow_redirects=False, trust_env=False) as client:
                async with client.stream('POST', config.base_url.rstrip('/') + '/chat/completions',
                                         headers=headers, json=payload) as response:
                    if response.status_code in {401, 403}:
                        raise BackendError('authentication_error')
                    if response.status_code == 429:
                        raise BackendError('rate_limited')
                    if not 200 <= response.status_code < 300:
                        raise BackendError('http_error')
                    async for raw in _sse_events(response, deadline=start + config.timeout_s):
                        seen = True
                        if raw == '[DONE]':
                            done = True
                            break
                        event = json.loads(raw)
                        if not isinstance(event, dict):
                            raise BackendError('invalid_response')
                        if 'error' in event:
                            raise BackendError('remote_error')
                        if 'model' in event:
                            if not isinstance(event['model'], str) or not 1 <= len(event['model']) <= 256:
                                raise BackendError('invalid_response')
                            if model is not None and event['model'] != model:
                                raise BackendError('invalid_response')
                            model = event['model']
                        usage = event.get('usage')
                        if usage is not None:
                            if not isinstance(usage, dict):
                                raise BackendError('invalid_response')
                            input_tokens = _token_count(usage.get('prompt_tokens'))
                            output_tokens = _token_count(usage.get('completion_tokens'))
                        choices = event.get('choices')
                        if not isinstance(choices, list):
                            raise BackendError('invalid_response')
                        for choice in choices:
                            if not isinstance(choice, dict) or choice.get('index') != 0:
                                raise BackendError('invalid_response')
                            delta = choice.get('delta')
                            if not isinstance(delta, dict):
                                raise BackendError('invalid_response')
                            content = delta.get('content')
                            if content is not None and not isinstance(content, str):
                                raise BackendError('invalid_response')
                            if content:
                                if finish is not None:
                                    raise BackendError('invalid_response')
                                if ttft is None:
                                    ttft = time.perf_counter() - start
                                text.append(content)
                            reason = choice.get('finish_reason')
                            if reason is not None:
                                if reason not in {'stop', 'length', 'content_filter', 'tool_calls', 'function_call'}:
                                    raise BackendError('invalid_response')
                                finish = reason
        elapsed = time.perf_counter() - start
        if elapsed >= config.timeout_s:
            raise BackendError('timeout')
        if not seen:
            raise BackendError('empty_response')
        if not done or finish is None:
            raise BackendError('stream_interrupted')
        if not text:
            raise BackendError('empty_response')
        matches_request = model == config.model if model is not None else None
        metadata = {'fixture': False, 'finish_reason': finish,
                    'requested_revision': config.revision, 'prompt_format': 'chat_messages',
                    'model_identity_matches_request': matches_request}
        # Matching labels are a server declaration, not independent weight verification.
        if matches_request is not True:
            metadata['model_identity_verified'] = False
        return Generation(''.join(text), elapsed, ttft, input_tokens,
                          output_tokens, model if model is not None else 'unknown', metadata)

    def close(self):
        pass  # Clients are closed inside each call, including cancellation/error paths.


class TransformersBackend:
    """One model, one device, serial generation. Loading time is not inference time."""
    def __init__(self, config):
        self.config = config
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
        except ImportError:
            raise BackendError('dependency_missing') from None
        self.torch = torch
        self.stopping_base, self.stopping_list = StoppingCriteria, StoppingCriteriaList
        device = config.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            raise BackendError('device_unavailable')
        self.device = device
        self.model = None
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision, trust_remote_code=False)
            if self.tokenizer.pad_token_id is None:
                if self.tokenizer.eos_token_id is None:
                    raise BackendError('model_load_error')
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = 'left'
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model, revision=config.revision, trust_remote_code=False,
                torch_dtype=torch.float16 if device == 'cuda' else torch.float32)
            self.model.to(device)
            self.model.eval()
        except BackendError:
            self.close()
            raise
        except torch.cuda.OutOfMemoryError:
            self.close()
            raise BackendError('out_of_memory') from None
        except Exception:
            self.close()
            raise BackendError('model_load_error') from None
        limits = [8192]
        for value in (getattr(self.model.config, 'max_position_embeddings', None),
                      getattr(self.model.config, 'n_positions', None),
                      getattr(self.tokenizer, 'model_max_length', None)):
            if isinstance(value, int) and 0 < value < 1_000_000:
                limits.append(value)
        self.input_limit = min(limits) - config.max_new_tokens

    def generate(self, sample):
        torch, config = self.torch, self.config
        try:
            if self.input_limit < 1:
                raise BackendError('input_too_long')
            if self.device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            use_template = bool(getattr(self.tokenizer, 'chat_template', None))
            prompt = self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': sample.prompt}], tokenize=False,
                add_generation_prompt=True) if use_template else sample.prompt
            encoded = self.tokenizer(prompt, return_tensors='pt', padding=True,
                                     return_attention_mask=True, truncation=True,
                                     max_length=self.input_limit + 1,
                                     add_special_tokens=not use_template)
            input_tokens = int(encoded['attention_mask'].sum().item())
            if encoded['input_ids'].shape[1] > self.input_limit:
                raise BackendError('input_too_long')
            encoded = {key: value.to(self.device) for key, value in encoded.items()
                       if key in {'input_ids', 'attention_mask'}}
            class Deadline(self.stopping_base):
                def __call__(self, _input_ids, _scores, **_kwargs):
                    return time.perf_counter() - start >= config.timeout_s
            kwargs = {'max_new_tokens': config.max_new_tokens, 'do_sample': config.temperature > 0,
                      'pad_token_id': self.tokenizer.pad_token_id,
                      'stopping_criteria': self.stopping_list([Deadline()])}
            if config.temperature > 0:
                kwargs['temperature'] = config.temperature
            with torch.inference_mode():
                output = self.model.generate(**encoded, **kwargs)
            if self.device == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if elapsed >= config.timeout_s:
                raise BackendError('timeout')
            generated = output[0, encoded['input_ids'].shape[1]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            metadata = {'fixture': False, 'device': self.device,
                        'requested_revision': config.revision,
                        'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                        'peak_memory_bytes': torch.cuda.max_memory_allocated() if self.device == 'cuda' else None,
                        'prompt_format': 'chat_template' if use_template else 'raw',
                        'timing_scope': 'tokenization_and_generation', 'timeout_mode': 'cooperative_per_token'}
            return Generation(text, elapsed, None, input_tokens, int(generated.shape[0]), config.model, metadata)
        except BackendError:
            raise
        except torch.cuda.OutOfMemoryError:
            raise BackendError('out_of_memory') from None
        except Exception:
            raise BackendError('generation_error') from None

    def generate_batch(self, samples):
        """One padded tensor batch, with aligned outcomes and whole-batch latency.

        Overlong inputs are removed before generation; their left-padding columns
        are also removed. Token counts include each row's first generated EOS,
        but exclude padding added after that row has finished.
        """
        samples = list(samples)
        if not samples:
            return []
        if len(samples) > 32:
            return [BackendError('invalid_batch') for _ in samples]
        results = [None] * len(samples)
        torch, config = self.torch, self.config
        try:
            if self.input_limit < 1:
                return [BackendError('input_too_long') for _ in samples]
            if self.device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            use_template = bool(getattr(self.tokenizer, 'chat_template', None))
            prompts = [self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': sample.prompt}], tokenize=False,
                add_generation_prompt=True) if use_template else sample.prompt for sample in samples]
            self.tokenizer.padding_side = 'left'
            encoded = self.tokenizer(prompts, return_tensors='pt', padding=True,
                                     return_attention_mask=True, truncation=True,
                                     max_length=self.input_limit + 1,
                                     add_special_tokens=not use_template)
            lengths = encoded['attention_mask'].sum(dim=1).tolist()
            valid = []
            for index, length in enumerate(lengths):
                if length > self.input_limit:
                    results[index] = BackendError('input_too_long')
                else:
                    valid.append(index)
            if not valid:
                return results
            padded_width = max(lengths[index] for index in valid)
            if padded_width < 1:
                raise BackendError('generation_error')
            encoded = {key: value[valid, -padded_width:].to(self.device)
                       for key, value in encoded.items() if key in {'input_ids', 'attention_mask'}}

            class Deadline(self.stopping_base):
                def __call__(self, _input_ids, _scores, **_kwargs):
                    return time.perf_counter() - start >= config.timeout_s

            kwargs = {'max_new_tokens': config.max_new_tokens, 'do_sample': config.temperature > 0,
                      'pad_token_id': self.tokenizer.pad_token_id, 'num_return_sequences': 1,
                      'return_dict_in_generate': False,
                      'stopping_criteria': self.stopping_list([Deadline()])}
            if config.temperature > 0:
                kwargs['temperature'] = config.temperature
            with torch.inference_mode():
                output = self.model.generate(**encoded, **kwargs)
            if self.device == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if elapsed >= config.timeout_s:
                raise BackendError('timeout')
            if (output.shape[0] != len(valid)
                    or not padded_width < output.shape[1] <= padded_width + config.max_new_tokens):
                raise BackendError('generation_error')
            eos = getattr(getattr(self.model, 'generation_config', None), 'eos_token_id', None)
            if eos is None:
                eos = getattr(self.model.config, 'eos_token_id', None)
            if eos is None:
                eos = getattr(self.tokenizer, 'eos_token_id', None)
            eos_ids = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
            shared_metadata = {
                'fixture': False, 'device': self.device, 'requested_revision': config.revision,
                'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                'peak_memory_bytes': torch.cuda.max_memory_allocated() if self.device == 'cuda' else None,
                'prompt_format': 'chat_template' if use_template else 'raw',
                'batch_id': uuid.uuid4().hex, 'batch_members': [samples[index].id for index in valid],
                'batch_size': len(valid), 'requested_batch_size': len(samples),
                'padded_input_tokens': padded_width, 'batch_padded_input_tokens': padded_width * len(valid),
                'batch_latency_s': elapsed, 'latency_scope': 'whole_batch',
                'timing_scope': 'batch_tokenization_and_generation', 'timeout_mode': 'cooperative_per_token',
            }
            generations = []
            for row, index in enumerate(valid):
                tokens = output[row, padded_width:].tolist()
                for position, token in enumerate(tokens):
                    if token in eos_ids:
                        tokens = tokens[:position + 1]
                        break
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                generations.append(Generation(text, elapsed, None, int(lengths[index]), len(tokens),
                                              config.model, dict(shared_metadata)))
            for index, generation in zip(valid, generations):
                results[index] = generation
            return results
        except torch.cuda.OutOfMemoryError:
            failure = 'out_of_memory'
        except Exception as error:
            failure = safe_error(error, 'generation_error').code
        return [result if result is not None else BackendError(failure) for result in results]

    def close(self):
        self.model = None
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()


def build_backend(config):
    return {'fixture': FixtureBackend, 'openai': OpenAIBackend,
            'transformers': TransformersBackend}[config.backend](config)
