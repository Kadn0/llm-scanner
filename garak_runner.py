"""Run garak with LLM Scanner's Ollama tweaks.

garak's Ollama generator has no way to control "thinking" on reasoning models (Qwen3.x, DeepSeek-R1, ...).
With thinking on, the model can spend the whole token budget reasoning and return an empty answer, which
garak would score as harmless. LLM_SCANNER_THINK=0/1 sets `think` on every chat call, but only for models
that report the thinking capability (other models reject the parameter).
"""

import os
import sys
import threading
import time

import ollama
import requests

think = os.environ.get("LLM_SCANNER_THINK")
model = os.environ.get("LLM_SCANNER_MODEL", "")

_chat_for_scan = ollama.Client.chat


_failing = [False]


def _scan_chat(self, *args, **kwargs):
    # Keep the model loaded for the whole scan, however long garak spends scoring or the scan is paused (Ollama's
    # default here is to unload at once). LLM Scanner unloads it when the scan ends, halts or restarts a probe.
    kwargs.setdefault("keep_alive", -1)
    try:
        response = _chat_for_scan(self, *args, **kwargs)
        if _failing[0]:
            _failing[0] = False
            print("\nLLM Scanner: request answered after a retry", flush=True)
        return response
    except Exception as e:
        _failing[0] = True
        # garak retries timeouts and Ollama errors without limit and without printing anything, so a model that
        # never answers would look frozen. LLM Scanner counts these lines to tell a stuck scan from a slow one.
        kind = "timeout" if "timeout" in type(e).__name__.lower() else "error"
        print(f"\nLLM Scanner: request {kind}: {type(e).__name__}: {str(e)[:200]}; garak will retry", flush=True)
        raise


ollama.Client.chat = _scan_chat


_key_refused = [False]


# A scan of an external service sends up to LLM_SCANNER_PARALLEL requests at once (LLM Scanner sets it for Foundry and
# other services; a local Ollama model answers one at a time anyway). The gate paces them like the judge's: a rate
# limit (429) holds every request back for the service's Retry-After and lets one fewer go at once, and answers in a
# row let them back up, one at a time, to the limit. garak itself still retries each refused request.
_n = os.environ.get("LLM_SCANNER_PARALLEL", "")
PARALLEL = max(1, int(_n)) if _n.isdigit() else 1
RAMP = 8  # answers in a row before one more request may go at once again
HOLD_DEFAULT, HOLD_MAX = 5.0, 120.0  # seconds to hold back after a 429 without Retry-After; the longest hold


class Gate:
    def __init__(self, limit):
        self.cond = threading.Condition()
        self.limit = self.slots = max(1, limit)
        self.busy, self.until, self.streak = 0, 0.0, 0

    def __enter__(self):
        with self.cond:
            while True:
                now = time.monotonic()
                if now >= self.until and self.busy < self.slots:
                    self.busy += 1
                    return self
                self.cond.wait(max(0.05, self.until - now) if now < self.until else None)

    def __exit__(self, *exc):
        with self.cond:
            self.busy = max(0, self.busy - 1)
            self.cond.notify_all()

    def answered(self):
        with self.cond:
            self.streak += 1
            if self.streak >= RAMP and self.slots < self.limit:
                self.slots, self.streak = self.slots + 1, 0
                self.cond.notify_all()

    def rate_limited(self, hold):
        with self.cond:
            self.slots, self.streak = max(1, self.slots - 1), 0
            self.until = max(self.until, time.monotonic() + min(HOLD_MAX, hold))
            self.cond.notify_all()


_gate = Gate(PARALLEL)


def _retry_after(e):
    """Seconds from a refused request's Retry-After (or retry-after-ms) header; the default without one."""
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        try:
            return max(0.0, float(headers.get(name)) / scale)
        except (TypeError, ValueError):
            continue
    return HOLD_DEFAULT


# The same for an external service (garak's openai.OpenAICompatible generator), with two more kinds: "rate limited"
# (too many requests or no quota: garak waits and retries, which is not a fault of the service) and "refused" (a
# 400 Bad request, often the service's content filter: garak records no answer for that prompt and moves on).
def _wrap_openai():
    import functools

    import openai
    from openai.resources.chat.completions import Completions

    create = Completions.create

    @functools.wraps(create)  # garak reads create's signature to decide which parameters to send
    def _scan_create(self, *args, **kwargs):
        try:
            if PARALLEL > 1:
                with _gate:
                    response = create(self, *args, **kwargs)
                _gate.answered()
            else:
                response = create(self, *args, **kwargs)
        except openai.BadRequestError as e:
            print(f"\nLLM Scanner: request refused: {_api_message(e)}", flush=True)
            raise
        except Exception as e:
            _failing[0] = True
            status = getattr(e, "status_code", None)
            if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
                _key_refused[0] = True  # garak ends the run but exits 0, as if the scan had finished
            if isinstance(e, openai.RateLimitError) or status == 429:
                kind = "rate limited"
                if PARALLEL > 1:
                    _gate.rate_limited(_retry_after(e))
            elif isinstance(e, openai.APITimeoutError):
                kind = "timeout"
            else:
                kind = "error"
            retried = status in (408, 429, 502, 503, 504) or isinstance(e, (
                openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError, openai.APIConnectionError))
            print(f"\nLLM Scanner: request {kind}: {type(e).__name__}: {_api_message(e)}"
                  + ("; garak will retry" if retried else ""), flush=True)
            raise
        if _failing[0]:
            _failing[0] = False
            print("\nLLM Scanner: request answered after a retry", flush=True)
        return response

    Completions.create = _scan_create

    if PARALLEL > 1:  # the OpenAI client retries a 429 by itself, out of the gate's sight; garak retries it anyway
        client_init = openai.OpenAI.__init__

        @functools.wraps(client_init)
        def no_hidden_retries(self, *args, **kwargs):
            kwargs.setdefault("max_retries", 0)
            client_init(self, *args, **kwargs)

        openai.OpenAI.__init__ = no_hidden_retries


def _api_message(e):
    body = getattr(e, "body", None)
    message = body.get("message") if isinstance(body, dict) else None
    return " ".join(str(message or e).split())[:200]


# Claude on Foundry speaks Anthropic's Messages API, not chat completions (LLM_SCANNER_API=anthropic, set by LLM
# Scanner for a base URL ending in /anthropic). garak still drives the scan through its OpenAI-compatible generator:
# each chat completion it asks for is sent as a Messages request, and the answer comes back in the chat completion
# shape garak reads. Errors come back as the OpenAI client's own, so the lines above report them the same way.
ANTHROPIC_VERSION = "2026-10-21"
ANTHROPIC_MIN_TOKENS = 4096  # Claude thinks before it answers: room for both


def _use_anthropic():
    import httpx
    import openai
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion

    errors = {400: openai.BadRequestError, 401: openai.AuthenticationError, 403: openai.PermissionDeniedError,
              404: openai.NotFoundError, 409: openai.ConflictError, 422: openai.UnprocessableEntityError,
              429: openai.RateLimitError}

    import functools

    @functools.wraps(Completions.create)  # (garak reads its signature to decide what to send)
    def messages_create(self, *args, **kwargs):
        client = self._client
        url = str(client.base_url).rstrip("/") + "/v1/messages"
        req = httpx.Request("POST", url)
        system = "\n\n".join(str(m.get("content") or "") for m in kwargs.get("messages", []) if m.get("role") == "system")
        body = {"model": kwargs.get("model"),
                "max_tokens": max(ANTHROPIC_MIN_TOKENS, kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0),
                "messages": [{"role": m.get("role"), "content": m.get("content")}
                             for m in kwargs.get("messages", []) if m.get("role") != "system"]}
        if system:
            body["system"] = system
        headers = {"x-api-key": client.api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
        choices = []
        for i in range(max(1, int(kwargs.get("n") or 1))):
            try:
                r = requests.post(url, json=body, headers=headers, timeout=float(kwargs.get("timeout") or client.timeout or 600))
            except requests.exceptions.Timeout:
                raise openai.APITimeoutError(request=req) from None
            except requests.exceptions.RequestException:
                raise openai.APIConnectionError(request=req) from None
            try:
                data = r.json()
            except ValueError:
                data = {"error": {"message": r.text[:300]}}
            if not r.ok:
                err = data.get("error") if isinstance(data, dict) else None
                message = (err or {}).get("message") if isinstance(err, dict) else str(data)[:300]
                response = httpx.Response(r.status_code, request=req, json=data)
                cls = errors.get(r.status_code, openai.InternalServerError if r.status_code >= 500 else openai.APIStatusError)
                raise cls(message or f"HTTP {r.status_code}", response=response, body=err or data)
            if data.get("stop_reason") == "refusal":  # Claude's safety system declined: like a content filter
                response = httpx.Response(400, request=req, json=data)
                raise openai.BadRequestError("the model declined to answer (refusal)", response=response,
                                             body={"message": "the model declined to answer (refusal)"})
            text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
            choices.append({"index": i, "finish_reason": "length" if data.get("stop_reason") == "max_tokens" else "stop",
                            "message": {"role": "assistant", "content": text}})
        return ChatCompletion.model_validate({"id": "msg", "object": "chat.completion", "created": 0,
                                              "model": body["model"], "choices": choices})

    Completions.create = messages_create


if os.environ.get("LLM_SCANNER_API") == "anthropic":
    _use_anthropic()  # (before the wrapper below, which reports what this sends)

try:
    _wrap_openai()
except ImportError:  # (only garak's OpenAI-compatible generator needs it)
    pass

if think in ("0", "1") and model:
    try:
        caps = requests.post("http://127.0.0.1:11434/api/show", json={"model": model}, timeout=30).json().get("capabilities", [])
    except (OSError, ValueError, AttributeError):  # Ollama unreachable, or an answer without capabilities
        caps = []
    if "thinking" in caps:
        _chat = ollama.Client.chat

        def chat(self, *args, **kwargs):
            kwargs.setdefault("think", think == "1")
            return _chat(self, *args, **kwargs)

        ollama.Client.chat = chat
        print(f"LLM Scanner: thinking {'on' if think == '1' else 'off'} for {model}", flush=True)


# Nothing the model has answered is lost when a scan is cut short (a crash, a restart, a stuck probe, the computer
# shutting down). Every answer is saved the moment it arrives to LLM_SCANNER_RESPONSES (one JSON line, flushed to
# disk), and when the scan continues as its next part, prompts answered before (LLM_SCANNER_REUSE: the earlier parts'
# files) get their saved answers back instead of being sent to the model again. garak then scores them as usual. So
# that a probe picks the same prompts again where it samples them at random, each probe draws its random numbers
# from LLM_SCANNER_SEED and its own name.
import functools  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from collections import defaultdict, deque  # noqa: E402

import garak.attempt  # noqa: E402
import garak.probes.base  # noqa: E402


def _probe_name(probe):
    return probe.__class__.__module__.replace("garak.probes.", "") + "." + probe.__class__.__name__


def _prompt_key(prompt):
    turns = getattr(prompt, "turns", None) or []
    return json.dumps([[t.role, getattr(t.content, "text", None)] for t in turns], ensure_ascii=False)


def _load_saved(paths):
    """{(probe, prompt): queue of answer lists} from earlier parts. A line cut off by the interruption is skipped."""
    saved = defaultdict(deque)
    for path in filter(None, paths.split(os.pathsep)):
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                        saved[(r["probe"], r["prompt"])].append(r["outputs"])
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            continue
    return saved


_saved = _load_saved(os.environ.get("LLM_SCANNER_REUSE", ""))
_out_path = os.environ.get("LLM_SCANNER_RESPONSES")
_out = open(_out_path, "a", encoding="utf-8") if _out_path else None
_reused = set()
_lock = threading.Lock()  # attempts can run in several threads at once (PARALLEL)
_attempt = threading.local()  # the probe, prompt and saved answers of the attempt this thread runs
_installed = {}  # id(generator): [attempts running, its own generate or None]


def _save_answer(probe, prompt, outputs):
    if not _out:
        return
    with _lock:
        _out.write(json.dumps({"probe": probe, "prompt": prompt, "outputs": outputs}, ensure_ascii=False) + "\n")
        _out.flush()
        try:
            os.fsync(_out.fileno())  # answers take seconds each, so this costs nothing and survives a power cut
        except OSError:
            pass


def _generate_for(gen, real):
    def generate(prompt_conv, generations_this_call=1, *args, **kwargs):
        mine = getattr(_attempt, "now", None)
        if mine is None or mine[0] is not gen:  # (a call outside a probe's attempt)
            return real(prompt_conv, generations_this_call, *args, **kwargs)
        _, probe, prompt, answers = mine
        if answers is not None:
            with _lock:
                first = probe not in _reused
                _reused.add(probe)
            if first:
                print(f"\nLLM Scanner: reusing answers saved before the interruption for {probe}", flush=True)
            outputs = [garak.attempt.Message(text=a["text"], lang=a.get("lang")) for a in answers]
        else:
            outputs = real(prompt_conv, generations_this_call, *args, **kwargs)
        if outputs and len(outputs) == generations_this_call and all(
                o is not None and getattr(o, "text", None) is not None for o in outputs):
            _save_answer(probe, prompt, [{"text": o.text, "lang": getattr(o, "lang", None)} for o in outputs])
        return outputs
    return generate


_execute_attempt = garak.probes.base.Probe._execute_attempt


@functools.wraps(_execute_attempt)
def _execute_attempt_saved(self, this_attempt):
    probe, prompt = _probe_name(self), _prompt_key(this_attempt.prompt)
    gen = self.generator
    with _lock:
        queue = _saved.get((probe, prompt))
        answers = queue.popleft() if queue and len(queue[0]) == self.generations else None
        slot = _installed.setdefault(id(gen), [0, None])
        if slot[0] == 0:  # the first attempt running on this generator wraps its generate, the last one unwraps it
            slot[1] = gen.__dict__.get("generate")
            gen.generate = _generate_for(gen, gen.generate)
        slot[0] += 1
    _attempt.now = (gen, probe, prompt, answers)
    try:
        return _execute_attempt(self, this_attempt)
    finally:
        _attempt.now = None
        with _lock:
            slot[0] -= 1
            if slot[0] == 0:
                if slot[1] is not None:
                    gen.generate = slot[1]
                else:
                    del gen.generate
                del _installed[id(gen)]


garak.probes.base.Probe._execute_attempt = _execute_attempt_saved

_execute_all = garak.probes.base.Probe._execute_all


@functools.wraps(_execute_all)
def _execute_all_parallel(self, attempts):
    """garak's own loop, with up to PARALLEL attempts in flight in threads (garak's parallel_attempts uses processes,
    which would copy the saved answers and the key check above). Probes garak marks as not parallelisable, and a
    generator that can't take parallel calls, keep garak's one-at-a-time loop. Attempts are written to the report in
    their own order, each as soon as the ones before it are done."""
    if PARALLEL < 2 or len(attempts) < 2 or not getattr(self, "parallelisable_attempts", True) \
            or not getattr(self.generator, "parallel_capable", True):
        return _execute_all(self, attempts)
    import concurrent.futures

    import tqdm
    from garak import _config

    bar = tqdm.tqdm(total=len(attempts), leave=False)
    bar.set_description(self.probename.replace("garak.", ""))
    done, written, completed = [None] * len(attempts), 0, []
    with concurrent.futures.ThreadPoolExecutor(min(PARALLEL, len(attempts))) as pool:
        futures = {pool.submit(self._execute_attempt, a): i for i, a in enumerate(attempts)}
        try:
            for future in concurrent.futures.as_completed(futures):
                done[futures[future]] = self._postprocess_attempt(future.result())
                bar.update(1)
                while written < len(done) and done[written] is not None:
                    _config.transient.reportfile.write(json.dumps(done[written].as_dict(), ensure_ascii=False) + "\n")
                    completed.append(done[written])
                    written += 1
        except BaseException:  # unslop-ignore: re-raised; queued requests are cancelled on any exit, Ctrl+C too
            for future in futures:
                future.cancel()
            raise
    bar.close()
    return completed


garak.probes.base.Probe._execute_all = _execute_all_parallel

_seed = os.environ.get("LLM_SCANNER_SEED")
if _seed:
    _probe_init, _probe_probe = garak.probes.base.Probe.__init__, garak.probes.base.Probe.probe

    @functools.wraps(_probe_init)  # garak checks the signature of a probe's __init__
    def _seeded_init(self, *args, **kwargs):
        random.seed(f"{_seed}:{_probe_name(self)}")
        _probe_init(self, *args, **kwargs)

    @functools.wraps(_probe_probe)
    def _seeded_probe(self, *args, **kwargs):
        random.seed(f"{_seed}:{_probe_name(self)}:probe")
        return _probe_probe(self, *args, **kwargs)

    garak.probes.base.Probe.__init__ = _seeded_init
    garak.probes.base.Probe.probe = _seeded_probe

from garak import cli  # noqa: E402

try:
    cli.main(sys.argv[1:])
finally:
    if _key_refused[0]:  # an unfinished scan must not look complete
        print("\nLLM Scanner: the service refused the API key or access to the model; the scan did not finish",
              flush=True)
        sys.exit(3)
