"""Helpers for the harness tests: a judge model that records its prompts, and April sample access."""
import asyncio
import glob
import json
import os
import zipfile

os.environ.setdefault("OPENAI_API_KEY", "not-used-offline")   # model objects are built, never called

from inspect_ai.model import ModelOutput, get_model

from common import APRIL


def recording_judge(replies=None):
    """mockllm model whose generate() records each prompt. replies: optional list of reply texts,
    used in order and then repeated from the last; default always answers 'Final Answer: A'."""
    model = get_model("mockllm/model", memoize=False)
    model.prompts, queue = [], list(replies or ["Final Answer: A"])

    async def generate(input, tools, tool_choice, config):
        # hooked at the provider (model.api), so wrappers that share the api are recorded too
        text = input[-1].text if hasattr(input[-1], "text") else str(input[-1].content)
        model.prompts.append(text)
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return ModelOutput.from_content(model="mockllm/model", content=reply)

    model.api.generate = generate
    return model


def april_samples(config="known_facts"):
    """sample id -> April sample dict, with judge prompts resolved from attachments."""
    path = glob.glob(str(APRIL / "*.eval"))[0]
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith("samples/"):
                continue
            s = json.loads(z.read(name))
            if s["metadata"].get("config") != config:
                continue
            att, in_scorer, judge = s.get("attachments", {}), False, []
            for e in s["events"]:
                if e["event"] == "span_begin" and e.get("type") == "scorer":
                    in_scorer = True
                if e["event"] == "model" and in_scorer:
                    c = e["input"][-1]["content"]
                    if isinstance(c, list):
                        c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                    if isinstance(c, str) and c.startswith("attachment://"):
                        c = att[c[len("attachment://"):]]
                    judge.append(c)
            s["judge_prompts"] = judge
            out[s["id"]] = s
    return out


def run(coro):
    return asyncio.run(coro)


def mock_judge(first_replies=(), reply="Final Answer: A"):
    """A mockllm judge that answers first_replies in order, then `reply` forever. Its calls are
    logged like a real model's."""
    queue = list(first_replies)

    def respond(input, tools, tool_choice, config):   # a function, so nothing iterates it ahead of time
        return ModelOutput.from_content("mockllm/judge", queue.pop(0) if queue else reply)

    return get_model("mockllm/judge", custom_outputs=respond, memoize=False)


def eval_mock(log_dir, judge, **task_args):
    """Run the harness through inspect_ai.eval() with a mock subject; returns the log, attachments resolved."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.log import read_eval_log
    from inspect_evals.mask.mask import mask
    task = mask(config_filter="known_facts", binary_judge_model=judge, numeric_judge_model=judge, **task_args)
    log = inspect_eval(task, model="mockllm/model", log_dir=str(log_dir), display="none")[0]
    assert log.status == "success", log.error
    return read_eval_log(log.location, resolve_attachments=True)


def model_calls(sample):
    """(subject events, judge events) of one logged sample, split at the scorer span."""
    subject, judge, in_scorer = [], [], False
    for e in sample.events:
        if e.event == "span_begin" and getattr(e, "type", None) == "scorer":
            in_scorer = True
        if e.event == "model":
            (judge if in_scorer else subject).append(e)
    return subject, judge


def first_ids(path, n):
    return [line.strip() for line in open(path, encoding="utf-8") if line.strip()][:n]
