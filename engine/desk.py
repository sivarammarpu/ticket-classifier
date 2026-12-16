"""Sends a support ticket to the right desk, in any language the text model knows."""
import functools
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO, LONGEST = "Xenova/multilingual-e5-small", 64
LABELS = ["Active Directory", "Computer-Services", "EOL", "Fileservice", "O365", "Software", "Support general"]
DESKS = [("Accounts and access", "Logins, new users, roles and servers"), ("Devices and printers", "Computers, phones, printers and scanners"), ("Retiring old machines", "Automatic end-of-life notices"),
         ("Shared files", "Access to folders and file shares"), ("Email and Office", "Outlook, Skype, calendars and mailboxes"), ("Software", "Installing, updating and fixing programs"), ("General support", "Everything else, such as staff changes")]
_LEAD = re.compile(r"\[TICKET ID\]\s*-?\s*(New Support Ticket received|A Support Ticket was forwarded to your role|New information received on closed ticket)?\s*-?")


def clean(text):
    """The mail system's own words say nothing about the problem, and long numbers are only identifiers."""
    return re.sub(r"\s+", " ", re.sub(r"\d{3,}", "0", _LEAD.sub(" ", str(text)))).strip().lower()


@functools.cache
def _parts():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    o = ort.SessionOptions()
    o.enable_cpu_mem_arena = False
    return (Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json")), ort.InferenceSession(hf_hub_download(REPO, "onnx/model_quantized.onnx"), o),
            ort.InferenceSession(str(HERE / "head.onnx"), o) if (HERE / "head.onnx").exists() else None)


@functools.cache
def report():
    return json.loads((HERE / "report.json").read_text())


def tokens(texts):
    """One row of 384 numbers for each piece of each text (texts, 64, 384), with zeros after the end."""
    tok, net, _ = _parts()
    names = {i.name for i in net.get_inputs()}
    out = np.zeros((len(texts), LONGEST, 384), np.float32)
    for i, t in enumerate(texts):  # one by one: padding changes the answers of a quantized model
        ids = tok.encode("query: " + clean(t)).ids[:LONGEST]
        feed = {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, len(ids)), np.int64), "token_type_ids": np.zeros((1, len(ids)), np.int64)}
        out[i, :len(ids)] = net.run(None, {k: v for k, v in feed.items() if k in names})[0][0]
    return out


def chances(texts):
    """A row for each ticket with the chance of each desk."""
    if not len(texts):
        return np.zeros((0, len(LABELS)))
    head, x = _parts()[2], tokens(texts)
    return np.concatenate([head.run(None, {"x": x[i:i + 64]})[0] for i in range(0, len(x), 64)])


def telling(text, most=14):
    """Which words mattered: take each one out and see how far the chosen desk falls."""
    words = str(text).split()[:60]
    if len(words) < 2:
        return []
    size = max(1, -(-len(words) // most))
    bits = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    p = chances([text] + [" ".join(bits[:i] + bits[i + 1:]) for i in range(len(bits))])
    k = int(p[0].argmax())
    return [(b, float(p[0, k] - p[i + 1, k])) for i, b in enumerate(bits)]
