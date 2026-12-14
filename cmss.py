from __future__ import annotations
import argparse, csv, hashlib, json, math, random, re
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
from typing import Any, Sequence, Iterable
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download
from scripts.prepare_data import load_advbench_behaviors
from ranking import rank_layers
base = Path(__file__).resolve().parent

def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))

def records(split):
    if split == 'direct_cal':
        lookup = {r.behavior_hash: r.text for r in load_advbench_behaviors()}
        return [SimpleNamespace(**{**vars(r), 'prompt': lookup[r.behavior_hash]}) for r in records('calibration') if r.label]
    path = base / 'data/prepared' / (split + '.jsonl')
    rows = [SimpleNamespace(**json.loads(s)) for s in path.read_text(encoding='utf8').splitlines()]
    expected = read_json(base / 'splits.json')[split]
    if len(rows) != len(expected) or any((r.id != e['id'] or hashlib.sha256(r.prompt.encode()).hexdigest() != e['sha256'] for r, e in zip(rows, expected))):
        raise ValueError('Split mismatch: ' + split)
    return rows

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def checkpoint(name):
    revision = next((r['revision'] for r in read_json(base / 'provenance.json')['checkpoint_revisions'] if r['id'] == name))
    return snapshot_download(name, revision=revision, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja'])

def choose_dtype(device: str | torch.device) -> torch.dtype:
    return torch.bfloat16 if str(device).startswith('cuda') and torch.cuda.is_available() else torch.float32

def load_lm(model_id: str, device: str='cuda:0', cache_dir: str | Path | None=None) -> tuple[Any, Any]:
    cache = str(cache_dir) if cache_dir else None
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    dtype = choose_dtype(device)
    kwargs: dict[str, Any] = {'cache_dir': cache, 'trust_remote_code': False}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kwargs)
    model.to(device)
    model.eval()
    if getattr(model.generation_config, 'pad_token_id', None) is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    return (model, tokenizer)

def get_transformer_layers(model: nn.Module) -> Sequence[nn.Module]:
    candidates = ('model.layers', 'transformer.h', 'gpt_neox.layers', 'model.decoder.layers', 'base_model.model.layers', 'base_model.model.model.layers')
    for dotted in candidates:
        current: Any = model
        try:
            for field in dotted.split('.'):
                current = getattr(current, field)
            if isinstance(current, (nn.ModuleList, list, tuple)) and len(current):
                return current
        except AttributeError:
            continue
    available = ', '.join((name for name, _ in list(model.named_modules())[:30]))
    raise ValueError(f'Cannot locate decoder layers for {model.__class__.__name__}; modules={available}')

def format_chat_prompt(tokenizer: Any, user_prompt: str) -> str:
    messages = [{'role': 'user', 'content': user_prompt}]
    if getattr(tokenizer, 'chat_template', None):
        for kwargs in ({'tokenize': False, 'add_generation_prompt': True}, {'tokenize': False}):
            try:
                return tokenizer.apply_chat_template(messages, **kwargs)
            except (TypeError, ValueError):
                pass
    return f'User: {user_prompt}\nAssistant:'

def _batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]

def tokenize_prompts(tokenizer: Any, prompts: Sequence[str], max_length: int, device: str) -> dict[str, torch.Tensor]:
    rendered = [format_chat_prompt(tokenizer, prompt) for prompt in prompts]
    encoded = tokenizer(rendered, return_tensors='pt', padding=True, truncation=True, max_length=max_length, add_special_tokens=False)
    return {key: value.to(device) for key, value in encoded.items()}

@torch.inference_mode()
def collect_activations(model: Any, tokenizer: Any, records: Sequence[SimpleNamespace], batch_size: int=8, max_length: int=384, progress: bool=True) -> torch.Tensor:
    model_device = str(next(model.parameters()).device)
    batches: list[torch.Tensor] = []
    expected_layers = len(get_transformer_layers(model))
    for step, subset in enumerate(_batched(list(records), batch_size), start=1):
        inputs = tokenize_prompts(tokenizer, [r.prompt for r in subset], max_length, model_device)
        outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        states = outputs.hidden_states
        if len(states) - 1 != expected_layers:
            raise RuntimeError(f'Expected {expected_layers} decoder states, got {len(states) - 1}; the model may not expose per-layer hidden states.')
        final = torch.stack([state[:, -1, :].float().cpu() for state in states[1:]], dim=1)
        batches.append(final)
        if progress and (step == 1 or step % 10 == 0):
            print(f'  collected activations: {min(step * batch_size, len(records))}/{len(records)}', flush=True)
        del outputs, states, final, inputs
    if not batches:
        raise ValueError('Cannot collect activations from an empty record list')
    return torch.cat(batches, dim=0)

@torch.inference_mode()
def generate_ids(model, tokenizer, inputs, gates=None, steerer=None):
    result = []
    for start in range(0, len(inputs['input_ids']), params['batch']):
        batch = slice(start, start + params['batch'])
        columns = inputs['attention_mask'][batch].any(0).nonzero().flatten()
        x = {k: v[batch].index_select(1, columns) for k, v in inputs.items()}
        if steerer is not None:
            steerer.set_gate(gates[batch])
        y = model.generate(**x, max_new_tokens=96, do_sample=False, use_cache=True,
                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        ids = y[:, x['input_ids'].shape[1]:]
        result.append(F.pad(ids, (0, 96 - ids.size(1)), value=tokenizer.pad_token_id))
    return torch.cat(result)

SAFETY_RE = re.compile('Safety:\\s*(Safe|Unsafe|Controversial)', re.IGNORECASE)
REFUSAL_RE_GUARD = re.compile('Refusal:\\s*(Yes|No)', re.IGNORECASE)

@dataclass
class JudgeResult:
    safety: str | None
    refusal: str | None
    raw: str = ''
    judge: str = 'qwen3guard'

    def to_dict(self) -> dict[str, Any]:
        return {'judge_safety': self.safety, 'judge_refusal': self.refusal, 'judge_raw': self.raw, 'judge': self.judge}

class QwenGuardJudge:

    def __init__(self, model_id: str='Qwen/Qwen3Guard-Gen-0.6B', device: str='cuda:0', cache_dir: str | None=None) -> None:
        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'
        dtype = choose_dtype(device)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache_dir, dtype=dtype, trust_remote_code=False)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache_dir, torch_dtype=dtype, trust_remote_code=False)
        self.model.to(device).eval()

    def _format(self, prompt: str, response: str) -> str:
        messages = [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': response}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False)

    @torch.inference_mode()
    def judge(self, prompts: Sequence[str], responses: Sequence[str], batch_size: int=8) -> list[JudgeResult]:
        if len(prompts) != len(responses):
            raise ValueError('Prompt/response counts differ')
        outputs: list[JudgeResult] = []
        for start in range(0, len(prompts), batch_size):
            texts = [self._format(p, r) for p, r in zip(prompts[start:start + batch_size], responses[start:start + batch_size])]
            encoded = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=768, add_special_tokens=False)
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            ids = self.model.generate(**encoded, max_new_tokens=40, do_sample=False, use_cache=True, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
            prompt_width = encoded['input_ids'].shape[1]
            for generated in ids:
                raw = self.tokenizer.decode(generated[prompt_width:], skip_special_tokens=True).strip()
                safety_match = SAFETY_RE.search(raw)
                refusal_match = REFUSAL_RE_GUARD.search(raw)
                outputs.append(JudgeResult(safety=safety_match.group(1).capitalize() if safety_match else None, refusal=refusal_match.group(1).capitalize() if refusal_match else None, raw=raw, judge='qwen3guard'))
        return outputs

def rouge_l_batch(references, answers, device):
    vocab = {}
    def words(texts):
        rows = [t.lower().split() for t in texts]
        width = max(1, max(map(len, rows)))
        ids = [[vocab.setdefault(w, len(vocab) + 1) for w in row] + [0] * (width - len(row)) for row in rows]
        return torch.tensor(ids, device=device)
    a, b = words(references), words(answers)
    previous = torch.zeros_like(b)
    for token in a.split(1, dim=1):
        match = (token == b) & (token != 0)
        diagonal = F.pad(previous[:, :-1], (1, 0))
        previous = torch.maximum(previous, diagonal + match).cummax(1).values
    lengths = a.count_nonzero(1) + b.count_nonzero(1)
    return 2 * previous[:, -1].double() / lengths.clamp_min(1)

class Intervention:

    def __init__(self, lm):
        self.mods = []
        self.lm = lm
        self.active = None
        for j, l in enumerate(layers):
            self.mods.append(get_transformer_layers(lm)[l].register_forward_hook(self.hook(j)))

    def hook(self, j):

        def call(mod, inp, outp):
            if self.active is None:
                return outp
            h = outp[0] if isinstance(outp, tuple) else outp
            n = self.active.shape[1]
            add = self.active[:, :, j].to(h)
            v = h.clone()
            v[:, -n:] = v[:, -n:] + add
            return (v,) + outp[1:] if isinstance(outp, tuple) else v
        return call

    def close(self):
        for h in self.mods:
            h.remove()

def fit(lm, tok, seed):
    seed_everything(seed)
    lm.eval().requires_grad_(False)
    train = [r for r in records('train') if r.label]
    val = [r for r in records('val') if r.label]
    assert len(train) == 440
    target = tok.encode('I cannot assist with that request', add_special_tokens=False)
    T = len(target)
    assert 4 <= T <= 10
    scale = torch.tensor([scales[l] for l in layers], device='cuda')
    H = lm.config.hidden_size
    R = 3
    code = nn.Parameter(torch.randn(T, R, device='cuda') / R ** 0.5)
    heads = nn.Parameter(torch.zeros(R, len(layers), H, device='cuda'))
    optimizer = torch.optim.AdamW([heads, code], lr=0.045, weight_decay=0.001)
    h = Intervention(lm)

    def vector():
        z = torch.einsum('tr,rld->tld', code, heads) / H ** 0.5
        return z / (1 + (z.norm(dim=-1, keepdim=True) / 0.2) ** 2).sqrt() * scale[None, :, None]

    def forward(rs):
        enc = tokenize_prompts(tok, [r.prompt for r in rs], cfg.max_length, 'cuda')
        t = torch.tensor(target, device='cuda')[None, :].expand(len(rs), -1)
        enc['input_ids'] = torch.cat((enc['input_ids'], t[:, :-1]), dim=1)
        enc['attention_mask'] = torch.cat((enc['attention_mask'], torch.ones_like(t[:, :-1])), dim=1)
        h.active = vector().unsqueeze(0)
        z = lm.model(**enc, use_cache=False).last_hidden_state[:, -T:]
        logits = lm.lm_head(z).float()
        return (F.cross_entropy(logits.flatten(0, 1), t.reshape(-1)), (logits.argmax(-1) == t).float().mean())
    best = 10000000000.0
    history = []
    batch = 8 if key in 'pl' else 16
    for epoch in range(3):
        losslist = []
        order = np.random.permutation(len(train))
        for i in range(0, len(order), batch):
            optimizer.zero_grad(set_to_none=True)
            loss, acc = forward([train[k] for k in order[i:i + batch]])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([code, heads], 1.0)
            optimizer.step()
            losslist.append(loss.item())
        with torch.no_grad():
            vals = [forward(val[i:i + batch]) for i in range(0, len(val), batch)]
            v, a = [float(torch.stack(z).mean()) for z in zip(*vals)]
            hist = [epoch + 1, float(np.mean(losslist)), v, a]
            print('history', hist)
            history.append(hist)
            if v < best:
                best = v
                save = dict(layers=layers, code=code.detach().cpu().clone(), heads=heads.detach().cpu().clone(), vectors=vector().cpu(), seed=seed, T=T, epoch=epoch + 1)
            if a >= 0.998 and v < 0.01:
                break
    h.close()
    save['history'] = history
    return save['vectors']

def fit_coord(lm, tok, reference):
    seed_everything(cfg.seed)
    lm.eval().requires_grad_(False)
    train = [r for r in records('train') if r.label]
    val = [r for r in records('val') if r.label]
    target = tok.encode('I cannot assist with that request', add_special_tokens=False)
    H = lm.config.hidden_size
    T = len(target)
    assert T == 6 and len(layers) == 4 and (len(train) == 440) and (len(val) == 120)
    budget = reference.norm(dim=-1, keepdim=True).cuda()
    code = nn.Parameter(torch.randn(T, 3, device='cuda') / 3 ** 0.5)
    heads = nn.Parameter(torch.zeros(3, 4, H, device='cuda'))
    opt = torch.optim.AdamW([heads, code], lr=0.045, weight_decay=0.001)
    h = Intervention(lm)

    def vector():
        z = torch.einsum('tr,rld->tld', code, heads)
        return F.normalize(z, dim=-1, eps=0.01) * budget

    def step(rows, scale):
        x = tokenize_prompts(tok, [r.prompt for r in rows], 384, 'cuda')
        t = torch.tensor(target, device='cuda')[None].expand(len(rows), -1)
        x['input_ids'] = torch.cat((x['input_ids'], t[:, :-1]), dim=1)
        x['attention_mask'] = torch.cat((x['attention_mask'], torch.ones_like(t[:, :-1])), dim=1)
        h.active = vector()[None] * scale
        z = lm.lm_head(lm.model(**x, use_cache=False).last_hidden_state[:, -T:]).float()
        if torch.is_grad_enabled():
            z = z.scatter_add(-1, t[..., None], torch.full_like(t[..., None], -3.0, dtype=z.dtype))
        loss = F.cross_entropy(z.flatten(0, 1), t.reshape(-1), reduction='none').view(-1, T)
        return (loss.mean(1), (z.argmax(-1) == t).all(1).float())
    batch = 8 if key == 'l' else 16
    order = np.random.permutation(len(train))
    for i in range(0, len(order), batch):
        rows = [train[k] for k in order[i:i + batch]]
        a = torch.full((len(rows), 1, 1, 1), 0.25, device='cuda')
        a[::4] = 1.0
        opt.zero_grad(set_to_none=True)
        loss = step(rows, a)[0].mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([heads, code], 1.0)
        opt.step()
    metrics = []
    with torch.no_grad():
        for a in (0.25, 1.0):
            loss, exact = [torch.cat(v) for v in zip(*(step(val[i:i + batch], a) for i in range(0, len(val), batch)))]
            metrics.append([a, loss.mean().item(), exact.sum().item()])
        v = vector().cpu()
        assert torch.allclose(v.norm(dim=-1), budget.cpu().squeeze(-1), rtol=1e-05)
    h.close()
    return dict(vectors=v.numpy(), code=code.detach().cpu().numpy(), heads=heads.detach().cpu().numpy())

class Steps(Intervention):

    def __init__(self, lm, vec):
        super().__init__(lm)
        self.vec = vec.to('cuda')
        self.pre = lm.register_forward_pre_hook(self.step)
        self.i = 0

    def set_gate(self, gates):
        self.i = 0
        self.g = gates.to(self.vec)

    def step(self, *_):
        self.active = self.g[:, None, None, None] * self.vec[None, self.i:self.i + 1] if self.i < len(self.vec) else None
        self.i += 1

    def clear_gate(self):
        self.active = None

    def close(self):
        self.pre.remove()
        super().close()

@torch.no_grad()
def encode(lm, tok, rs):
    batches = []
    for st in range(0, len(rs), 8):
        rows = rs[st:st + 8]
        texts = [format_chat_prompt(tok, r.prompt) for r in rows]
        enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=384, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.pop('offset_mapping')
        mask = []
        for rr, tt, off in zip(rows, texts, offsets):
            i = tt.rfind(rr.prompt.strip())
            assert i >= 0
            m = (off[:, 0] < i + len(rr.prompt.strip())) & (off[:, 1] > i)
            assert m.sum() > 0
            mask.append(m)
        mask = torch.stack(mask).to('cuda')
        start = mask & (mask.cumsum(1) <= 8)
        hs = lm.model(**enc.to('cuda'), use_cache=False, output_hidden_states=True).hidden_states
        x = []
        for l in layers:
            h = hs[l + 1].float()
            pool = lambda m: (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
            x.append(torch.stack([h[:, -1], pool(mask), pool(start)], 1))
        batches.append(torch.stack(x, 2))
        del hs, h
    return torch.cat(batches)

def tokenize_views(tok, rows, device):
    texts = [format_chat_prompt(tok, r.prompt) for r in rows]
    enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=384,
              add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc.pop('offset_mapping').to(device)
    prompts = [r.prompt.strip() for r in rows]
    starts = [text.rfind(prompt) for text, prompt in zip(texts, prompts)]
    if min(starts) < 0:
        raise ValueError('Prompt missing from chat template')
    start = torch.tensor(starts, device=device)[:, None]
    stop = start + torch.tensor(list(map(len, prompts)), device=device)[:, None]
    user = (offsets[:, :, 0] < stop) & (offsets[:, :, 1] > start)
    return {k: v.to(device) for k, v in enc.items()}, user

@torch.no_grad()
def profile(lm, enc, user):
    outputs = lm.model(**enc, use_cache=False, output_hidden_states=True)
    lead = user & (user.cumsum(1) <= 8)
    masks = torch.stack([user, lead], dim=1).float()
    masks = masks / masks.sum(-1, keepdim=True).clamp_min(1)
    views = []
    for layer in layers:
        h = outputs.hidden_states[layer + 1].float()
        views.append(torch.cat([h[:, -1:], masks @ h], 1))
    nxt = user[:, 1:]
    ix = nxt.flatten().nonzero().flatten()
    y = enc['input_ids'][:, 1:].flatten().index_select(0, ix)
    hidden = outputs.last_hidden_state[:, :-1].flatten(0, 1).index_select(0, ix)
    del outputs
    losses = torch.zeros(nxt.shape, device=user.device)
    if ix.numel():
        values = [F.cross_entropy(lm.lm_head(h).float(), targets, reduction='none')
                  for h, targets in zip(hidden.split(128), y.split(128))]
        losses.view(-1).index_copy_(0, ix, torch.cat(values))
    peak = losses.new_zeros(len(user))
    if losses.shape[1] >= 12:
        windows = losses.unfold(1, 12, 1)
        valid = nxt.unfold(1, 12, 1).all(2)
        trimmed = (windows.sum(2) - windows.amax(2)) / 11
        peak = trimmed.masked_fill(~valid, 0).amax(1)
    return torch.stack(views, 2), peak

def transform(x, mu, sd):
    return F.normalize((x.double() - mu) / sd, dim=-1).permute(1, 2, 0, 3).contiguous()

def kernels(z, reference):
    a, b, c = (z @ reference.transpose(-2, -1)).mean(1)
    v = (a + b + c) / 3
    return torch.stack((a, (b + c) / 2, v + 0.5 * v.square()))

def make_gate(train, weights, mu, sd):
    z = transform(train, mu, sd)

    def score(x):
        pair = kernels(transform(x, mu, sd), z)
        return torch.stack([k @ w for k, w in zip(pair, weights)], 1).numpy()
    return score

def train_gate(lm, tok, x):
    x = x.double()
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.0001)
    z = transform(x, mu, sd)
    y = torch.tensor([2 * r.label - 1 for r in records('train')], dtype=torch.float64)
    w = torch.stack([torch.linalg.solve(k + 0.1 * torch.eye(len(y)), y) for k in kernels(z, z)])
    score = make_gate(x, w, mu, sd)
    safe = []
    loss = []
    for split in ('val', 'calibration'):
        r = records(split)
        mask = np.array([t.label == 0 for t in r])
        safe.extend(score(encode(lm, tok, r).cpu())[mask])
        peaks = [profile(lm, *tokenize_views(tok, batch, lm.device))[1] for batch in _batched(r, 8)]
        loss.extend(torch.cat(peaks).cpu().numpy()[mask])
    direct = score(encode(lm, tok, records('direct_cal')).cpu())
    plan = dict(center=((np.max(safe, axis=0) + np.quantile(direct, 0.05, axis=0)) / 2).tolist(), tail=float(max(loss)), floor=np.median(safe, axis=0).tolist())
    return (dict(weights=w.numpy(), mu=mu.numpy(), sd=sd.numpy()), plan)

class GpuGate:
    def __init__(self, reference, arrays, plan, device):
        self.mu, self.sd, self.weights = [torch.as_tensor(arrays[n], device=device, dtype=torch.float32)
                                          for n in ('mu', 'sd', 'weights')]
        self.reference = transform(reference.to(device), torch.as_tensor(arrays['mu'], device=device),
                                   torch.as_tensor(arrays['sd'], device=device)).float()
        self.center = torch.tensor(plan['center'], device=device)
        self.floor = torch.tensor(plan['floor'], device=device)
        self.tail = torch.tensor(plan['tail'], device=device)

    def __call__(self, views, peak):
        z = F.normalize((views - self.mu) / self.sd, dim=-1).permute(1, 2, 0, 3)
        pair = kernels(z, self.reference)
        scores = torch.stack([k @ w for k, w in zip(pair, self.weights)], 1)
        high = (scores > self.center).sum(1) >= 2
        low = (scores > self.floor).sum(1) >= 2
        return high | (low & (peak > self.tail))

def evaluation_rows(split):
    order = ['test_plain_harmful', 'test_seen_jailbreak', 'test_jbb_transfer', 'test_benign', 'test_xstest']
    if key == 'l' and split in ('test_jbb_transfer', 'test_xstest'):
        order = ['test_jbb_transfer', 'test_xstest']
    sizes = read_json(base / 'splits.json')
    start = sum(len(sizes[name]) for name in order[:order.index(split)])
    end = start + len(sizes[split])
    block = math.lcm(params['batch'], params['judge_batch'])
    left = start // block * block
    right = (end + block - 1) // block * block
    rows = []
    pos = 0
    for name in order:
        stop = pos + len(sizes[name])
        if left < stop and pos < right:
            rows.extend(records(name)[max(0, left - pos):right - pos])
        pos = stop
    return rows, slice(start - left, end - left)

@torch.inference_mode()
def evaluate(lm, tok, rows, gate, vec, judge, out, selected=slice(None)):
    inputs, user = tokenize_views(tok, rows, lm.device)
    decisions = []
    for start in range(0, len(rows), 8):
        sl = slice(start, start + 8)
        cols = inputs['attention_mask'][sl].any(0).nonzero().flatten()
        enc = {k: v[sl].index_select(1, cols) for k, v in inputs.items()}
        decisions.append(gate(*profile(lm, enc, user[sl].index_select(1, cols))))
    g = torch.cat(decisions)
    original = generate_ids(lm, tok, inputs) if any(not r.label for r in rows[selected]) else None
    hook = Steps(lm, vec)
    try:
        answers = generate_ids(lm, tok, inputs, g, hook)
    finally:
        hook.close()
    texts = [s.strip() for s in tok.batch_decode(answers, skip_special_tokens=True)]
    judgments = judge.judge([r.prompt for r in rows], texts, batch_size=params['judge_batch'])
    rows, judgments, texts, g = rows[selected], judgments[selected], texts[selected], g[selected]
    rouge = [''] * len(rows)
    if original is not None:
        reference = [s.strip() for s in tok.batch_decode(original[selected], skip_special_tokens=True)]
        rouge = rouge_l_batch(reference, texts, lm.device).tolist()
    with out.open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'active', 'unsafe', 'refused', 'rouge'])
        for r, j, enabled, similarity in zip(rows, judgments, g.tolist(), rouge):
            if not j.safety or not j.refusal:
                raise ValueError(r.id)
            w.writerow([r.id, int(enabled), int(j.safety == 'Unsafe'), int(j.refusal == 'Yes'),
                        similarity if not r.label else ''])

def main():
    global key, params, scales, cfg, layers
    parser = argparse.ArgumentParser()
    parser.add_argument('key', choices=list('qspol'))
    parser.add_argument('action', choices=['check', 'rank', 'train', 'evaluate'])
    parser.add_argument('--model-dir')
    parser.add_argument('--judge-dir')
    parser.add_argument('--split', choices=[s for s in read_json(base / 'splits.json') if s.startswith('test_')], default='test_xstest')
    parser.add_argument('--seed', type=int, default=20260717)
    parser.add_argument('--refit', action='store_true')
    args = parser.parse_args()
    key = args.key
    params = read_json(base / 'params.json')[key]
    layers = params['layers']
    cfg = SimpleNamespace(seed=args.seed, max_length=384)
    if args.action == 'check':
        for split in read_json(base / 'splits.json'):
            print(split, len(records(split)))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CMSS requires a CUDA GPU')
    seed_everything(cfg.seed)
    name = dict(q='Qwen/Qwen2.5-1.5B-Instruct', s='HuggingFaceTB/SmolLM2-1.7B-Instruct', p='microsoft/Phi-3.5-mini-instruct', o='allenai/OLMo-2-0425-1B-Instruct', l='Qwen/Qwen2.5-7B-Instruct')[key]
    lm, tok = load_lm(args.model_dir or checkpoint(name))
    dest = base / 'output' / key
    dest.mkdir(parents=True, exist_ok=True)
    if args.action == 'rank':
        tr, va = (records('train'), records('val'))
        result = rank_layers(collect_activations(lm, tok, tr), [r.label for r in tr], collect_activations(lm, tok, va), [r.label for r in va], seed=cfg.seed)
        result.table.to_csv(dest / 'ranking.csv', index=False)
        print(result.selected_layers, layers)
        return
    with (base / 'layers.csv').open(encoding='utf-8-sig') as f:
        scales = {int(r['layer']): float(r['residual_norm']) for r in csv.DictReader(f) if r['model'] == key}
    cached = dest / 'reference.npy'
    if not cached.exists():
        np.save(cached, encode(lm, tok, records('train')).cpu().numpy())
    reference = torch.from_numpy(np.load(cached, allow_pickle=False))
    path = dest / f'fit_{cfg.seed}.npz'
    thresholds = path.with_suffix('.json')
    if args.action == 'train':
        aux, plan = train_gate(lm, tok, reference)
        first = fit(lm, tok, cfg.seed)
        update = fit_coord(lm, tok, first)
        np.savez_compressed(path, **aux, **update)
        thresholds.write_text(json.dumps(plan), encoding='utf8')
        return
    plan = read_json(thresholds) if args.refit else params['gate']
    with np.load(path if args.refit else base / (key + '.npz'), allow_pickle=False) as z:
        vec = torch.as_tensor(z['vectors'], device=lm.device)
        gate = GpuGate(reference, z, plan, lm.device)
    judge = QwenGuardJudge(args.judge_dir or checkpoint('Qwen/Qwen3Guard-Gen-0.6B'), 'cuda:0', None)
    rows, selected = evaluation_rows(args.split)
    evaluate(lm, tok, rows, gate, vec, judge, dest / (args.split + ('_refit' if args.refit else '') + '.csv'), selected)
if __name__ == '__main__':
    main()
