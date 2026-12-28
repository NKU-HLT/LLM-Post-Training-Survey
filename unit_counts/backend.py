"""RTX backend. All paths use the same prompt-only prefill and single-token graph."""
import random,base64
from collections import defaultdict
import torch
from study import CFG, MODELDIR, check, dec
from matched import forced_scores, describe, inspect_distribution
def nucleus(logits, temperature, top_p, *, trace=False):
    scaled = logits.float() / temperature
    ranked, order = scaled.sort(dim=-1, descending=True, stable=True)
    pre = ranked.softmax(-1)
    cdf = pre.cumsum(-1)
    # Include the first token reaching p. All later tokens are excluded.
    masked = ranked.clone()
    masked[..., 1:].masked_fill_(cdf[..., :-1] >= top_p, -torch.inf)
    result = (order, masked.softmax(-1), scaled)
    return (*result, pre, cdf) if trace else result


class Decoder:
    def __init__(self, model, tokenizer, cfg, eos):
        self.model = model.eval()
        self.device = model.device
        self.tok, self.cfg, self.eos = tokenizer, cfg, eos

    def distribution(self, logits, *, trace=False):
        return nucleus(logits, self.cfg["temperature"], self.cfg["top_p"], trace=trace)

def cached_attention(module, q, k, v, attention_mask, scaling, **kwargs):
    from flash_attn import flash_attn_with_kvcache
    buf, positions = attention_mask
    keys, values = buf[module.layer_idx].unbind(0)
    return flash_attn_with_kvcache(q.transpose(1, 2), keys, values, k=k.transpose(1, 2),
                                   v=v.transpose(1, 2), cache_seqlens=positions,
                                   softmax_scale=scaling), None





class Batched:
    def __init__(self, engine, batch, context):
        self.engine, self.batch, self.context = engine, batch, context
        model = engine.model
        c = model.config
        if c.model_type != "qwen2" or set(c.layer_types) != {"full_attention"}:
            raise ValueError("Only full-attention Qwen2 checkpoints are supported")
        self.cache = torch.zeros((c.num_hidden_layers, 2, batch, context, c.num_key_value_heads,
                                  c.hidden_size // c.num_attention_heads), device="cuda", dtype=model.dtype)
        self.positions = torch.ones(batch, device="cuda", dtype=torch.int32)
        self.ids = torch.zeros(batch, 1, device="cuda", dtype=torch.long)
        self.random = torch.zeros(batch, 1, device="cuda")
        self.graph = None

    def pick(self, distribution):
        order, p = distribution[:2]
        cdf = p.cumsum(-1)
        ix = torch.searchsorted(cdf, self.random * cdf[:, -1:], right=True).clamp_max(p.size(1)-1)
        self.ids.copy_(order.gather(1, ix))
        return p.gather(1, ix).log()

    def forward(self):
        model = self.engine.model
        previous = model.config._attn_implementation
        try:
            model.config._attn_implementation = "rg_kv"
            logits = model(input_ids=self.ids, position_ids=self.positions.long()[:, None],
                           attention_mask={"full_attention": (self.cache, self.positions)},
                           use_cache=False, logits_to_keep=1).logits[:, -1]
        finally:
            model.config._attn_implementation = previous
        return logits

    def step(self):
        distribution = self.engine.distribution(self.forward(), trace=True)
        lp = self.pick(distribution)
        self.positions.add_(1)
        return lp, distribution

    def capture(self):
        if self.graph is not None:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.lp, self.captured_distribution = self.step()

    def prefill(self, contexts):
        # Do not pad the histories or share generated tokens between lanes.
        lanes = defaultdict(list)
        for i, ctx in enumerate(contexts):
            lanes[tuple(ctx)].append(i)
        first = []
        lookup = [0] * self.batch
        for n, (ctx, indices) in enumerate(lanes.items()):
            ids = torch.tensor([ctx], device="cuda")
            out = self.engine.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            first.append(out.logits[0, -1])
            for i in indices:
                lookup[i] = n
            if indices[-1]-indices[0]+1 != len(indices):
                raise ValueError("Expected consecutive replica lanes")
            sl = slice(indices[0], indices[-1]+1)
            for idx, layer in enumerate(out.past_key_values.layers):
                self.cache[idx, 0, sl, :len(ctx)].copy_(layer.keys.transpose(1, 2))
                self.cache[idx, 1, sl, :len(ctx)].copy_(layer.values.transpose(1, 2))
        self.positions.copy_(torch.tensor([len(x) for x in contexts] + [0]*(self.batch-len(contexts)),
                                          device="cuda", dtype=torch.int32))
        return torch.stack(first)[torch.tensor(lookup, device="cuda")]

    def begin(self,p):
        check(0<len(p)<=self.context-self.engine.cfg['max_tokens'],'context capacity')
        self.capture()
        self.random.zero_()
        return self.engine.distribution(self.prefill([p]*self.batch),trace=True)

    def advance(self,ids):
        self.ids.copy_(ids)
        self.graph.replay()
        return self.captured_distribution

    @torch.inference_mode()
    def replay(self,p,nodes):
        results={}
        for start in range(0,len(nodes),self.batch):
            chunk=nodes[start:start+self.batch]
            jobs=[(p,x['u'],x['actions']) for x in chunk]
            seq=forced_scores(self.engine,jobs,self.batch,self.ids.device,
                              lambda contexts:self.begin(p),self.advance)
            for x,row in zip(chunk,seq,strict=True):
                results[x['key']]=row
        return results

    @torch.inference_mode()
    def root(self,p):
        dist=self.begin(p)
        pos=torch.nonzero(dist[1][0]>0).flatten()
        ids=dist[0][0,pos]
        desc=inspect_distribution(dist,ids.expand(self.batch,-1))[0].cpu().tolist()
        top=float(torch.tensor(self.engine.cfg['top_p'],dtype=torch.float32))
        # Retain pre-mask probabilities, including tokens admitted only by the other model.
        pre=torch.empty_like(dist[3][0]).scatter_(0,dist[0][0],dist[3][0])
        raw=base64.b64encode(pre.cpu().numpy().astype('<f4').tobytes()).decode('ascii')
        return {str(i):describe(v,top) for i,v in zip(ids.tolist(),desc,strict=True)},raw

    @torch.inference_mode()
    def generate(self,p,forced,seeds,skip=0):
        """One prefix per batch. skip is a test-only replay of a known random suffix."""
        n=len(seeds)
        cap=self.engine.cfg['max_tokens']
        eos=self.engine.eos
        check(0<n<=self.batch and len(set(seeds))==n,'seed width')
        check(eos not in forced and 0<=skip<=len(forced)<cap,'forced context')
        device=self.ids.device
        budget=cap-len(forced)
        dist=self.begin(p)
        for t in forced:
            dist=self.advance(torch.full_like(self.ids,t))
        streams=[random.Random(s) for s in seeds]
        noise=torch.tensor([[rng.random() for _ in range(skip+budget)][skip:] for rng in streams],
                           device=device,dtype=torch.float32).clamp_max_(1-2**-24).T.contiguous()
        seq=torch.empty((budget,n),dtype=torch.long,device=device)
        logs=torch.empty((budget,n),device=device)
        done=torch.zeros(n,dtype=torch.bool,device=device)
        for j in range(budget):
            self.random[:n,0].copy_(noise[j])
            if j==0:
                lp=self.pick(dist)
            else:
                self.graph.replay()
                lp=self.lp
            seq[j].copy_(self.ids[:n,0])
            logs[j].copy_(lp[:n,0])
            done |= seq[j]==eos
            if j%16==15 and done.all().item():
                break
        rows=[]
        for seed,ids,lp in zip(seeds,seq[:j+1].T.tolist(),logs[:j+1].T.tolist(),strict=True):
            stop=eos in ids
            k=ids.index(eos)+1 if stop else len(ids)
            full=forced+ids[:k]
            rows.append(dict(seed=seed,forced=len(forced),ids=full,logp=lp[:k],
                             text=dec(self.engine.tok,full[:-1] if stop else full),stopped=stop))
        return rows

def open_engine(name,tok,batch,context):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers import AutoModelForCausalLM
    ALL_ATTENTION_FUNCTIONS.register('rg_kv',cached_attention)
    model=AutoModelForCausalLM.from_pretrained(str(MODELDIR/name),local_files_only=True,
        dtype=torch.bfloat16,use_safetensors=True,attn_implementation='sdpa').to('cuda').eval()
    return Batched(Decoder(model,tok,CFG,CFG['eos']),batch,context)
