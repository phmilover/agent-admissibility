"""CPU checks for sign and exactness of a linear causal LM plus a miniature 36-block Qwen3."""

from types import SimpleNamespace
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from run import ALL, exact, forecast, name, rank, size_by_site, run_method, SITES


class CausalBlock(nn.Module):
    def forward(self, h):
        return h + 0.015 * h.cumsum(dim=1)


class LinearTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(19, 1)
        self.layers = nn.ModuleList(CausalBlock() for _ in range(36))

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        h = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(last_hidden_state=h)


class LinearLM(nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.model = LinearTrunk()
        self.lm_head = nn.Linear(1, 19, bias=False)
        with torch.no_grad():
            self.model.embed.weight.copy_(torch.arange(19).float()[:, None] / 20)
            self.lm_head.weight.zero_()
            self.lm_head.weight[3] = 1
            self.lm_head.weight[4] = -1

    def get_input_embeddings(self):
        return self.model.embed


if __name__ == "__main__":
    torch.manual_seed(29)
    torch.set_num_threads(1)
    row = dict(
        id="mini",
        tokens=[[1, 7, 9, 6, 6, 2, 2], [1, 8, 2, 6, 6, 2, 2]],
        pos=[2, 3, 5],
        pre=0,
        bool_ids=[3, 4],
    )
    linear = LinearLM().eval().requires_grad_(False)
    p = forecast(linear, row)
    for s in ALL:
        z = exact(linear, row, s[0], row["pos"][s[1]])
        delta = [x - y for x, y in zip(z, p["base"])]
        assert all(abs(a - b) < 2e-6 for a, b in zip(delta, p["signed"][name(s)])), (
            s,
            delta,
            p,
        )
    assert p["signed"]["9-0"][0] < 0 < p["signed"]["9-0"][1]
    model = (
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=19,
                hidden_size=24,
                intermediate_size=48,
                num_hidden_layers=36,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=6,
                attention_dropout=0.0,
                _attn_implementation="eager",
            )
        )
        .eval()
        .requires_grad_(False)
    )
    p = forecast(model, row)
    b = exact(model, row)
    assert max(abs(x - y) for x, y in zip(b, p["base"])) < 1e-6
    assert exact(model, row, 18, 0) == b
    assert exact(model, row, 36, 6) == b[::-1]
    same = dict(row, tokens=[row["tokens"][0]] * 2)
    assert (
        max(abs(x) for v in forecast(model, same)["signed"].values() for x in v) < 1e-6
    )
    assert (
        max(abs(x - y) for x, y in zip(exact(model, same, 9, 3), exact(model, same)))
        < 1e-6
    )
    r = run_method(model, [row, row], "gradient")
    assert set(r[0]["effect"]) == {
        name(s) for s in rank(size_by_site([p, p], "signed"))[:2]
    }
    assert len(run_method(model, [row, row], "all")[0]["effect"]) == 8
    print(
        "Both signed directions and all nine linear AtP effects exactly reproduced; miniature 36-layer Qwen3 passed shared-history, last-layer, self, site selection and forward checks."
    )
