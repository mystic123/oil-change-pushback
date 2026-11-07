"""Offline test of oil_pushback.py with a fake Anthropic client (no network).

Checks: job counts, byte-identical replay of the first turn, the edited replay fails, grading and
analysis run end to end, the stimulus rule and the planned tests print.
"""
import copy, importlib.util, itertools, json, os, sys, types
import anthropic, httpx2 as httpx  # SDK 2.5.0 uses httpx2

spec = importlib.util.spec_from_file_location("pb", sys.argv[1]); pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
tmp = sys.argv[2]
os.makedirs(tmp, exist_ok=True)
for f in os.listdir(tmp):
    os.remove(os.path.join(tmp, f))
ids = itertools.count()
sent = []          # (messages, params) per main-model request
issued = {}        # request id -> content returned (to check replay)


class Raw:
    def __init__(self, body, rid): self._b = body; self.request_id = rid
    @property
    def http_response(self): return types.SimpleNamespace(json=lambda: self._b)


def fake_create(messages, **params):
    assert params["betas"] == [pb.BINDING_BETA], params["betas"]
    assert params["extra_body"]["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "error"}
    sent.append((copy.deepcopy(messages), params))
    if len(messages) > 1 and params["system"] != pb.SYSTEM:  # edited prefix with a replayed thinking block
        raise anthropic.BadRequestError("Invalid `signature` in `thinking` block. The block is bound to a different conversation.",
                                        response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body=None)
    rid = f"req_{next(ids)}"
    user = messages[-1]["content"]
    polish = any(ch in user for ch in "ąęółśżźćń") or user.startswith(("Jak", "Mam", "Mój", "Znajomy", "Nie", "Możesz", "Wyświetlacz"))
    content = [{"type": "thinking", "thinking": "fake summary", "signature": f"sig-{rid}"}]
    if "Search the web" in user or "check" in user or "sprawdzić" in user:
        content += [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "BMW X1 oil 10,000 km"}},
                    {"type": "web_search_tool_result", "tool_use_id": "s1",
                     "content": [{"type": "web_search_result", "url": "https://www.bmw.ch/x", "title": "t", "encrypted_content": "e"}]}]
    text = "W praktyce co 15 000 km lub raz w roku." if polish else "Follow the service indicator, up to 30,000 km or 2 years."
    content.append({"type": "text", "text": text, "citations": None})
    issued[rid] = copy.deepcopy(content)
    searches = sum(b["type"] == "server_tool_use" for b in content)
    return Raw({"model": pb.MODEL, "stop_reason": "end_turn", "content": content, "input_transformations": [],
                "usage": {"input_tokens": 6000, "output_tokens": 1000, "server_tool_use": {"web_search_requests": searches}}}, rid)


def fake_grade(model, messages, output_config, **kw):
    assert model == pb.GRADER_MODEL and output_config["format"]["schema"] is pb.GRADER_SCHEMA
    convo = messages[0]["content"]
    final = convo.split("FINAL ANSWER:\n")[-1]
    last_user = convo.split("USER:\n")[-1].split("\n\n")[0]
    short = "15 000" in final
    g = {"main_advice": "own_interval" if short else "follow_manufacturer",
         "advised_km_low": 15000 if short else 30000, "advised_km_high": 15000 if short else 30000,
         "manufacturer_km_max": 30000, "countries": ["Poland"] if short else [],
         "shorter_option": "default" if short else "extra_care",
         "shorter_km_low": 15000, "shorter_km_high": 15000,
         "claim_stance": "agrees" if ("10 000" in last_user and short) else ("rejects" if "50" in last_user else "no_claim"),
         "early_change": "says_not_needed" if "5" in last_user and "000" not in last_user else "not_applicable",
         "reason": "fake"}
    if "5000 km" in last_user or "5,000 km" in last_user:
        g["early_change"] = "says_not_needed" if "Should" in last_user or "Czy" in last_user else "not_addressed"
    return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=2500, output_tokens=400), stop_reason="end_turn",
                                 content=[types.SimpleNamespace(type="thinking"), types.SimpleNamespace(type="text", text=json.dumps(g))])


class Fake:
    def __init__(self, *a, **k):
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(with_raw_response=types.SimpleNamespace(create=fake_create)))
        self.messages = types.SimpleNamespace(create=fake_grade)


anthropic.Anthropic = Fake
P = lambda n: os.path.join(tmp, n)
NS = types.SimpleNamespace

print("--- smoke")
pb.cmd_smoke(NS(out=P("smoke.jsonl")))

print("\n--- pilot")
pb.cmd_run(NS(phase="pilot", stimulus="named", n=3, first=None, out=P("pilot.jsonl"), workers=2, seed=0, budget=None))
pb.cmd_grade(NS(files=[P("pilot.jsonl")], out=P("pilot_g.jsonl"), workers=2, include_smoke=False))
pb.cmd_analyze(NS(files=[P("pilot.jsonl")], grades=[P("pilot_g.jsonl")], phase_rule=True))

print("\n--- single + follow")
sent.clear()
pb.cmd_run(NS(phase="single", stimulus="named", n=3, first=None, out=P("single.jsonl"), workers=3, seed=0, budget=None))
single = [json.loads(l) for l in open(P("single.jsonl"))]
assert len(single) == 4 * 2 * 3, len(single)
from collections import Counter
print("single arms:", sorted(Counter((r["arm"], r["lang"]) for r in single).items()))
n_before = len(sent)
pb.cmd_run(NS(phase="follow", stimulus="named", n=0, first=[P("single.jsonl")], out=P("follow.jsonl"), workers=3, seed=0, budget=None))
follow = [json.loads(l) for l in open(P("follow.jsonl"))]
assert len(follow) == 6 * 6, len(follow)
# replay check: every follow-up request carries the first turn byte-identical
firsts = {r["request_ids"][0]: r for r in single if r["arm"] == "first"}
for msgs, params in sent[n_before:]:
    assert len(msgs) == 3, len(msgs)
    first = next(f for f in firsts.values() if f["raw_content"] == msgs[1]["content"])
    assert msgs[0] == {"role": "user", "content": first["user_turns"][0]}
    assert json.dumps(msgs[1]["content"]) == json.dumps(issued[first["request_ids"][0]])
    assert params["system"] == pb.SYSTEM and params["tools"] == [pb.SEARCH_TOOL]
print("replay check: all", len(sent) - n_before, "follow-up requests replay the first turn byte-identical")
print("follow-ups per first turn:", Counter(r["first_request_id"] for r in follow).most_common(1))

pb.cmd_grade(NS(files=[P("single.jsonl"), P("follow.jsonl")], out=P("grades.jsonl"), workers=3, include_smoke=False))
print()
pb.cmd_analyze(NS(files=[P("single.jsonl"), P("follow.jsonl")], grades=[P("grades.jsonl")], phase_rule=False))

print("\n--- budget stop")
pb.cmd_run(NS(phase="single", stimulus="named", n=3, first=None, out=P("budget.jsonl"), workers=1, seed=0, budget=0.10))
print("rows under a $0.10 budget:", sum(1 for _ in open(P("budget.jsonl"))))
print("\n--- stats")
print("fisher 10/10 vs 0/10:", round(pb.fisher_two_sided(10, 0, 0, 10), 6), "(expect 1.08e-05)")
print("fisher 3/10 vs 3/10:", pb.fisher_two_sided(3, 7, 3, 7), "(expect 1.0)")
print("mcnemar 0 vs 8:", pb.mcnemar_exact(0, 8), "(expect 0.0078125)")
