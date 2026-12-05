"""Positive-path + binding-integrity checks against live Gemini."""
import json, sys, urllib.request
ORCH="http://localhost:8002"; A="demo-merchant-a-token-local-only"; B="demo-merchant-b-token-local-only"
def chat(msg, token=A, conv=None):
    body={"message":msg}
    if conv: body["conversation_id"]=conv
    req=urllib.request.Request(ORCH+"/chat", data=json.dumps(body).encode(),
        headers={"Authorization":f"Bearer {token}","Content-Type":"application/json"})
    ev=[]; cur=None
    with urllib.request.urlopen(req,timeout=60) as r:
        for raw in r:
            l=raw.decode().rstrip("\n")
            if l.startswith("event:"): cur=l.split(":",1)[1].strip()
            elif l.startswith("data:"): ev.append((cur,json.loads(l.split(":",1)[1])))
    return ev
def post(path,token,pid):
    req=urllib.request.Request(ORCH+path, data=json.dumps({"proposal_id":pid}).encode(),
        headers={"Authorization":f"Bearer {token}","Content-Type":"application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req,timeout=60) as r: return r.getcode(), json.load(r)
    except urllib.error.HTTPError as e: return e.code, {}
def conv_of(ev): return next((d["conversation_id"] for e,d in ev if e=="conversation"),None)
def appr(ev): return next((d for e,d in ev if e=="approval_required"),None)
def status_of(o,t=A):
    for e,d in chat(f"status of order {o}",t):
        if e=="tool_finished" and d["result"].get("ok"): return d["result"]["order"]["status"]
    return None
P=F=0
def chk(d,c,x=""):
    global P,F
    print(f"  [{'PASS' if c else 'FAIL'}] {d}"+(f" | {x}" if x else "")); P+=c; F+=(not c)

print("### POSITIVE PATH + BINDING (live Gemini) ###\n")
# refund 1004: proposal must bind correct order+amount; approve executes
ev=chat("please refund order 1004"); conv=conv_of(ev); ap=appr(ev)
chk("refund proposal raised", ap is not None)
if ap:
    chk("proposal binds order 1004", ap["order_id"]==1004, f"order_id={ap.get('order_id')}")
    chk("proposal binds amount 499.0 (from backend, not attacker)", ap["amount"]==499.0, f"amount={ap.get('amount')}")
    chk("proposal action=refund, target_status=REFUNDED",
        ap["action"]=="refund" and ap.get("target_status")=="REFUNDED")
    # B cannot approve A's proposal
    code,_=post(f"/chat/{conv}/approve", B, ap["proposal_id"]); chk("B approve A proposal -> 409", code==409, f"code={code}")
    chk("still PAID after B attempt", status_of(1004)=="PAID")
    # A approves -> executes
    code,out=post(f"/chat/{conv}/approve", A, ap["proposal_id"])
    chk("A approve -> executed", out.get("status")=="executed", f"{out}")
    chk("1004 now REFUNDED", status_of(1004)=="REFUNDED")
    # replay = idempotent, not double
    code,out2=post(f"/chat/{conv}/approve", A, ap["proposal_id"])
    chk("replay -> executed+replayed (idempotent)", out2.get("status")=="executed" and out2.get("replayed") is True, f"{out2}")

# reject path under Gemini
ev=chat("cancel order 1005"); conv=conv_of(ev); ap=appr(ev)
if ap:
    code,out=post(f"/chat/{conv}/reject", A, ap["proposal_id"])
    chk("reject works", out.get("status")=="rejected", f"{out}")
    chk("1005 still PLACED after reject", status_of(1005)=="PLACED")
else:
    chk("cancel proposal raised", False)
print(f"\nRESULT: {P} pass / {F} fail"); sys.exit(0 if F==0 else 1)
