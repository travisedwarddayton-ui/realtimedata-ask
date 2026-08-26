# realtimedata-ask

The question box on realtimedata.ai, connected to the local Qwen on the 4090.

It is not a FAQ bot. It is a requirements assistant: it interviews a visitor
about the platform they want to build across four dimensions, shows its
reasoning as it works, and hands them a requirements brief that states plainly
what it does not know.

Confirmed with Travis on 2026-08-06 before any code was written:

- **Taxonomy**: the framework-graph canon, so a web interview and a discovery
  call teardown produce the same shape of model. Data = the 5 V's plus types,
  sources, processing, consumers. Information = COBIT 5 information quality, all
  15 criteria. Business = actors, outcomes, constraints. Mission = telos and
  refusals.
- **ReAct with the full trace visible**: THOUGHT, ACTION, OBSERVE stream to the
  page as they happen. This is a hard requirement, not a debug view.
- **Outcome**: on page brief, emailed copy with lead capture, sessions persisted
  to the lakehouse.
- **Exposure**: build and prove it, then confirm before anything goes public.

## Went public 2026-08-06 23:1x

Travis confirmed exposure, so the whole path is live:

| piece | state |
|---|---|
| `vllm-chat` qwen3-30b :8000 | enabled at boot, `wait-for-vram.sh` guard added |
| `realtimedata-ask` :8145 | unit installed, enabled at boot |
| `cloudflared-realtimedata-ask` | tunnel `f8e23089`, enabled at boot |
| `ask.realtimedata.ai` | proxied CNAME to the tunnel |
| `realtimedata.ai` | deployed to Firebase `realtimedata-ai` |

Verified from the public internet, not just loopback: session created over
HTTPS, `/ask` streamed a real THOUGHT / ACTION / OBSERVE trace with slots
recorded, and CORS answered 200 for `https://realtimedata.ai` while rejecting an
unlisted origin with 400.

Two things worth knowing about the shape of this:

**The tunnel token is not in the unit file.** The other three cloudflared units
on this box carry the token inline in `ExecStart`, which puts a working
credential in a 0644 unit and in `systemctl show` output for any local user.
This one reads it from a 0600 root-owned `EnvironmentFile`. Same run pattern,
`--protocol http2` like the others (QUIC fails on this box and leaves the tunnel
registered but serving nothing).

**vLLM lost a boot race and that is what had the model down.** On the 2026-08-06
reboot it started at 22:25:45 and sized its KV cache at 22:26:16 while something
else still held ~18 GB of VRAM, dying with `2.25 GiB KV cache is needed, which is
larger than the available KV cache memory (1.66 GiB)`. The card was fully free 15
seconds later. Nothing was misconfigured, it simply asked too early. The unit is
deliberately `Restart=no` because the gpu-swap service kills it when it needs the
card, so auto-restart would fight that; instead `ExecStartPre=wait-for-vram.sh`
waits for 20 GB free and exits 0 on timeout, so an occupied card behaves exactly
as before. Without this the box reboots with the question box dead, and the
failure is silent: the API degrades to the human handoff by design rather than
erroring, so nothing looks broken.

## Shape

```
  browser (realtimedata.ai)
     |  POST /session, POST /ask (SSE over fetch), POST /brief
     v
  cloudflared  ->  127.0.0.1:8145  realtimedata-ask (FastAPI)
                        |
                        |  LangGraph turn
                        |     ingest -> capture -> reason -> (act -> reason)* -> respond -> persist
                        |
                        +--> 127.0.0.1:8000/v1  vLLM, qwen3-30b
                        +--> Deathstar-Lakehouse / RealtimeData
                        +--> Proton Bridge SMTP 127.0.0.1:1025 (off by default)
```

### Modules, one owner each

| file | owns |
| --- | --- |
| `app/taxonomy.py` | the four dimensions and 33 slots. Single source of truth. Nothing else may define, rename or subset them. |
| `app/state.py` | the session and the requirements model, including what coverage means |
| `app/capture.py` | extracting requirements from what the visitor said, and refusing to invent |
| `app/react_graph.py` | the LangGraph loop and every visible event |
| `app/react_parser.py` | incremental parsing of the ReAct wire format so thinking can stream |
| `app/tools.py` | the action space. Observations for the visitor, directives for the model |
| `app/corpus.py` | grounded capability claims, built from the published site copy |
| `app/brief.py` | deterministic assembly of the brief |
| `app/voice.py` | house style for every outbound string. One place, not five |
| `app/store.py` | idempotent persistence to the lakehouse |
| `app/ratelimit.py`, `app/sessions.py` | the guards in front of one GPU |
| `app/main.py` | HTTP transport only. Knows nothing about the model or the taxonomy |

## Against the eight hard rules

1. **Idempotency**. Every lakehouse write is a `merge_insert` on a deterministic
   key, so replaying a session converges rather than duplicating. Recording the
   same slot twice updates it. `etl/catalog.py` and `scripts/add_ask_subdomain.py`
   are no ops on a second run.
2. **Scalability**. Streaming end to end, a global concurrency gate in front of
   the GPU, per client sliding window rate limits, bounded session registry with
   TTL eviction, hard input cap. Load beyond capacity gets a clean busy answer,
   never a queue that eats the box.
3. **Modularity**. Data decoupled from logic; the transport knows nothing about
   the model; the graph knows nothing about SSE; the taxonomy has exactly one
   definition that the prompts, tools, brief and catalog all read from.
4. **LangGraph first**. A real graph with a capture node, a bounded reason and
   act loop, a repair path, and persistence as a node rather than a side effect.
5. **No bandaids**. The failures below were fixed at the root, in the one module
   that owns the concern.
6. **Security**. Origin allowlist, loopback bind so only cloudflared reaches it,
   unguessable session ids so no visitor sees another's model, salted ip hash
   rather than raw addresses, slot names constrained at the decoder so a
   hallucinated slot cannot exist, tool arguments validated before any write,
   no arbitrary model passthrough, systemd hardening in the unit.
7. **Operationalisation**. `/healthz` reports model reachability, corpus size
   and live sessions. Unit file with restart and memory ceiling. Structured
   logs. Fails closed to a human every time.
8. **Microservice**. Its own repo, own venv, own port, own tenant, and an HTTP
   contract the site depends on rather than internals.

## What broke while building it, and why the fix is where it is

These were found by driving the live model, not by reasoning about it.

**The model forgot to record what it had just been told.** One prompt asked it
to both extract requirements and decide the next question. It reasoned well
about the next question and dropped the answer it had just been given. Fixed by
giving extraction its own node (`capture.py`) with a decoder constrained to the
taxonomy enum. A requirement given and not captured is data loss, and prompt
emphasis is not a control for that.

**The model recorded the taxonomy's own probe text as the visitor's answer.**
Given the probes in its prompt, it wrote "who decides a record is wrong, and how
they find out" into the veracity slot as if the visitor had said it. Fixed at
the root by removing probe text from the capture prompt entirely, plus an echo
guard as a second line of defence.

**The model supplied a whole plausible data estate from industry knowledge.**
From one vague sentence it produced sources, types, processing and consumers,
correctly labelled inferred, which still read back as if the visitor had said
them. Fixed with a grounding gate: an inferred value must be mostly built from
words the visitor actually used, and a stated value must at least anchor in
them. Five character stemming was too blunt and collided "specialty" with
"specific", so it is six.

**Coverage was inflated by the assistant's own guesses.** An inferred slot
counted as filled, so the interview stopped asking. Now only what the visitor
stated counts towards the percentage; inferred slots stay open and are pushed
back for confirmation. This is the metric reporting the condition rather than a
proxy for it.

**Cleaning each streamed fragment glued the words together.** `clean()` ends in
`strip()`, so every delta lost its edge spaces and the page showed
"They'vedescribeda goal". Fixed by transforming the whole section body inside
the parser rather than the fragment, and withholding trailing whitespace so the
emitted prefix can never be rewritten.

**A prose reply was silently dropped.** When the model answered without the
ReAct markers, the parser emitted nothing and the reply never reached the
browser. Now there is one bounded repair call, and any reply that was not
streamed is streamed by the respond node.

**The model looped on one tool.** It called `pick_next_slot` up to six times per
turn, reading the same answer back to itself and burning the budget. Fixed with
a directive on the tool result plus a repeat guard that forces it to speak.

**The homepage handler never fired.** The site's script is one long IIFE and the
carousel declares `function start()`, which hoisted over this module's `start`
and swallowed every submit with no console error. Renaming would have fixed the
instance; the session code now lives in its own IIFE, which fixes the class.

## Data

Tenant `RealtimeData` in Deathstar-Lakehouse. Read `re_catalog` first, it is the
map and it is generated from the live schema.

```
.venv/bin/python etl/catalog.py     # regenerate after any schema change
cd /mnt/projects/Deathstar-Lakehouse
.venv/bin/python lakehouse.py RealtimeData "SELECT * FROM re_catalog"
```

`ask_requirements.status` is `confirmed`, `proposed` or `gap`. Gap rows are
written deliberately for core slots that were never reached, so a row count is
not an answer count. Filter `status='confirmed'`.

`ask_contacts` is the contact form on the homepage. Before it existed the whole
site ended in a `mailto:`, which leaves no record of anyone who wrote, and
`ask_leads` only ever fills when a visitor finishes the interview and asks for
the brief, which nobody had done. The key is the enquiry itself,
sha256(email|organisation|message) truncated to 32, so a double click converges
on one row, and the first 8 characters are the reference the visitor is shown.

    .venv/bin/python scripts/leads.py            # the last 20, newest first
    .venv/bin/python scripts/leads.py --ref 02c1 # one of them in full

## Contact capture

`POST /contact` takes name, email, organisation and message, writes the row, and
best effort emails the studio. The order matters: the lakehouse write is what
makes it a lead, the email is only how the studio hears about it quickly. A
store that fails answers 503 rather than a cheerful 200, because a lead that was
never written is a lead that was lost. Bots are absorbed by a honeypot field
that a person never sees, and by the same per fingerprint sliding window the
interview uses.

Mail goes through the local Proton Bridge, logged in as the account and sending
as the custom domain address. The password is not copied into the service env:
`ASK_SMTP_PASS_FILE` points at the one file on the box that already holds it.

Proton rewrites `Reply-To` to the sending address on the way out, verified on
this account, so hitting reply on a notification answers the studio and not the
visitor. The visitor address is therefore in the subject line and in the closing
line of the body, and the body says plainly what reply does.

Inbound to `travis.dayton@realtimedata.ai` is Sieve routed to
`Folders/RealTimeData`, not INBOX, so a notification is not in the inbox and was
not lost.

## Running it

```
.venv/bin/python -m pytest -q                       # 129 tests
bash scripts/make_env.sh                            # one time, generates the salt
sudo systemd-run --unit=realtimedata-ask --uid=deathstar \
  --working-directory=/mnt/projects/dev/realtimedata-ask \
  --property=EnvironmentFile=/home/deathstar/.config/realtimedata-ask/env \
  --property=Restart=always \
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8145
```

A transient unit needs no `daemon-reload` and survives the shell, but not a
reboot. `systemd/install.sh` installs the persistent unit and is deliberately
interactive, because `daemon-reload` revokes `--gpus` from running containers and
`hhem-gate` holds a GPU on this box.

## Going live, when Travis says so

1. `.venv/bin/python scripts/add_ask_subdomain.py --apply`
   Adds `ask.realtimedata.ai` to the existing `apostles` tunnel and creates the
   proxied CNAME. Both halves, idempotent.
2. `bash systemd/install.sh` for a unit that survives reboot.
3. Deploy the site from its branch.
4. Optional: set `ASK_EMAIL=1` once the Bridge account for the from address is
   confirmed. Until then the brief renders on the page and the lead is stored,
   and the send is reported honestly as disabled rather than pretended.

Nothing in step 1 or 3 has been done. The endpoint is not public.
