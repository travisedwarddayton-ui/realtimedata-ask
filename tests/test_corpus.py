

def test_plural_query_reaches_singular_chunk():
    """A query and the chunk that answers it must not miss on one letter.

    Regression for 2026-08-07: "can an agent run a procedure?" made the assistant
    answer "the published site does not cover" a topic the site covers plainly.
    capability_lookup searched "agent run procedure"; the chunk that answers it is
    headed "Agents that carry the procedure", so only "procedure" matched, and the
    coverage gate needs more than one term out of three.
    """
    from app.corpus import Chunk, Retriever

    chunks = [
        Chunk(doc="index.html", heading="Agents that carry the procedure",
              text="Agents that carry the procedure, not just the answer. The platform "
                   "runs real operational procedures under human control."),
        Chunk(doc="index.html", heading="Something else entirely",
              text="A bitemporal corpus of tax law beside a catalogue of levers."),
    ]
    r = Retriever(chunks)
    for q in ("agent run procedure", "can an agent run a procedure",
              "agents running procedures"):
        hits = r.search(q, k=2)
        assert hits, f"no hit for {q!r}"
        assert hits[0].heading == "Agents that carry the procedure", q
