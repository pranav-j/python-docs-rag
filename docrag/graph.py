"""The question-answering workflow as a LangGraph StateGraph.

    START -> retrieve -> grade --sufficient--------------------> generate --answerable--> verify
                ^          |--insufficient, retries left--> rewrite                |              |--all sentences supported---------> finish -> END
                |          |                                   |                   |              |--some supported, some not-------> prune -> finish
                '----------+-----------------------------------'                   |              |--none supported, attempts left---> generate
                           '--insufficient, no retries left--> refuse -> END       '--declined--> refuse
                                                                                                  '--none supported, no attempts---> finish (disclosed) | refuse

Every loop is bounded by a counter in the state (``retries``, ``generation_attempts``), and every routing
decision also checks the request deadline, so each path ends in ``finish`` or ``refuse`` with a
``termination`` label. LangGraph's recursion limit is a last-resort backstop that the counters keep out of reach.
"""
from __future__ import annotations

import json
import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from docrag import prompts
from docrag.chunking import Chunk
from docrag.config import Settings
from docrag.grounding import (CITATION_RE, check_citations, cited_numbers, lexical_support, locate_evidence,
                              split_sentences, unknown_identifiers, unsupported_negation)
from docrag.models import LLM, Embedder, ModelTimeout
from docrag.retrieval import Retriever
from docrag.store import Index


class RAGState(TypedDict):
    # Input
    question: str                 # the user's question, unchanged
    deadline: float               # time.monotonic() value after which every router stops the request
    # Retrieval
    queries: list[str]            # search queries tried; first = the question, rewrite appends
    candidates: list[str]         # chunk ids from the latest retrieval, to be graded
    retrieved: list[str]          # every chunk id retrieved, in rank order across attempts (reported)
    retries: int                  # corrective re-retrievals taken (bounded)
    # Sufficiency
    retained: list[str]           # chunk ids the grader judged relevant; the only context generation sees
    evidence: str                 # the sentence the grader quoted as answering the question ("" if none)
    sufficient: bool | None       # the explicit sufficiency decision; None until graded
    missing: str                  # what the grader says is missing; drives the rewrite and the refusal text
    # Generation
    answerable: bool | None       # the generator's own verdict on the retained passages
    answer: str                   # draft or final answer, or the refusal text
    citations: list[str]          # chunk ids the answer cites
    bad_citations: list[int]      # cited passage numbers that do not exist (a verification failure)
    generation_attempts: int      # answers generated so far (bounded)
    # Verification
    verified: bool | None         # verification result; None if verification was never reached
    supported: list[str]          # answer sentences that passed verification
    unsupported: list[str]        # answer sentences that failed it (removed by prune, or disclosed)
    issues: list[str]             # why verification failed; fed back to the next generation and disclosed
    # Outcome
    refused: bool
    termination: str              # answered | answered_pruned | answered_unverified | refused_no_context
                                  # | refused_by_generator | refused_unverified | timeout
    trace: Annotated[list[dict[str, Any]], operator.add]  # per-node timings and decisions (observability)


@dataclass
class Services:
    settings: Settings
    index: Index
    retriever: Retriever
    llm: LLM
    embedder: Embedder


def initial_state(question: str, deadline: float) -> RAGState:
    return RAGState(
        question=question, deadline=deadline, queries=[question], candidates=[], retrieved=[], retries=0,
        retained=[], evidence="", sufficient=None, missing="", answerable=None, answer="", citations=[],
        bad_citations=[], generation_attempts=0, verified=None, supported=[], unsupported=[], issues=[],
        refused=False, termination="", trace=[],
    )


def _parse_json(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class Workflow:
    """Holds the services the nodes need and compiles the graph once."""

    def __init__(self, services: Services) -> None:
        self.s = services
        self.cfg = services.settings
        self.graph = self._build()

    # -- helpers --------------------------------------------------------------------------------
    def _chunks(self, ids: list[str]) -> list[Chunk]:
        return [self.s.index.by_id[i] for i in ids]

    def _llm(self, state: RAGState, prompt: str, schema: dict[str, Any], max_tokens: int) -> tuple[dict[str, Any], dict[str, Any]]:
        remaining = max(1.0, state["deadline"] - time.monotonic())
        out = self.s.llm.complete(prompts.SYSTEM, prompt, max_tokens=max_tokens, schema=schema,
                                  timeout_s=min(self.cfg.llm.timeout_s, remaining))
        info = {"prompt_tokens": out.prompt_tokens, "output_tokens": out.output_tokens, "llm_s": round(out.seconds, 3)}
        return _parse_json(out.text), info

    @staticmethod
    def _expired(state: RAGState) -> bool:
        return time.monotonic() > state["deadline"]

    @staticmethod
    def _timed(name: str, fn: Callable[[RAGState], dict[str, Any]]) -> Callable[[RAGState], dict[str, Any]]:
        def node(state: RAGState) -> dict[str, Any]:
            start = time.perf_counter()
            update = fn(state)
            entry = {"node": name, "seconds": round(time.perf_counter() - start, 3), **update.pop("_info", {})}
            return {**update, "trace": [entry]}
        return node

    # -- nodes ----------------------------------------------------------------------------------
    def retrieve(self, state: RAGState) -> dict[str, Any]:
        """Search with the latest query, skipping chunks already seen on an earlier attempt."""
        found = self.s.retriever.search(state["queries"][-1], k=self.cfg.retrieval.top_k,
                                        exclude=frozenset(state["retrieved"]))
        ids = [c.chunk.chunk_id for c in found]
        return {"candidates": ids, "retrieved": state["retrieved"] + ids, "_info": {"query": state["queries"][-1]}}

    def grade(self, state: RAGState) -> dict[str, Any]:
        """Explicit sufficiency decision over the new candidates plus what earlier attempts retained.

        Sufficient = the grader says the passages answer the question AND the evidence sentence it quotes
        is found in one of them. The second, deterministic condition stops the model from declaring
        sufficiency on the strength of what it already knows.
        """
        pool = list(dict.fromkeys(state["retained"] + state["candidates"]))
        chunks = self._chunks(pool)
        parsed, info = self._llm(state, prompts.grade_prompt(state["question"], chunks),
                                 prompts.GRADE_SCHEMA, self.cfg.llm.grade_max_tokens)
        numbers = {n for n in parsed.get("relevant", []) if isinstance(n, int) and 1 <= n <= len(pool)}
        evidence = str(parsed.get("evidence", "")).strip()
        found = locate_evidence(evidence, state["question"], chunks, self.cfg.graph.evidence_min_recall)
        if found is not None:
            numbers.add(found + 1)  # the passage holding the evidence is always retained
        retained = [pool[n - 1] for n in sorted(numbers)]
        sufficient = bool(parsed.get("answered")) and found is not None
        missing = str(parsed.get("missing", "")).strip()
        return {"retained": retained, "evidence": evidence if found is not None else "", "sufficient": sufficient,
                "missing": missing,
                "_info": {**info, "pool": len(pool), "retained": len(retained), "said_answered": bool(parsed.get("answered")),
                          "evidence_found": found is not None, "sufficient": sufficient}}

    def rewrite(self, state: RAGState) -> dict[str, Any]:
        """Corrective action: search again for what the grader said is missing (new chunks only, see retrieve)."""
        query = state["missing"] or state["question"]
        return {"queries": state["queries"] + [query], "retries": state["retries"] + 1, "_info": {"query": query}}

    def generate(self, state: RAGState) -> dict[str, Any]:
        """Answer from the retained passages only; a regeneration also sees why the last answer failed."""
        chunks = self._chunks(state["retained"])
        prompt = prompts.answer_prompt(state["question"], chunks, state["evidence"], state["issues"])
        parsed, info = self._llm(state, prompt, prompts.ANSWER_SCHEMA, self.cfg.llm.answer_max_tokens)
        raw = str(parsed.get("answer", ""))
        answer = CITATION_RE.sub("", raw).strip()
        numbers = list(dict.fromkeys([n for n in parsed.get("citations", []) if isinstance(n, int)] + cited_numbers(raw)))
        answerable = bool(parsed.get("answerable")) and bool(answer)
        return {"answer": answer, "answerable": answerable,
                "citations": [chunks[n - 1].chunk_id for n in numbers if 1 <= n <= len(chunks)],
                "bad_citations": [n for n in numbers if not 1 <= n <= len(chunks)],
                "generation_attempts": state["generation_attempts"] + 1, "verified": None,
                "_info": {**info, "answerable": answerable, "citations": len(numbers)}}

    def verify(self, state: RAGState) -> dict[str, Any]:
        """Check the answer against its cited passages, sentence by sentence.

        1. Answer level (deterministic): it cites at least one passage and every citation exists.
        2. Per sentence (deterministic): every code name must appear in the cited passages or the question; a
           negation must match a negated passage sentence; a sentence whose remaining words come almost entirely
           from the cited passages is accepted as is.
        3. Per sentence (LLM, if graph.llm_verify): the other sentences are judged by the model, in one call.
           With the LLM stage off (the committed default, see config.toml), those sentences are unsupported.
        """
        chunks = self._chunks(state["retained"])
        numbers = [state["retained"].index(c) + 1 for c in state["citations"]] + state["bad_citations"]
        issues = check_citations(state["answer"], numbers, len(chunks))
        cited = self._chunks(state["citations"]) or chunks
        sentences = split_sentences(state["answer"])
        verdict: dict[int, bool] = {}
        pending: list[int] = []
        for i, sentence in enumerate(sentences):
            unknown = unknown_identifiers(sentence, state["question"], cited)
            if unknown:
                verdict[i] = False
                issues.append(f"names not in the cited passages: {', '.join(unknown)} (in {sentence!r})")
            elif unsupported_negation(sentence, state["question"], cited):
                verdict[i] = False
                issues.append(f"a negation the cited passages do not make (in {sentence!r})")
            elif lexical_support(sentence, state["question"], cited) >= self.cfg.graph.lexical_support:
                verdict[i] = True
            else:
                pending.append(i)
        info: dict[str, Any] = {"sentences": len(sentences), "lexically_supported": sum(verdict.values()),
                                "sent_to_llm": len(pending)}
        if pending and self.cfg.graph.llm_verify:
            parsed, llm_info = self._llm(state, prompts.verify_prompt(state["question"], [sentences[i] for i in pending], cited),
                                         prompts.VERIFY_SCHEMA, self.cfg.llm.verify_max_tokens)
            info.update(llm_info)
            flagged = {n for n in parsed.get("unsupported", []) if isinstance(n, int)}
            for pos, i in enumerate(pending, 1):
                verdict[i] = "unsupported" in parsed and pos not in flagged
        else:
            # LLM stage off: a sentence the deterministic checks cannot accept is unsupported (never accepted silently).
            verdict.update({i: False for i in pending})
        supported = [s for i, s in enumerate(sentences) if verdict.get(i)]
        unsupported = [s for i, s in enumerate(sentences) if not verdict.get(i)]
        issues += [f"not supported by the passages: {s!r}" for s in unsupported if not any(s in x for x in issues)]
        verified = not issues
        return {"verified": verified, "supported": supported, "unsupported": unsupported, "issues": issues,
                "_info": {**info, "unsupported": len(unsupported), "verified": verified}}

    def prune(self, state: RAGState) -> dict[str, Any]:
        """Keep only the sentences verification supported; the result consists of verified sentences."""
        return {"answer": " ".join(state["supported"]), "verified": True,
                "_info": {"removed": len(state["unsupported"])}}

    def finish(self, state: RAGState) -> dict[str, Any]:
        if state["verified"]:
            termination = "answered_pruned" if state["unsupported"] else "answered"
            return {"refused": False, "termination": termination}
        note = ("\n\nWarning: this answer could not be verified against the cited documentation ("
                + "; ".join(state["issues"]) + ").")
        return {"answer": state["answer"] + note, "refused": False, "termination": "answered_unverified"}

    def refuse(self, state: RAGState) -> dict[str, Any]:
        docs = ", ".join(d.doc for d in self.s.index.documents)
        release = self.s.index.documents[0].release if self.s.index.documents else "?"
        if self._expired(state):
            reason, text = "timeout", "The request ran out of time before an answer could be produced and checked."
        elif state["verified"] is False:
            reason = "refused_unverified"
            text = ("I found related documentation but could not write an answer that it supports, so I am not "
                    "answering. Problems: " + "; ".join(state["issues"]) + ".")
        else:
            reason = "refused_by_generator" if state["sufficient"] else "refused_no_context"
            searched = "; ".join(f'"{q}"' for q in dict.fromkeys(state["queries"]))
            nearest = list(dict.fromkeys(self.s.index.by_id[i].section_path[-1] for i in state["retrieved"][:3]))
            text = (f"The documentation I hold (Python {release}: {docs}) does not cover this. I searched for {searched}"
                    + (f" and was still missing: {state['missing']}" if state["missing"] else "")
                    + (f". The closest sections were: {', '.join(nearest)}, and none of them answers the question."
                       if nearest else "."))
        return {"answer": text, "citations": [], "refused": True, "termination": reason}

    # -- routing --------------------------------------------------------------------------------
    # Routers return a decision label; the path maps in _build send each label to a node, and the labels
    # appear on the edges of the rendered graph (docs/graph.mmd).
    def route_after_grade(self, state: RAGState) -> Literal["sufficient", "retry", "give_up"]:
        if self._expired(state):
            return "give_up"
        if state["sufficient"]:
            return "sufficient"
        return "retry" if state["retries"] < self.cfg.graph.max_retrieval_retries else "give_up"

    def route_after_generate(self, state: RAGState) -> Literal["answerable", "declined"]:
        return "answerable" if state["answerable"] and not self._expired(state) else "declined"

    def route_after_verify(self, state: RAGState) -> Literal["verified", "partly_supported", "regenerate", "unverified"]:
        if state["verified"]:
            return "verified"
        answer_level_failure = any(i.startswith("the answer ") for i in state["issues"])
        if state["supported"] and not answer_level_failure:
            return "partly_supported"
        if state["generation_attempts"] < self.cfg.graph.max_generation_attempts and not self._expired(state):
            return "regenerate"
        return "unverified"  # sent to finish (disclosed) or refuse, per graph.on_unverified; see _build

    # -- assembly -------------------------------------------------------------------------------
    def _build(self):
        g = StateGraph(RAGState)
        for name in ("retrieve", "grade", "rewrite", "generate", "verify", "prune", "finish", "refuse"):
            g.add_node(name, self._timed(name, getattr(self, name)))
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.route_after_grade,
                                {"sufficient": "generate", "retry": "rewrite", "give_up": "refuse"})
        g.add_edge("rewrite", "retrieve")
        g.add_conditional_edges("generate", self.route_after_generate, {"answerable": "verify", "declined": "refuse"})
        g.add_conditional_edges("verify", self.route_after_verify,
                                {"verified": "finish", "partly_supported": "prune", "regenerate": "generate",
                                 "unverified": "finish" if self.cfg.graph.on_unverified == "disclose" else "refuse"})
        g.add_edge("prune", "finish")
        g.add_edge("finish", END)
        g.add_edge("refuse", END)
        return g.compile()

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def warm_up(self) -> None:
        """Load both models and cache the shared system prompt, so the first real question is not penalised."""
        self.s.embedder.check()
        self.s.llm.check()
        self.s.embedder.embed_query("warm-up")
        self.s.llm.complete(prompts.SYSTEM, "Task: none. Reply with {}.", max_tokens=1)

    def run(self, question: str, budget_s: float | None = None) -> RAGState:
        """Run one question to a terminal state.

        The graph is streamed so the latest state survives a model call that times out: such a run ends
        as a refusal with termination "timeout" instead of an exception. ModelUnavailable is not caught;
        the API turns it into a 503.
        """
        budget = budget_s if budget_s is not None else self.cfg.graph.deadline_s
        last: RAGState = initial_state(question, time.monotonic() + budget)
        try:
            for last in self.graph.stream(last, {"recursion_limit": self.cfg.graph.recursion_limit},
                                          stream_mode="values"):
                pass
            return last
        except ModelTimeout:
            return {**last, "answer": "The model did not respond within the time limit, so there is no answer.",
                    "citations": [], "refused": True, "termination": "timeout"}
        except GraphRecursionError:  # unreachable while the counters bound every loop; kept as a guarantee
            return {**last, "answer": "Internal error: the workflow exceeded its step limit.", "citations": [],
                    "refused": True, "termination": "error_step_limit"}
