"""ADA — Imperial Memory Fabric facade (ICE): the unified mind interface.

Composes ADA's crystallized intelligence (MIND.md Phase 1):

  BeliefStore  — facts/procedures with calibrated confidence, two layers
                 (core = taught baby-ADA · experience = self-actualizing)
  EpisodeLog   — the autobiography: every interaction, autonoetic, append-only
  Graphiti     — relational graph store (slow curator path; best-effort on read)
  Letta        — optional stateful daemon (not needed for recall)

Pipeline surface:
    as_context(query)        → injection-ready block: beliefs (hedged by confidence)
                               + graph facts + the abstain/curiosity instruction
    learn(text, …)           → explicit teaching → CORE layer (write-verified)
    observe(said, answer, …) → the self-actualizing loop: record the episode and
                               distill experience beliefs from contact (Layer 2)
    wipe_experience()        → A/B switch: archive Layer 2 → "baby ADA"
"""

from __future__ import annotations

from typing import Any

from ada.config import ICEConfig
from ada.ice.belief_store import BeliefStore, confidence_word
from ada.ice.delegator_gateway import DelegatorGateway
from ada.ice.episodes import Distiller, EpisodeLog
from ada.ice.graphiti_client import GraphitiClient
from ada.ice.letta_client import LettaClient
from ada.representation import KnowledgeChunk

_ABSTAIN = ("Use o conhecimento acima quando for relevante. Se a informação necessária "
            "NÃO estiver acima nem for de conhecimento comum, diga honestamente que não "
            "sabe e peça para ser ensinada. Nunca invente fatos específicos.")
_ABSTAIN_EMPTY = ("=== ICE: nada relevante recuperado ===\nSe a pergunta pedir um fato "
                  "específico, uma opinião sua ou algo sobre você que você não conhece "
                  "com segurança, diga honestamente que ainda não sabe e PEÇA para ser "
                  "ensinada — termine com uma pergunta curta e curiosa de volta sobre o "
                  "assunto. Nunca invente.\n")


class MemoryFabric:
    def __init__(self, cfg: ICEConfig | None = None,
                 beliefs_path: str = "memory/ada_beliefs.json",
                 episodes_path: str = "memory/ada_episodes.jsonl") -> None:
        self.cfg = cfg or ICEConfig()
        self.gateway = DelegatorGateway(self.cfg.delegator_url, self.cfg.timeout_s)
        self.graphiti = GraphitiClient(self.cfg.graphiti_url, self.cfg.session_id,
                                       self.cfg.timeout_s)
        self.letta = LettaClient(self.cfg.letta_url, self.cfg.timeout_s)
        self.beliefs = BeliefStore(beliefs_path)
        self.episodes = EpisodeLog(episodes_path)
        self.experience_enabled = True   # Layer 2 on/off (A/B sandbox)
        self._last_recall_ids: list[str] = []   # beliefs used in the last answer
        self.last_recall_conf: float | None = None   # strongest belief recalled
        self._last_topic: str = ""   # what the previous turn was about (§correction)

    # ── read ─────────────────────────────────────────────────────────
    def recall(self, query: str, top_k: int | None = None) -> list[KnowledgeChunk]:
        k = top_k or self.cfg.top_k
        try:  # graph is best-effort — if the daemon is down, beliefs still work
            if self.cfg.use_gateway and self.gateway.health():
                return self.gateway.recall(query, k)
            return self.graphiti.search(query, k)
        except Exception:
            return []

    def as_context(self, query: str, top_k: int | None = None) -> str:
        """Hybrid recall over beliefs (+ graph), rendered with confidence hedges and
        the abstain/curiosity instruction (MIND.md §B): she may say 'não sei'."""
        k = top_k or self.cfg.top_k
        layers = ("core", "experience") if self.experience_enabled else ("core",)
        found = self.beliefs.search(query, top_k=k, layers=layers)
        self._last_recall_ids = [b["id"] for b in found]
        self.last_recall_conf = max((b["confidence"] for b in found), default=None) \
            if found else None
        chunks = self.recall(query, k)

        parts = []
        if found:
            parts.append("\n".join(
                f"- {b['text']}  (confiança: {confidence_word(b['confidence'])})"
                for b in found))
        if chunks:
            parts.append("\n---\n".join(c.as_context() for c in chunks))
        if not parts:
            return f"\n{_ABSTAIN_EMPTY}"
        body = "\n".join(parts)
        return (f"\n=== CONHECIMENTO RECUPERADO (ICE) ===\n{body}\n"
                f"=====================================\n{_ABSTAIN}\n")

    # ── teach (explicit → CORE layer) ────────────────────────────────
    def learn(self, text: str, kind: str = "auto", subject: str = "taught",
              source: str = "taught", layer: str = "core",
              asr_confidence: float | None = None) -> dict:
        """Explicit teaching — write-verified, dedup-merged, conflict-linked.
        A spoken lesson's ASR confidence scales the prior (MIND.md §E): a mumbled
        lesson is stored as a less certain belief."""
        prior = None
        if asr_confidence is not None:
            from ada.ice.belief_store import PRIORS, clamp
            prior = clamp(PRIORS.get(source, 0.5) * (0.55 + 0.45 * asr_confidence))
        res = self.beliefs.add(text, kind=kind, subject=subject, source=source,
                               layer=layer, prior=prior)
        res["store"] = "beliefs"
        if prior is not None:
            res["asr_scaled_prior"] = round(prior, 3)
        return res

    # ── observe (self-actualizing → EXPERIENCE layer) ────────────────
    def observe(self, who: str, said: str, my_answer: str = "",
                skill: str = "", my_confidence: float | None = None,
                answered_my_question: bool = False) -> dict:
        """The Layer-2 loop: record the episode; distill knowledge from contact.
        Corrections punish the beliefs just used and store the corrected fact.
        An answer to a question SHE asked (curiosity, MIND.md §B) is high-value
        contact — distilled at a boosted prior."""
        feedback = None
        distilled: list[str] = []
        if self.experience_enabled:
            if Distiller.is_correction(said):
                feedback = "correction"
                # 1) recover the corrected FACT: drop the marker, and bind a bare
                #    predicate to the topic of the turn being corrected — so
                #    "Incorreto é a cidade das árvores" after "…o que é Araras?"
                #    is stored as "Araras é a cidade das árvores", never with
                #    "Incorreto" as its subject.
                fact = Distiller.strip_correction(said)
                if fact and Distiller.is_subjectless(fact) and self._last_topic:
                    fact = Distiller.bind_subject(fact, self._last_topic)
                # 2) punish ONLY beliefs the correction actually collides with.
                #    Recall alone is NOT evidence of wrongness: it routinely
                #    returns topically-unrelated beliefs, and punishing those
                #    corroded her identity//core facts on every correction.
                for bid in self._correction_targets(fact):
                    self.beliefs.reinforce(bid, positive=False)
                # 3) store the corrected fact directly — an explicit correction is
                #    high-signal, so it does not go through the assertion heuristic
                #    (which silently drops unaccented input).
                if fact:
                    r = self.beliefs.add(fact, subject=self._last_topic or "conversa",
                                         source="experienced", layer="experience",
                                         verify=False)
                    distilled.extend(u["text"] for u in r.get("units", []))
                    if not r.get("units"):
                        distilled.append(r.get("text", fact))
            else:
                if answered_my_question:
                    feedback = "answered-my-question"
                prior = 0.75 if answered_my_question else None
                for sent in Distiller.assertions(said):
                    r = self.beliefs.add(sent, subject="conversa", source="experienced",
                                         layer="experience", verify=False, prior=prior)
                    for u in r.get("units", []):
                        distilled.append(u["text"])
                # remember what this turn was about, so a following bare-predicate
                # correction can be bound to the right subject
                topic = Distiller.topic_of(said)
                if topic:
                    self._last_topic = topic
        ep = self.episodes.record(
            who=who, said=said, my_answer=my_answer, skill=skill,
            my_recall=list(self._last_recall_ids), my_confidence=my_confidence,
            feedback=feedback, distilled=distilled)
        return {"episode": ep, "distilled": distilled, "feedback": feedback,
                "experience_enabled": self.experience_enabled}

    def _correction_targets(self, fact: str) -> list[str]:
        """Which recalled beliefs a correction may punish: only those that share
        content with the corrected claim. A correction about a city must never
        touch 'Eu sou a ADA…' just because recall happened to surface it."""
        from ada.ice.belief_store import content_tokens
        ftoks = content_tokens(fact)
        if not ftoks:
            return []
        out = []
        for bid in self._last_recall_ids:
            b = self.beliefs.get(bid)
            if b and (content_tokens(b["text"]) & ftoks):
                out.append(bid)
        return out

    def wipe_experience(self) -> dict:
        """A/B switch: archive Layer 2 (beliefs + autobiography) → baby ADA."""
        n = self.beliefs.wipe_layer("experience")
        archived = self.episodes.archive()
        return {"archived_beliefs": n, "episodes_file": archived}

    # ── write (governed, graph curator path) ─────────────────────────
    def remember(self, content: str, source: str = "knowledge",
                 metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Submit a memory candidate for curator review (never a direct write)."""
        return self.gateway.submit_candidate(content, source, metadata)

    # ── health ───────────────────────────────────────────────────────
    def health(self) -> dict[str, Any]:
        return {
            "gateway": self.gateway.health() if self.cfg.use_gateway else False,
            "graphiti": self.graphiti.health(),
            "letta": self.letta.health() if self.cfg.use_letta else False,
            "beliefs": self.beliefs.stats(),
            "episodes": self.episodes.count(),
            "experience_enabled": self.experience_enabled,
        }

    def close(self) -> None:
        self.gateway.close()
        self.graphiti.close()
        self.letta.close()
