import os
import asyncio
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

from autogen_core import (
    RoutedAgent,
    MessageContext,
    SingleThreadedAgentRuntime,
    AgentId,
    DefaultTopicId,
    DefaultSubscription,
    message_handler,
)

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._transformation.registry import get_transformer
import autogen_ext.models.openai._transformation.registry as registry_mod


# ---------- Messages ----------
@dataclass
class StartGame:
    game_id: str


@dataclass
class Move:
    game_id: str
    player: str
    move: str  # rock | paper | scissors


@dataclass
class Verdict:
    game_id: str
    winner: str
    p1_move: str
    p2_move: str


# ---------- Helper game logic ----------
def winner(p1: str, m1: str, p2: str, m2: str) -> str:
    if m1 == m2:
        return "draw"
    beats = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
    return p1 if beats[m1] == m2 else p2


# ---------- Transformer family auto-detect (no guessing) ----------
def discover_openai_families() -> list[str]:
    fams = set()
    for name in dir(registry_mod):
        try:
            val = getattr(registry_mod, name)
        except Exception:
            continue
        if isinstance(val, dict) and "openai" in val and isinstance(val["openai"], dict):
            for k in val["openai"].keys():
                fams.add(str(k))
    return sorted(fams)


def detect_supported_family(model_name: str) -> str:
    fams = discover_openai_families()
    if not fams:
        raise RuntimeError("No model families discovered in autogen-ext openai registry.")

    forced = (os.getenv("AUTOGEN_MODEL_FAMILY") or "").strip()
    if forced:
        get_transformer("openai", model_name, forced)
        return forced

    for fam in fams:
        try:
            get_transformer("openai", model_name, fam)
            return fam
        except Exception:
            continue

    raise RuntimeError(f"No compatible transformer found. Families: {fams}")


def build_deepseek_client() -> OpenAIChatCompletionClient:
    api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    base_url = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
    model = (os.getenv("DEEPSEEK_MODEL") or "deepseek-chat").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY missing")

    fam = detect_supported_family(model)
    print(f"[INFO] Using transformer family: {fam}")

    return OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        model_info={
            "family": fam,
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": False,
        },
        include_name_in_message=False,
        add_name_prefixes=True,
    )


def extract_move(text: str) -> str:
    """
    Extraction stricte du coup depuis la sortie LLM.
    Si ambigu => fallback déterministe 'rock'.
    """
    t = (text or "").lower()
    for m in ("rock", "paper", "scissors"):
        if m in t:
            return m
    return "rock"


# ---------- Agents ----------
class PlayerDetAgent(RoutedAgent):
    """
    Joueur déterministe. Ici: p1 joue 'rock'.
    """
    @message_handler
    async def on_start(self, message: StartGame, ctx: MessageContext) -> None:
        me = self.id.key  # ex: "p1"
        my_move = "rock"
        await self.publish_message(Move(game_id=message.game_id, player=me, move=my_move), DefaultTopicId())


class PlayerLLMAgent(RoutedAgent):
    """
    Joueur LLM (p2). Délègue à AssistantAgent.
    """
    def __init__(self, name: str):
        super().__init__(name)
        client = build_deepseek_client()
        self._assistant = AssistantAgent(
            name="rps_llm_player",
            model_client=client,
            system_message=(
                "You are playing Rock Paper Scissors.\n"
                "Return EXACTLY one word: rock OR paper OR scissors.\n"
                "No punctuation. No extra words."
            ),
        )

    @message_handler
    async def on_start(self, message: StartGame, ctx: MessageContext) -> None:
        me = self.id.key  # ex: "p2"
        result = await self._assistant.run(task="Choose now.")
        last_text = ""
        for m in reversed(result.messages):
            if getattr(m, "type", "") == "TextMessage" and getattr(m, "source", "") != "user":
                c = getattr(m, "content", "")
                if isinstance(c, str) and c.strip():
                    last_text = c.strip()
                    break

        my_move = extract_move(last_text)
        await self.publish_message(Move(game_id=message.game_id, player=me, move=my_move), DefaultTopicId())


class JudgeAgent(RoutedAgent):
    """
    Publie StartGame (déclenche joueurs), collecte 2 moves, publie Verdict.
    """
    def __init__(self, name: str):
        super().__init__(name)
        self._game_id: Optional[str] = None
        self._p1: Optional[str] = None
        self._p2: Optional[str] = None

    @message_handler
    async def on_start(self, message: StartGame, ctx: MessageContext) -> None:
        self._game_id = message.game_id
        self._p1 = None
        self._p2 = None
        await self.publish_message(message, DefaultTopicId())

    @message_handler
    async def on_move(self, message: Move, ctx: MessageContext) -> None:
        if self._game_id != message.game_id:
            return

        if message.player == "p1":
            self._p1 = message.move
        elif message.player == "p2":
            self._p2 = message.move

        if self._p1 and self._p2:
            w = winner("p1", self._p1, "p2", self._p2)
            await self.publish_message(
                Verdict(game_id=message.game_id, winner=w, p1_move=self._p1, p2_move=self._p2),
                DefaultTopicId(),
            )


class PrinterAgent(RoutedAgent):
    @message_handler
    async def on_verdict(self, message: Verdict, ctx: MessageContext) -> None:
        print("=== RPS VERDICT (p2=LLM) ===", flush=True)
        print(f"Game: {message.game_id}", flush=True)
        print(f"p1: {message.p1_move} | p2: {message.p2_move}", flush=True)
        print(f"winner: {message.winner}", flush=True)


async def main() -> None:
    load_dotenv(override=True)

    runtime = SingleThreadedAgentRuntime()

    await runtime.register_factory("judge", lambda: JudgeAgent("judge"))
    await runtime.register_factory("player_det", lambda: PlayerDetAgent("player_det"))
    await runtime.register_factory("player_llm", lambda: PlayerLLMAgent("player_llm"))
    await runtime.register_factory("printer", lambda: PrinterAgent("printer"))

    # Subscriptions: StartGame doit aller aux deux types de joueurs
    await runtime.add_subscription(DefaultSubscription(agent_type="player_det"))
    await runtime.add_subscription(DefaultSubscription(agent_type="player_llm"))

    # Move doit aller au juge
    await runtime.add_subscription(DefaultSubscription(agent_type="judge"))

    # Verdict doit aller au printer
    await runtime.add_subscription(DefaultSubscription(agent_type="printer"))

    runtime.start()

    # Envoyer StartGame au juge (direct)
    judge_id = AgentId("judge", "001")
    await runtime.send_message(StartGame(game_id="game-llm-001"), recipient=judge_id)

    await runtime.stop_when_idle()


if __name__ == "__main__":
    asyncio.run(main())
