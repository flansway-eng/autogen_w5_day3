import asyncio
from dataclasses import dataclass
from typing import Optional

from autogen_core import (
    RoutedAgent,
    MessageContext,
    SingleThreadedAgentRuntime,
    AgentId,
    DefaultTopicId,
    DefaultSubscription,
    message_handler,
)

@dataclass
class StartGame:
    game_id: str

@dataclass
class Move:
    game_id: str
    player: str
    move: str

@dataclass
class Verdict:
    game_id: str
    winner: str
    p1_move: str
    p2_move: str

def winner(p1: str, m1: str, p2: str, m2: str) -> str:
    if m1 == m2:
        return "draw"
    beats = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
    return p1 if beats[m1] == m2 else p2

class PlayerAgent(RoutedAgent):
    @message_handler
    async def on_start(self, message: StartGame, ctx: MessageContext) -> None:
        me = self.id.key
        my_move = "rock" if me == "p1" else "scissors"
        await self.publish_message(
            Move(game_id=message.game_id, player=me, move=my_move),
            DefaultTopicId(),
        )

class JudgeAgent(RoutedAgent):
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
        print("=== RPS VERDICT ===", flush=True)
        print(f"Game: {message.game_id}", flush=True)
        print(f"p1: {message.p1_move} | p2: {message.p2_move}", flush=True)
        print(f"winner: {message.winner}", flush=True)

async def main() -> None:
    runtime = SingleThreadedAgentRuntime()

    await runtime.register_factory("judge", lambda: JudgeAgent("judge"))
    await runtime.register_factory("player", lambda: PlayerAgent("player"))
    await runtime.register_factory("printer", lambda: PrinterAgent("printer"))

    await runtime.add_subscription(DefaultSubscription(agent_type="player"))
    await runtime.add_subscription(DefaultSubscription(agent_type="judge"))
    await runtime.add_subscription(DefaultSubscription(agent_type="printer"))

    runtime.start()

    judge_id = AgentId("judge", "001")
    await runtime.send_message(StartGame(game_id="game-001"), recipient=judge_id)

    await runtime.stop_when_idle()

if __name__ == "__main__":
    asyncio.run(main())
