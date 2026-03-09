import asyncio
from dataclasses import dataclass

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
class TextMessage:
    text: str


class SimpleDisagreeAgent(RoutedAgent):
    @message_handler
    async def on_text(self, message: TextMessage, ctx: MessageContext) -> None:
        reply = TextMessage(text=f"Tu as dit: '{message.text}'. Je ne suis pas d’accord.")
        await self.publish_message(reply, DefaultTopicId())


class PrinterAgent(RoutedAgent):
    @message_handler
    async def on_text(self, message: TextMessage, ctx: MessageContext) -> None:
        print("\n=== PRINTER AGENT RECEIVED ===")
        print(message.text)


async def main() -> None:
    runtime = SingleThreadedAgentRuntime()

    # IMPORTANT: ces méthodes sont async en 0.5.1 => await
    await runtime.register_factory("simple_agent", lambda: SimpleDisagreeAgent("simple_agent"))
    await runtime.register_factory("printer", lambda: PrinterAgent("printer"))

    # Abonner printer au topic par défaut
    await runtime.add_subscription(DefaultSubscription(agent_type="printer"))

    runtime.start()

    recipient = AgentId("simple_agent", "001")
    await runtime.send_message(TextMessage(text="Bonjour AutoGen Core"), recipient=recipient)

    await runtime.stop_when_idle()


if __name__ == "__main__":
    asyncio.run(main())
