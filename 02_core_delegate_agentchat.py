import os
import asyncio
from dataclasses import dataclass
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


# ---------- Message ----------
@dataclass
class TextMessage:
    text: str


# ---------- Helper: detect a working transformer family (no guessing) ----------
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

    # Optional pin via env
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
    )


# ---------- Agents ----------
class LLMDelegateAgent(RoutedAgent):
    """
    Agent AutoGen Core qui délègue la réponse à un AssistantAgent (AgentChat).
    Il publie ensuite la réponse sur DefaultTopicId().
    """
    def __init__(self, name: str):
        super().__init__(name)
        client = build_deepseek_client()
        self._assistant = AssistantAgent(
            name="delegate_assistant",
            model_client=client,
            system_message="Réponds en français en 2 phrases maximum.",
        )

    @message_handler
    async def on_text(self, message: TextMessage, ctx: MessageContext) -> None:
        result = await self._assistant.run(task=message.text)

        # Extraire le dernier message texte (source != user)
        last_text = None
        for m in reversed(result.messages):
            if getattr(m, "type", "") == "TextMessage" and getattr(m, "source", "") != "user":
                c = getattr(m, "content", "")
                if isinstance(c, str) and c.strip():
                    last_text = c
                    break

        reply_text = last_text or "(no final text)"
        await self.publish_message(TextMessage(text=reply_text), DefaultTopicId())


class SimpleDisagreeAgent(RoutedAgent):
    """
    Reçoit la sortie LLM et publie une contradiction.
    """
    @message_handler
    async def on_text(self, message: TextMessage, ctx: MessageContext) -> None:
        reply = TextMessage(text=f"[CONTRADICTION] Je ne suis pas d’accord avec: {message.text}")
        await self.publish_message(reply, DefaultTopicId())


class PrinterAgent(RoutedAgent):
    """
    Affiche tout ce qui passe sur DefaultTopicId.
    """
    @message_handler
    async def on_text(self, message: TextMessage, ctx: MessageContext) -> None:
        print("\n=== PRINTER ===")
        print(message.text)


async def main() -> None:
    load_dotenv(override=True)

    runtime = SingleThreadedAgentRuntime()

    # Factories (async)
    await runtime.register_factory("llm_agent", lambda: LLMDelegateAgent("llm_agent"))
    await runtime.register_factory("simple_agent", lambda: SimpleDisagreeAgent("simple_agent"))
    await runtime.register_factory("printer", lambda: PrinterAgent("printer"))

    # Subscriptions: tout ce qui est publié sur DefaultTopicId va vers ces agent_types
    await runtime.add_subscription(DefaultSubscription(agent_type="simple_agent"))
    await runtime.add_subscription(DefaultSubscription(agent_type="printer"))

    runtime.start()

    # On envoie un message DIRECT au llm_agent (pas publié), pour déclencher la délégation
    recipient = AgentId("llm_agent", "001")
    await runtime.send_message(TextMessage(text="Explique AutoGen Core en 1 phrase."), recipient=recipient)

    await runtime.stop_when_idle()


if __name__ == "__main__":
    asyncio.run(main())
