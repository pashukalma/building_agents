"""A2AAgentSpec — specification for a registered A2A peer agent."""

from xml.sax.saxutils import escape

from a2a.client import A2ACardResolver
from a2a.types import AgentCard
import httpx
from typing_extensions import Self

from framework.errors import A2AAgentCardMissingInterfaceError

from .constants import (
    CATALOG_A2A_SKILLS_TEMPLATE,
    CATALOG_INDIVIDUAL_A2A_SKILL_TEMPLATE,
    CATALOG_SPEC_TEMPLATE,
)


class A2AAgentSpec:
    """Specification for a registered A2A peer agent."""

    def __init__(
        self,
        name: str,
        url: str,
        agent_card: AgentCard,
        headers: dict[str, str] | None = None,
        timeout: float | None = 60.0,
    ) -> None:
        """Initialize an A2AAgentSpec."""
        self.name = name
        self.url = url
        self.agent_card = agent_card
        self.headers = headers
        self.timeout = timeout

    def __repr__(self) -> str:
        """Readable repr listing every field."""
        return (
            f"{type(self).__name__}("
            f"name={self.name!r}, "
            f"url={self.url!r}, "
            f"headers={self.headers!r}, "
            f"agent_card={self.agent_card!r}, "
            f"timeout={self.timeout!r})"
        )

    @classmethod
    def from_agent_card(
        cls,
        agent_card: AgentCard,
        headers: dict[str, str] | None = None,
        timeout: float | None = 60.0,
    ) -> Self:
        """Build a spec from an ``AgentCard`` already in hand."""
        if not agent_card.supported_interfaces:
            raise A2AAgentCardMissingInterfaceError(
                f"AgentCard '{agent_card.name}' declares no "
                "supported_interfaces; cannot determine a dispatch URL.",
            )
        return cls(
            name=agent_card.name,
            url=agent_card.supported_interfaces[0].url,
            agent_card=agent_card,
            headers=headers,
            timeout=timeout,
        )

    @classmethod
    async def from_url(
        cls,
        url: str,
        headers: dict[str, str] | None = None,
        agent_card_path: str | None = None,
        timeout: float | None = 60.0,
    ) -> Self:
        """Fetch the peer's ``AgentCard`` from ``url``, then build a spec."""
        async with httpx.AsyncClient(
            headers=headers,
            timeout=timeout,
        ) as httpx_client:
            resolver_kwargs: dict[str, str] = {}
            if agent_card_path is not None:
                resolver_kwargs["agent_card_path"] = agent_card_path
            resolver = A2ACardResolver(
                httpx_client=httpx_client,
                base_url=url,
                **resolver_kwargs,
            )
            agent_card = await resolver.get_agent_card()

        return cls.from_agent_card(
            agent_card=agent_card,
            headers=headers,
            timeout=timeout,
        )

    def catalog(self) -> str:
        """Return XML entry for this spec in the a2a agents catalog."""
        skills_block = ""
        if self.agent_card.skills:
            entries = "\n".join(
                CATALOG_INDIVIDUAL_A2A_SKILL_TEMPLATE.format(
                    name=escape(skill.name),
                )
                for skill in self.agent_card.skills
            )
            skills_block = CATALOG_A2A_SKILLS_TEMPLATE.format(skills=entries)
        return CATALOG_SPEC_TEMPLATE.format(
            name=escape(self.name),
            description=escape(self.agent_card.description),
            skills=skills_block,
        )