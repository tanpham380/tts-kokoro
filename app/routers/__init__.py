"""The two router groups: OpenAI-compatible and product.

``openai_compat`` carries the routes external clients and the GPUStack
Generic Proxy hit; ``product`` carries the routes the server owns (voices,
training, config, health, metrics, activity, UI). Both are built from a
shared :class:`~app.routers.context.RouterContext` by ``create_app``.
"""

from . import openai_compat, product

__all__ = ["openai_compat", "product"]
