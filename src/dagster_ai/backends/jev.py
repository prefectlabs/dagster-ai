import base64

from ..types import ConfigurationError, InvalidResponse, Reply, TransientError
from .remote import Remote


class JevBox(Remote):
    capabilities = frozenset({"box"})
    key_env = "TYPESAFE_API_KEY"

    def check(self):
        try:
            from typesafe_sdk import Box  # noqa: F401
        except ImportError:
            raise ConfigurationError(
                "locate(image) requires typesafe-sdk with Box support. Install dagster-ai[typesafe] on the worker."
            ) from None
        super().check()

    async def run(self, request):
        import typesafe_sdk as sdk

        try:
            async with sdk.AsyncTypeSafeClient(
                retry=sdk.RetryPolicy(max_retries=0), timeout=request.timeout
            ) as client:
                result = await client.system_one(
                    model=self.revision.split(":", 1)[1],
                    state=sdk.Image(base64.b64decode(request.state["image"])),
                    questions={"q": sdk.Box(instructions=request.question)},
                    extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
                )
            return Reply(
                key=request.key,
                value=result.boxes["q"].box.model_dump(),
                revision=result.model,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
            )
        except sdk.TypeSafeAPIConnectionError:
            raise TransientError("temporary TypeSafe failure") from None
        except sdk.TypeSafeAPIError as exc:
            if exc.status in (408, 429) or exc.status >= 500:
                raise TransientError("temporary TypeSafe failure") from None
            raise InvalidResponse("TypeSafe rejected image request") from None
        except sdk.TypeSafeError:
            raise InvalidResponse("invalid TypeSafe image response") from None
