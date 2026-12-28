import json
import os
import urllib.error
import urllib.request
from typing import Any


API_BASE_URL = os.environ.get(
    "KB_API_URL", "https://ictkb-api.ictkb-api-worker.workers.dev"
).rstrip("/")
API_KEY = os.environ.get("KB_API_KEY", "").strip()


class KnowledgeBaseError(RuntimeError):
    """Raised when the shared ICT University knowledge base request fails."""


def search(query: str, top_k: int = 5) -> dict[str, Any]:
    if not API_KEY:
        raise KnowledgeBaseError(
            "The shared ICT University knowledge base needs an API key. "
            "Set KB_API_KEY using a key provided by the knowledge-base maintainers."
        )

    request = urllib.request.Request(
        f"{API_BASE_URL}/v1/search",
        data=json.dumps({"query": query, "top_k": top_k}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-API-Key": API_KEY,
            "User-Agent": "CampusAnswers/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise KnowledgeBaseError(
                "The shared knowledge-base API key was rejected. Check KB_API_KEY "
                "or request a valid key from the maintainers."
            ) from error
        if error.code == 429:
            retry_after = error.headers.get("Retry-After")
            message = "The shared knowledge-base API rate limit was reached."
            if retry_after:
                message += f" Try again in {retry_after} seconds."
            raise KnowledgeBaseError(message) from error
        detail = error.read().decode("utf-8", errors="replace")
        raise KnowledgeBaseError(
            f"The shared knowledge-base API returned HTTP {error.code}: {detail}"
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise KnowledgeBaseError(
            f"Could not connect to the shared knowledge-base API at {API_BASE_URL}."
        ) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise KnowledgeBaseError(
            "The shared knowledge-base API returned invalid JSON."
        ) from error

    if not isinstance(result, dict):
        raise KnowledgeBaseError("The shared knowledge-base API response was invalid.")
    if result.get("confidence") not in {"high", "low", "none"}:
        raise KnowledgeBaseError(
            "The shared knowledge-base API returned an invalid confidence value."
        )
    if not isinstance(result.get("results"), list):
        raise KnowledgeBaseError(
            "The shared knowledge-base API response did not contain search results."
        )
    return result
