import httpx
from policy import is_allowed_read


class JavaError(Exception):
    """A safe, short message that may be shown to the AI model."""


class JavaClient:
    """
    READ-ONLY on purpose: this class has no post/put/patch/delete method,
    so this service cannot change anything in your backend, even by mistake.
    It forwards the organizer's own token, so Java's normal permission checks apply.
    """

    def __init__(self, base_url: str, authorization: str, transport=None, timeout: float = 15.0):
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": authorization, "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def get(self, path: str):
        if not is_allowed_read(path):
            raise JavaError("That backend path is not allowed for the assistant.")
        try:
            r = self._http.get(path)
        except httpx.HTTPError:
            raise JavaError("The EventSphere backend did not respond.")
        if r.status_code in (401, 403):
            raise JavaError("You are not allowed to see that.")
        if r.status_code == 404:
            raise JavaError("Not found.")
        if r.status_code >= 400:
            raise JavaError(f"The backend returned an error ({r.status_code}).")
        if not r.content:
            return None
        try:
            return r.json()
        except ValueError:
            raise JavaError("The backend returned an unreadable answer.")
