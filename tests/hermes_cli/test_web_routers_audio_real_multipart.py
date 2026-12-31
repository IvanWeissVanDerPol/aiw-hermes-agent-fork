"""End-to-end: the REAL captured voice note through the multipart route, no mocks.

The bytes are the ones the John profile's dashboard received on 2026-12-30 and rejected with
a 422: a real ``.m4a`` (ISO Media, MP4 v2) whose part declared ``audio/mp4``. The file lives
outside the Hermes home (the repo's home-I/O guard forbids reading the real one from a test)
and is copied in by the caller.
"""

from __future__ import annotations

import os

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server

REAL = os.environ.get("HERMES_TEST_REAL_VOICE_NOTE", "")
_BOUNDARY = "--------------------------VANQ7fwdiZM4ZDkRrjCjxj"


@pytest.fixture
def client(_isolate_hermes_home):
    c = TestClient(web_server.app)
    c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return c


def test_real_voice_note_transcribes_through_multipart(client):
    if not REAL or not os.path.exists(REAL):
        pytest.skip("the captured voice note was not provided to this run")
    with open(REAL, "rb") as fh:
        data = fh.read()

    body = (
        f"--{_BOUNDARY}\r\n"
        'Content-Disposition: form-data; name="file"; '
        'filename="voice-message-f257d6f9-78e2-4bbd-8908-fb1854606100.m4a"\r\n'
        "Content-Type: audio/mp4\r\n\r\n"
    ).encode() + data + f"\r\n--{_BOUNDARY}--\r\n".encode()

    resp = client.post("/api/audio/transcribe", content=body,
                       headers={"content-type": f"multipart/form-data; boundary={_BOUNDARY}"})
    print("STATUS:", resp.status_code)
    print("BODY:", resp.text[:800])
    # A provider that is not configured in the isolated home answers with a refusal;
    # what matters here is that the request REACHED the transcriber (no 422, no 400
    # about the payload shape) and that the recording was decoded, not refused.
    assert resp.status_code not in (400, 422), resp.text
    assert "Payload must be an audio recording" not in resp.text
