"""``/api/audio/transcribe`` accepts the recording as multipart as well as the JSON body.

The mobile client uploads a voice note as ``multipart/form-data`` with one ``file`` part; the
JSON ``data_url`` body stays the canonical contract. Both shapes reach one transcription.
"""

from __future__ import annotations

import base64

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server

_AUDIO_BYTES = b"\x00\x01fake-m4a-bytes"
_AUDIO = {"data_url": "data:audio/webm;base64," + base64.b64encode(_AUDIO_BYTES).decode()}

# The wire shape observed on the John profile's dashboard, boundary and part header included.
_BOUNDARY = "--------------------------VANQ7fwdiZM4ZDkRrjCjxj"
_FILENAME = "voice-message-f257d6f9-78e2-4bbd-8908-fb1854606100.m4a"


@pytest.fixture
def client(_isolate_hermes_home):
    c = TestClient(web_server.app)
    c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return c


def _multipart_body(data: bytes = _AUDIO_BYTES, filename: str = _FILENAME,
                    content_type: str = "audio/mp4") -> tuple[bytes, str]:
    body = (
        f"--{_BOUNDARY}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{_BOUNDARY}--\r\n".encode()
    return body, f"multipart/form-data; boundary={_BOUNDARY}"


def test_multipart_transcription_succeeds(client, monkeypatch):
    """A voice note uploaded as multipart is transcribed and answered like the JSON body."""
    seen = {}

    def _fake(path):
        seen["path"] = path
        return {"success": True, "transcript": "hola", "provider": "local"}

    monkeypatch.setattr("speech.voice.mode.transcribe_recording", _fake)
    body, content_type = _multipart_body()
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": content_type})

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "transcript": "hola", "provider": "local"}
    # The container the decoder reads comes from the filename, not the declared type.
    assert seen["path"].endswith(".m4a")


def test_multipart_transcription_still_answers_the_json_contract(client, monkeypatch):
    """The JSON body is unchanged: the same recording, the same answer."""
    monkeypatch.setattr("speech.voice.mode.transcribe_recording",
                        lambda _p: {"success": True, "transcript": "hola", "provider": "local"})
    resp = client.post("/api/audio/transcribe", json=_AUDIO)
    assert resp.status_code == 200, resp.text
    assert resp.json()["transcript"] == "hola"


def test_multipart_rejects_a_non_audio_payload(client, monkeypatch):
    monkeypatch.setattr("speech.voice.mode.transcribe_recording",
                        lambda _p: {"success": True, "transcript": "x"})
    body, content_type = _multipart_body(data=b"%PDF-1.4", filename="doc.pdf",
                                         content_type="application/pdf")
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": content_type})
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "Payload must be an audio recording"


def test_multipart_refuses_an_empty_recording(client, monkeypatch):
    monkeypatch.setattr("speech.voice.mode.transcribe_recording",
                        lambda _p: {"success": True, "transcript": "x"})
    body, content_type = _multipart_body(data=b"")
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": content_type})
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "Audio recording is empty"


def test_multipart_needs_one_file_part(client, monkeypatch):
    """A body without a ``file`` part never reaches the transcriber."""
    called = []
    monkeypatch.setattr("speech.voice.mode.transcribe_recording",
                        lambda p: called.append(p) or {"success": True, "transcript": "x"})

    # A form field instead of a file part.
    body = (
        f"--{_BOUNDARY}\r\n"
        'Content-Disposition: form-data; name="notfile"\r\n\r\n'
        "value\r\n"
        f"--{_BOUNDARY}--\r\n"
    ).encode()
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": f"multipart/form-data; boundary={_BOUNDARY}"})
    assert resp.status_code == 400, resp.text

    # An empty form.
    body = f"--{_BOUNDARY}--\r\n".encode()
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": f"multipart/form-data; boundary={_BOUNDARY}"})
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "Upload needs one file part"

    assert not called


def test_multipart_failure_is_redacted(client, monkeypatch):
    """A provider error over multipart is redacted like the JSON body's."""
    key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    leak = f"provider rejected key {key}"
    monkeypatch.setattr("speech.voice.mode.transcribe_recording",
                        lambda _p: {"success": False, "error": leak})
    body, content_type = _multipart_body()
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": content_type})
    assert resp.status_code == 400, resp.text
    assert key not in resp.text
    assert "provider rejected key" in resp.json()["detail"]


def test_multipart_exception_is_redacted(client, monkeypatch):
    key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"

    def _raise(_p):
        raise RuntimeError(f"provider rejected key {key}")

    monkeypatch.setattr("speech.voice.mode.transcribe_recording", _raise)
    body, content_type = _multipart_body()
    resp = client.post("/api/audio/transcribe", content=body,
                        headers={"content-type": content_type})
    assert resp.status_code == 500, resp.text
    assert key not in resp.text


def test_multipart_requires_authentication(_isolate_hermes_home):
    """The multipart branch is behind the same authentication as the JSON body."""
    c = TestClient(web_server.app)
    body, content_type = _multipart_body()
    resp = c.post("/api/audio/transcribe", content=body,
                  headers={"content-type": content_type})
    assert resp.status_code in (401, 403), resp.text
