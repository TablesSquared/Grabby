import asyncio
import mimetypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat
from starlette.concurrency import run_in_threadpool

from .session import Busy

MAX_AUDIO = 5 * 1024 * 1024
INDEX = Path(__file__).with_name("static") / "index.html"
SIMPLE = {
    "confirm": "confirm",
    "cancel": "cancel",
    "enable": "enable",
    "disable": "disable",
    "reset": "reset",
    "home": "home",
    "calib_photo": "calib_photo",
    "calib_lens": "calib_lens",
    "calib_table": "calib_table",
    "calib_robot": "calib_robot",
    "calib_clear_photos": "calib_clear_photos",
}


class Text(BaseModel):
    text: str = Field(max_length=500)


class Camera(BaseModel):
    index: int = Field(ge=0)


class Switch(BaseModel):
    on: bool


class Ignore(BaseModel):
    ids: list[int] | None = Field(None, max_length=5000)
    on: bool = True


class Tune(BaseModel):
    values: dict[str, FiniteFloat] = {}
    reset: bool = False


class Preview(BaseModel):
    again: bool = False


class Step(BaseModel):
    axis: Literal["x", "y", "z", "r"]
    amount: FiniteFloat


class Goto(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat
    r: FiniteFloat


class Speed(BaseModel):
    percent: FiniteFloat = Field(ge=1, le=100)


class Hand(BaseModel):
    closed: FiniteFloat = Field(ge=0, le=1)


class Finger(BaseModel):
    joint: int = Field(ge=0, le=5)
    percent: FiniteFloat = Field(ge=0, le=100)
    speed: FiniteFloat = Field(ge=1, le=100)


class Grip(BaseModel):
    preset: str = Field(max_length=40)
    limit: FiniteFloat = Field(ge=0.1, le=5)


class Close(BaseModel):
    how: Literal["grab", "pinch", "egg"]


class NewPreset(BaseModel):
    model_config = {"populate_by_name": True}
    name: str = Field(max_length=40)
    low: FiniteFloat = Field(alias="from", ge=0)
    high: FiniteFloat = Field(alias="to", ge=0)


class PresetName(BaseModel):
    name: str = Field(max_length=40)


class Barrier(BaseModel):
    here: bool


class Scan(BaseModel):
    items: list[Annotated[str, Field(max_length=60)]] = Field(min_length=1, max_length=20)


class Marker(BaseModel):
    marker: str = Field(max_length=20)


def error(status, message):
    return JSONResponse({"error": message}, status)


def base_app(page_file, stop_all, host=None) -> FastAPI:
    # [cheesecake] Page, Stop and request checks, shared by the panel and the test page
    allowed = {"localhost", "127.0.0.1", host} - {None}
    page = page_file.read_text(encoding="utf-8")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # [cheesecake] Stop has its own threads, so a full threadpool cannot delay it
    stopper = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stop")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        name, sep, port = request.headers.get("host", "").rpartition(":")
        if not (sep and port.isdigit()):
            name = request.headers.get("host", "")
        if name.lower() not in allowed:
            return error(403, "Host not allowed")
        if request.method == "POST" and request.headers.get("x-grabby") != "1":
            return error(403, "Missing X-Grabby header")
        try:
            response = await call_next(request)
        except Busy as e:
            response = error(409, str(e))
        except Exception as e:
            response = error(400, str(e) or type(e).__name__)
        # [cheesecake] No framing, or another site could trick clicks onto the buttons
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"][1:]) or "body"
        return error(400, f"{where}: {first['msg']}")

    @app.get("/")
    async def index():
        return HTMLResponse(page)

    @app.post("/api/stop")
    async def stop():
        await asyncio.get_running_loop().run_in_executor(stopper, stop_all)
        return {"ok": True}

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(exc.status_code, exc.detail)

    # [cheesecake] Windows can list .js as plain text, which browsers refuse to run
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/static", StaticFiles(directory=page_file.parent))
    return app


def create_app(core, host: str | None = None) -> FastAPI:
    app = base_app(INDEX, core.stop, host or getattr(core, "cfg", {}).get("panel", {}).get("host"))

    @app.get("/api/status")
    def status():
        return core.status()

    @app.get("/api/frame.jpg")
    def frame():
        data = core.jpeg()
        if data is None:
            return error(503, "No camera image")
        return Response(data, media_type="image/jpeg")

    @app.get("/api/depth.jpg")
    def depth():
        data, near, far = core.depth_jpeg()
        return Response(data, media_type="image/jpeg", headers={"X-Near": f"{near:.0f}", "X-Far": f"{far:.0f}"})

    def simple(method):
        def endpoint():
            getattr(core, method)()
            return {"ok": True}

        return endpoint

    for action, method in SIMPLE.items():
        app.post(f"/api/{action}")(simple(method))

    @app.post("/api/command")
    def command(body: Text):
        return {"reply": core.command(body.text)}

    @app.post("/api/chat")
    def chat(body: Text):
        return {"reply": core.chat(body.text)}

    @app.post("/api/step")
    def step(body: Step):
        core.step(body.axis, body.amount)
        return {"ok": True}

    @app.post("/api/goto")
    def goto(body: Goto):
        core.goto(body.x, body.y, body.z, body.r)
        return {"ok": True}

    @app.post("/api/set_speed")
    def set_speed(body: Speed):
        core.set_speed(int(body.percent))
        return {"ok": True}

    @app.post("/api/hand")
    def hand(body: Hand):
        core.hand(body.closed)
        return {"ok": True}

    @app.post("/api/scan")
    def scan(body: Scan):
        core.scan(body.items)
        return {"ok": True}

    @app.get("/api/cameras")
    def cameras():
        return core.cameras()

    @app.post("/api/use_camera")
    def use_camera(body: Camera):
        core.use_camera(body.index)
        return {"ok": True}

    @app.post("/api/calib_touch")
    def calib_touch(body: Marker):
        core.calib_touch(body.marker)
        return {"ok": True}

    def heard(audio):
        text = core.transcribe(audio)
        return {"text": text, "reply": core.chat(text) if text.strip() else "I heard nothing"}

    if hasattr(core, "learn_camera"):
        app.post("/api/learn_camera")(simple("learn_camera"))

        @app.post("/api/low_grip")
        def low_grip(body: Switch):
            core.set_low(body.on)
            return {"ok": True}

        @app.get("/api/plan")
        def plan():
            return core.plan_data()

        @app.post("/api/ignore")
        def ignore(body: Ignore):
            core.ignore(body.ids, body.on)
            return {"ok": True}

        @app.get("/api/tune")
        def tuning():
            return core.tune()

        @app.post("/api/tune")
        def tune(body: Tune):
            return core.tune(body.values, body.reset)

        @app.post("/api/preview")
        def preview(body: Preview):
            return core.preview(body.again)

        app.post("/api/zero_touch")(simple("zero_touch"))

        @app.get("/api/fingers")
        def fingers():
            return core.fingers()

        @app.post("/api/finger")
        def finger(body: Finger):
            core.finger(body.joint, body.percent, body.speed)
            return {"ok": True}

        @app.post("/api/grip")
        def grip(body: Grip):
            core.try_grip(body.preset, body.limit)
            return {"ok": True}

        @app.post("/api/close_hand")
        def close_hand(body: Close):
            core.close_hand(body.how)
            return {"ok": True}

        @app.post("/api/presets")
        def record_preset(body: NewPreset):
            core.record_preset(body.name, body.low, body.high)
            return {"ok": True}

        @app.post("/api/presets_delete")
        def delete_preset(body: PresetName):
            core.delete_preset(body.name)
            return {"ok": True}

        @app.post("/api/find_lowest")
        def find_lowest(body: Switch):
            core.find_lowest(body.on)
            return {"ok": True}

        @app.post("/api/barrier")
        def barrier(body: Barrier):
            core.set_barrier(body.here)
            return {"ok": True}

    @app.post("/api/voice")
    async def voice(request: Request):
        audio = bytearray()
        async for chunk in request.stream():
            audio += chunk
            if len(audio) > MAX_AUDIO:
                raise HTTPException(413, "Recording is larger than 5 MB")
        if not audio:
            raise HTTPException(400, "Empty recording")
        return await run_in_threadpool(heard, bytes(audio))

    return app
