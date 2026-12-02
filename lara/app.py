"""Builds and runs Lara.

The composition root: the one place that names concrete classes and wires them
together. Everything else depends on protocols, which is what keeps swapping a
component to a single edit here.

Startup order is deliberate. Every model and connection is warmed before the
hotkey is registered, so the first press is as fast as the hundredth rather
than paying for a cold Whisper model, a TLS handshake, and a Piper model load
all at once.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from lara.audio.endpointing import SpeechEndpointer
from lara.audio.recorder import AudioRecorder
from lara.core.config import Settings
from lara.core.profile import Profile
from lara.core.state import State, StateMachine
from lara.hands_free import HandsFreeMode
from lara.input.hotkey import ALT_SPACE, CTRL_ALT_SPACE, HotkeyListener
from lara.llm.conversation import Conversation
from lara.llm.factory import create_provider
from lara.llm.prompt import build_system_prompt
from lara.pipeline import Pipeline
from lara.stt.whisper import WhisperTranscriber
from lara.tools import browser
from lara.tools.registry import ToolRegistry
from lara.tools.screen import screen_tool
from lara.tts.piper import PiperVoice
from lara.ui.orb import OrbController

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Components:
    """Everything Lara is made of, already wired together."""

    recorder: AudioRecorder
    transcriber: WhisperTranscriber
    voice: PiperVoice
    pipeline: Pipeline
    hands_free: HandsFreeMode
    hotkeys: HotkeyListener
    orb: OrbController
    state: StateMachine


def _has(tools: ToolRegistry | None, name: str) -> bool:
    """Whether a named capability is actually registered."""
    return tools is not None and name in tools.names


def build_tools(settings: Settings) -> ToolRegistry | None:
    """Assemble the capabilities Lara is allowed to use.

    Returns:
        The registry, or ``None`` if nothing is enabled -- which keeps tool
        declarations off requests entirely rather than sending an empty list.
    """
    from lara.tools.memory import memory_tool
    from lara.tools.system import run_command_tool, open_app_tool, sleep_tool
    from lara.tools.keyboard import type_text_tool, press_keys_tool
    from lara.tools.files import (
        clipboard_read_tool, clipboard_write_tool,
        read_file_tool, write_file_tool,
        list_dir_tool, manage_file_tool,
    )
    from lara.tools.sysctl import system_control_tool

    registry = ToolRegistry()

    # Always available
    registry.add(memory_tool())
    registry.add(run_command_tool())
    registry.add(open_app_tool())
    registry.add(sleep_tool())
    registry.add(type_text_tool())
    registry.add(press_keys_tool())
    registry.add(clipboard_read_tool())
    registry.add(clipboard_write_tool())
    registry.add(read_file_tool())
    registry.add(write_file_tool())
    registry.add(list_dir_tool())
    registry.add(manage_file_tool())
    registry.add(system_control_tool())

    # Gated by settings
    if settings.allow_screen:
        registry.add(screen_tool())
    if settings.allow_browser:
        registry.add(browser.open_tool())
        registry.add(browser.control_tool())

    logger.info("Tools available: %s", ", ".join(registry.names))
    return registry


def build(
    settings: Settings,
    *,
    profile: Profile | None = None,
    api_key: str = "",
    state: StateMachine | None = None,
) -> Components:
    """Construct Lara from configuration, without starting anything.

    Args:
        settings: Loaded application settings.
        profile: What Lara knows about the user. ``None`` means no name is
            known, which is a supported state rather than an error.
        api_key: Credential resolved by onboarding. Empty falls back to the
            environment, which is how tests and developers bypass setup.
        state: Shared state machine, so a UI can subscribe before startup.

    Returns:
        The assembled components.

    Raises:
        LLMError: If the configured provider cannot be created.
    """
    state = state or StateMachine()
    profile = profile or Profile()

    recorder = AudioRecorder(
        device_name=settings.input_device,
        always_on=settings.always_on_mic,
    )
    transcriber = WhisperTranscriber(device_preference=settings.device)
    provider = create_provider(settings, api_key)
    voice = PiperVoice(
        voice=settings.voice,
        output_device=settings.output_device,
        speed=settings.speech_speed,
    )

    tools = build_tools(settings)
    pipeline = Pipeline(
        recorder=recorder,
        transcriber=transcriber,
        provider=provider,
        voice=voice,
        conversation=Conversation(
            # Derived from the registry rather than from settings, deliberately.
            # Telling the model it can see a screen it has no tool for produces
            # a confident description of something it never looked at.
            build_system_prompt(
                profile.name,
                can_see_screen=_has(tools, "look_at_screen"),
                can_use_browser=_has(tools, "open_in_browser"),
            )
        ),
        state=state,
        tools=tools,
    )
    hands_free = HandsFreeMode(
        recorder=recorder,
        pipeline=pipeline,
        state=state,
        endpointer=SpeechEndpointer(
            threshold=settings.vad_threshold,
            silence_ms=settings.silence_ms,
        ),
    )

    def toggle_hands_free() -> None:
        # Toggling off must also silence a reply in progress, or the mode
        # appears not to have turned off until Lara finishes its sentence.
        if hands_free.enabled:
            pipeline.abort()
        hands_free.toggle()

    hotkeys = HotkeyListener()
    hotkeys.register(ALT_SPACE, pipeline.on_press, pipeline.on_release)
    hotkeys.register(CTRL_ALT_SPACE, toggle_hands_free)

    orb = OrbController(enabled=settings.show_orb)
    state.subscribe(orb.on_state)

    def show_microphone_level(block) -> None:
        """Feed the orb from the audio thread.

        Runs on the realtime callback, so it must only measure and hand off;
        the controller drops updates that arrive too close together, and
        blocking here would cause dropouts.
        """
        import numpy as np

        # Root mean square, scaled: speech sits low in a 0-1 range and the orb
        # would barely move if the raw value were used.
        level = float(np.sqrt(np.mean(np.square(block)))) * 6.0
        orb.on_levels(input_level=min(1.0, level))

    recorder.subscribe(show_microphone_level)

    # Warming the connection is pure latency work and needs no result.
    threading.Thread(
        target=provider.warm_up, name="ev-llm-warm", daemon=True
    ).start()

    return Components(
        recorder=recorder,
        transcriber=transcriber,
        voice=voice,
        pipeline=pipeline,
        hands_free=hands_free,
        hotkeys=hotkeys,
        orb=orb,
        state=state,
    )


def start(components: Components) -> None:
    """Load models and register the hotkey.

    The hotkey is registered last, deliberately. Registering it first would
    let the user press it while Whisper was still loading, which looks
    identical to Lara being broken.
    """
    components.transcriber.load()
    components.voice.start()
    components.recorder.start()
    components.pipeline.start()
    components.hands_free.prepare()
    components.orb.start()
    components.hotkeys.start()
    components.state.transition(State.IDLE)


def shutdown(components: Components) -> None:
    """Release everything, in the reverse order of startup."""
    components.hotkeys.stop()
    components.orb.stop()
    components.hands_free.close()
    components.pipeline.stop()
    components.recorder.stop()
    components.voice.stop()
