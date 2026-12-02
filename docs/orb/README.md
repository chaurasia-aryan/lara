# The orb

Lara floats a small animated orb on screen while it is listening, thinking, or
speaking. It lives in `lara/ui/orb/`.

## Where it came from

The fragment shader is adapted from a community WebGL orb shader that
circulated as a React component. **We do not know who wrote it.** If you
recognise it, please open an issue and we will credit the author properly, or
remove it if they would rather we did not.

Everything around the shader is Lara's own: the WebGL setup, the state and
audio-level handling, and the window.

## What changed from the original

**No framework, and no library.** Beneath the React wrapper it was a single
fullscreen triangle with a fragment shader, which is about forty lines of plain
WebGL. `lara/ui/orb/orb.js` therefore has no third-party code in it — no npm,
no build step, no bundle, nothing fetched at runtime. Lara has to work offline
and start instantly, and a page that waits on a network request does neither.

**The microphone was removed.** The original opens its own audio stream with
`getUserMedia` and analyses it. Inside Lara that would be a second permission
prompt and a second claim on a device Lara is already holding, to learn
something Lara already knows — the recorder sees every input block and the
player sees every output block. Levels are pushed in from the application.

**Rotation is driven by both directions.** Originally only the user's voice
moves it. Lara also speaks, and an orb that sits still while it talks looks
broken rather than calm.

**Hue follows Lara's state**, matching the tray icon, so the two never
disagree about what Lara is doing.

**The orb was scaled to fit.** Its outer edge sat exactly at the viewport
bound, and the noise that gives it its organic shape pushed past that, so it
clipped flat against all four sides.

## Known limitation: the window is opaque

The orb sits on a black tile rather than floating free. This is not for want of
trying — native transparency, a layered-window colour key, and a clipped window
region were each attempted and each defeated by the same cause: WebView2
composites through the GPU, and hardware-composited pixels ignore all three.

Fixing it properly means hosting the page in something that supports per-pixel
alpha. That is a job for a later release; it is decoration, and the window is
small and cornered enough to read as a deliberate widget in the meantime.

`LARA_SHOW_ORB=false` turns it off.
