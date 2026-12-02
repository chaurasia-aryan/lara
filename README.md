# Lara (`lara-aatma-sahayak`)

## About

**Lara** is a privacy-first, low-latency Windows voice companion that lives in your system tray. Hold a key, speak naturally, and get spoken responses in ~2 seconds—powered by local speech recognition (**faster-whisper**), local neural text-to-speech (**Piper**), and your choice of cloud LLM (**Groq**, **Cerebras**, or **Google Gemini**) with automatic multi-provider fallback.

It can also see your screen and drive your existing browser, **only when you ask**.

```
You     Alt+Space   "what am I looking at?"
Lara               "You've got the Kendrick Lamar halftime show on YouTube.
                     Looks like you're partway through it."

You                 "scroll down twice"
Lara               "Done. What are you after?"
```

---

## What it can do

**Talk.** Hold `Alt+Space`, speak, let go. Lara replies out loud, and starts
speaking its first sentence while it is still writing the rest — so the wait
does not grow with the length of the answer. Press `Ctrl+Alt+Space` for
hands-free mode, where it listens for you to stop talking instead.

**See your screen.** Ask "what does this error say", "what's playing", "where
am I", or anything that would only make sense to someone in the room with you,
and Lara takes a screenshot and answers from it.

**Use your browser.** "Open YouTube." "Search for piper voices." "Scroll
down." "Go back." It drives the browser you already have open, with your tabs
and your logins — not a separate automated one.

**Interrupt it.** Press the key while it is talking and it stops.

**Keep working when it runs out.** Free AI allowances are a cliff: they last an
afternoon and then everything fails until tomorrow. Lara can hold keys for
several services and moves to the next when one is spent.

---

## What it will not do

Lara hears you **only while you hold the key**. There is no wake word, and
nothing is transmitted while you are not talking to it.

It looks at your screen **only when answering a question that needs it**. There
is no timer, no background capture, and no history of past screens. Every
capture is written to the log, so there is a record of exactly when it looked.

It does not read your files, your clipboard, or your email. It does not
remember conversations after you close it.

Speech recognition runs **on your computer** — your voice never leaves it. Only
the transcribed text, and screenshots when you ask for them, go to the AI
service.

Your API key is encrypted with your Windows account and stored on your machine.

---

## Install

**Requires Windows 10 or 11.** Nothing else — no Python, no setup.

1. Download `Lara-windows.zip` from the
   [latest release](https://github.com/chaurasia-aryan/lara-aatma-sahayak/releases/latest).
2. Unzip it somewhere you will keep it — your Documents folder is fine.
3. Run **`Lara.exe`**.

On first run Lara asks for your name, asks for a free API key, and downloads
about 200 MB of speech and voice files. That happens once.

Then look for the icon in your system tray. **Windows 11 hides new tray icons** —
click the `^` arrow next to the clock, and drag Lara's icon onto the bar to
keep it visible.

> **Windows may warn you.** Lara is not code-signed; a certificate costs a few
> hundred dollars a year. Click **More info → Run anyway**. If you would rather
> not trust a stranger's binary, the whole project is here and you can build it
> yourself in about five minutes.

---

## Getting a free API key

Lara listens and speaks on your machine, but the thinking happens at an AI
service. You need a key for at least one. It is free and takes about a minute.

Lara asks on first run and walks you through it. To do it in advance:

### Groq — the one to start with

1. Go to **[console.groq.com/keys](https://console.groq.com/keys)**
2. Sign in with Google or GitHub. **No card required.**
3. Click **Create API Key**, give it any name, and copy it.
4. Paste it into Lara when asked.

That is enough. Roughly **100,000 tokens a day** — a few hundred exchanges,
which is plenty unless you are hammering it.

### Adding more, for when one runs out

Every service has its own separate free allowance, so adding a second one
mostly means never thinking about limits again. Lara tries them in order and
moves on when one is spent.

| Service | Free allowance | Sees your screen? |
|---|---|---|
| **[Groq](https://console.groq.com/keys)** | ~100k tokens/day, fastest | Yes |
| **[Cerebras](https://cloud.cerebras.ai)** | ~1M tokens/day | No |
| **[Google Gemini](https://aistudio.google.com/apikey)** | Small — tens of requests/day | Yes |

Right-click the tray icon → **Add more free usage**, pick one, paste the key.
Or from a terminal:

```
Lara.exe --providers                 # see them all, and where to sign up
Lara.exe --add-provider cerebras
```

> **Cerebras:** create the key on your **Personal** account. A key made under a
> Team organisation validates fine and then refuses every request with "payment
> required" — confusing enough that Lara explains it for you if it happens.

---

## Using it

| | |
|---|---|
| `Alt+Space` | Hold to talk, release to send |
| `Ctrl+Alt+Space` | Hands-free mode on and off |
| `Alt+Space` while it talks | Interrupt |
| Tray icon | State, hands-free toggle, settings, quit |

The tray icon and the on-screen orb both follow what Lara is doing: grey idle,
blue listening, amber thinking, green speaking.

### Things to try

- "What am I looking at?"
- "What does this error mean?"
- "Open YouTube" · "Search for how to make sourdough"
- "Scroll down three times" · "Go back" · "New tab"
- "What's playing?"
- Or just talk to it.

### Command line

```
Lara.exe                       Start normally
Lara.exe --console             Show a terminal with verbose logging
Lara.exe --name Mickey         Change what it calls you
Lara.exe --set-key             Replace the stored API key
Lara.exe --providers           List AI services and which are set up
Lara.exe --add-provider NAME   Add another service
Lara.exe --forget              Delete the stored name and keys
```

Settings, keys and logs live in `%LOCALAPPDATA%\Lara`.

---

## If something goes wrong

**Nothing happens when I press Alt+Space.** Check the tray icon is there and
grey. Applications running as administrator capture keystrokes before Lara
sees them.

**It cannot hear me.** Check the input device in Windows sound settings. Lara
logs which microphone it opened, in `%LOCALAPPDATA%\Lara\logs\lara.log`.

**It says it is out of free usage.** Add another service, as above, or wait for
the allowance to reset.

**It says it cannot see my screen.** Only some services accept images. If Lara
has fallen through to a text-only one, screen questions have to wait until a
service that can see is available again.

**It will not start.** Run `Lara.exe --console` from a terminal to see why.

---

## Setup Guide (Running from Source)

### Prerequisites
- **Windows 10 or 11**
- **Python 3.12** (recommended — some ML packages lag newer Python versions)
- **Git**

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/chaurasia-aryan/lara-aatma-sahayak.git
cd lara-aatma-sahayak
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies & Download Models
```powershell
pip install -r requirements.txt
python -m scripts.setup          # Downloads Piper TTS, a voice, and the Whisper speech model (~200 MB)
```

*(Optional)* For GPU acceleration, install `requirements-gpu.txt` instead of or after `requirements.txt`.

### 3. Configure Environment
Copy [`.env.example`](.env.example) to `.env` if you want to customize settings (API keys can also be entered on first run):
```powershell
Copy-Item .env.example .env
```

### 4. Run Lara
```powershell
python -m lara
```

### Tests & Building the Executable
```powershell
pip install -r requirements-dev.txt
python -m pytest

pip install pyinstaller
python -m scripts.build          # Outputs dist\Lara
```

### How it fits together

```
hotkey ──► microphone ──► Whisper ──► AI service ──► Piper ──► speakers
           always open     on your      tools:        streams
           with a          machine      screen,       sentence
           pre-roll                     browser       by sentence
```

Each stage is a protocol in `lara/core/protocols.py`, so swapping the speech
recogniser, the AI service or the voice means adding a class and changing one
line in `lara/app.py`. Adding a new capability — something Lara can *do* —
means adding a tool in `lara/tools/` and nothing else.

A few decisions worth knowing about, if you are reading the code: the
microphone stays open with a short circular buffer so the first syllable of a
sentence is never clipped; replies are spoken sentence by sentence as they are
generated, so time-to-first-word does not grow with the length of the answer;
and the executable is a console application that hides its own window, because
Windows Smart App Control blocks an unsigned *windowed* binary and allows the
identical console one. The commit history explains the rest.

---

## Built with

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech
recognition · [Piper](https://github.com/rhasspy/piper) for the voice ·
[Groq](https://groq.com), [Cerebras](https://cerebras.ai) and
[Google Gemini](https://ai.google.dev) for the thinking ·
[Silero VAD](https://github.com/snakers4/silero-vad) for knowing when you have
stopped talking.

The orb's shader is adapted from a community WebGL orb that circulated as a
React component; the original author is unknown to us. If you recognise it,
please [open an issue](https://github.com/chaurasia-aryan/lara-aatma-sahayak/issues) and we
will credit you — see [`docs/orb`](docs/orb).

## Licence

MIT — see [LICENSE](LICENSE).

Built by **Abdullah Farooq** ([@abdullah61305](https://github.com/abdullah61305)),
with Claude as pair programmer.
