# LiveTranslate

[Deutsche Fassung](README.md)

Transcribes speech live, translates it and reads the translation aloud. Everything runs on your own computer; no audio and no
text leaves it.

![Control page: settings on the left, German, English and Spanish side by side on the right](docs/bild-bedienung.png)

- **Transcription** with about 3 % word errors on read German, live as good as on a finished file
- **Translation** from German into English, Spanish, French and Italian; English, Spanish and French also work as spoken
  languages, with fewer targets
- **Speech output**, even two languages at once: on the left and right channel or on two devices
- **Glossary** for names and technical terms: fixes misheard words and pins translations
- **Audience page** (plugin): listeners read and hear along on their own phones over Wi-Fi
- **Songs** (plugin): lyrics for a projector that follow the singing, even with verses in alternating languages
- Use it in the browser, in its own window or on the command line

The user interface, code comments and most documentation are in German. The audience page adapts to the listener's language.

## Try it

**Linux, no installation:** download `LiveTranslate-…-x86_64.AppImage` from the
[releases page](https://github.com/TheTesla/livetranslate/releases/latest), allow it to run as a program in its file properties
and double-click it. The control page opens in your browser.

**With pip** (Python 3.10 or newer):

```bash
sudo apt install git python3-venv libportaudio2      # Debian and Ubuntu
python3 -m venv livetranslate
source livetranslate/bin/activate                    # repeat in every new terminal
pip install "livetranslate[all] @ git+https://github.com/TheTesla/livetranslate"
livetranslate web
```

The first start downloads the models: 2.4 GB for recognition and, per language, about 150 MB for translation and 60 MB for the
voice. After that it works offline.

You need a graphics card with Vulkan and 4 GB of memory; it was developed on an NVIDIA T550 laptop GPU. Without one it runs, but
many computers will not keep up live. It is developed and tested on Linux; Windows and macOS are untested.

## Command line

```bash
livetranslate --rolling --speak en,es               # microphone, English on the left, Spanish on the right
livetranslate --rolling --speak en=5,es=7           # one output device per language, see: livetranslate devices
livetranslate --language en --translate es          # English speech, Spanish text
livetranslate file talk.wav --srt talk.srt --translate en
```

The control page and window save every transcript sentence by sentence in `~/.local/share/livetranslate/mitschriften`. Files stay
there until you delete them.

Use headphones when translations are read aloud, otherwise the microphone picks them up.

## License

Free software under the [AGPL-3.0](LICENSE) or later, commercial use included. If you pass on a modified version or offer it over
a network, you must offer its source code. Models and voices have their own licenses, see [THIRD_PARTY.md](THIRD_PARTY.md); all
defaults allow commercial use.
