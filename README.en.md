# LiveTranslate

[Deutsche Fassung](https://github.com/TheTesla/livetranslate/blob/main/README.md)

Transcribes speech live, translates it and reads the translation aloud. Everything runs on your own computer; no audio and no
text leaves it.

![Control page: settings on the left, German, English and Spanish side by side on the right](https://raw.githubusercontent.com/TheTesla/livetranslate/main/docs/bild-bedienung.png)

- **Transcription** with about 3 % word errors on read German, live as good as on a finished file
- **Translation** between German, English, Spanish and French, and into Italian. The spoken language may change from sentence to
  sentence (`--language auto`)
- **Speech output**, even two languages at once: on the left and right channel or on two devices
- **Glossary** for names and technical terms: fixes misheard words and pins translations
- **Audience page** (plugin): listeners read and hear along on their own phones over Wi-Fi
- **Songs** (plugin): lyrics for a projector that follow the singing, even with verses in alternating languages
- **Projects**: sound, timestamped text, translations and spoken translation of a recording in one folder
- **Profiles** remember all settings under a name
- Use it in the browser, in its own window or on the command line

The user interface, code comments and most documentation are in German. The audience page adapts to the listener's language.

## Try it

**Linux, no installation:** download `LiveTranslate-…-x86_64.AppImage` from the
[releases page](https://github.com/TheTesla/livetranslate/releases/latest), allow it to run as a program in its file properties
and double-click it. The control page opens in your browser.

**Windows:** download `LiveTranslate-…-x86_64.msi` from the same page and double-click it. No administrator rights needed. The file is
not signed, so Windows warns the first time: choose “More info”, then “Run anyway”.

**With pip** (Python 3.10 or newer):

```bash
sudo apt install python3-venv libportaudio2      # Debian and Ubuntu
python3 -m venv livetranslate
source livetranslate/bin/activate                    # repeat in every new terminal
pip install "livetranslate[all]"
livetranslate web
```

The first start downloads the models: 2.4 GB for recognition and, per language, about 150 MB for translation and 60 MB for the
voice. `--language auto` needs three or four translation models per target language, 500 to 650 MB in total. After that it works offline.

You need a graphics card with Vulkan and 4 GB of memory; it was developed on an NVIDIA T550 laptop GPU. Without one it runs, but
many computers will not keep up live. It is developed on Linux; on Windows only installation and start are tested automatically, macOS is untested.

## Command line

```bash
livetranslate --rolling --speak en,es               # microphone, English on the left, Spanish on the right
livetranslate --rolling --speak en=5,es=7           # one output device per language, see: livetranslate devices
livetranslate --language en --translate es          # English speech, Spanish text
livetranslate --rolling --project Talk --speak en   # save everything in ~/LiveTranslate/Talk/
livetranslate file talk.wav --srt talk.srt --translate en
```

Without a project, the control page and window save every transcript sentence by sentence in `~/.local/share/livetranslate/mitschriften`. Files stay
there until you delete them.

Use headphones when translations are read aloud, otherwise the microphone picks them up.

## License

Free software under the [AGPL-3.0](https://github.com/TheTesla/livetranslate/blob/main/LICENSE) or later, commercial use included. If you pass on a modified version or offer it over
a network, you must offer its source code. Models and voices have their own licenses, see [THIRD_PARTY.md](https://github.com/TheTesla/livetranslate/blob/main/THIRD_PARTY.md); all
defaults allow commercial use.
