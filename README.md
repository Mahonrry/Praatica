# Praatica

Praatica is a desktop app for practicing speech. Watch your pitch as you speak, compare two recordings, imitate a sound or work on pronunciation. Speech analysis runs on your computer.

## Open Praatica

Extract the entire project into a folder you can write to. Keep the files together. If you are using a downloaded copy, check its source before running a launcher.

| System | How to start |
| --- | --- |
| Windows | Double-click **Iniciar Praatica.bat**. |
| macOS | Open **Iniciar Praatica.command**. If the scripts lack execute permission, open Terminal in the project folder and run `sh iniciar.sh`. |
| Linux on Intel or AMD | Open a terminal in the project folder and run `sh iniciar.sh`. |

Praatica runs from Python source. There is no separate build step. The first launch needs internet access. The launcher looks for Python 3.10–3.14, obtains a local Python with uv if necessary, and sets up the packages in [requirements.txt](requirements.txt). Keep the project in the same location to reuse its environment. On Linux you may also need PortAudio and the XCB cursor library.

If you already have the required packages in an active Python environment, run `python -m praatica` from the folder containing this README. The basic features work offline after setup.

## Try it

1. Open **Live**, choose a microphone and press **Start**. If Praatica cannot open a microphone, select **Try a demo** to see a synthetic voice.
2. Say a short sentence at a comfortable pitch, then pause. Repeat it at the same distance from the microphone and watch how the pitch trace changes.
3. For a closer comparison, open **Compare**, import a reference recording, select the passage you want to practice and record your own version. Headphones help keep the reference out of your recording.

**Imitate** lets you match the timing and pitch of a short sound. **Pronounce** lets you practice a phrase and review individual speech sounds. Pronunciation, voice identity comparison, voice separation and animal sounds require optional downloads.

The measurements are practice aids. Noise, overlapping voices and very short samples can affect the results. A similarity score describes the selected recordings and does not establish a speaker’s identity.

## Switch languages

The interface starts in English by default. Open the language selector next to the theme button. **English** and **Español** appear together. Click a language or use **Tab** to focus the selector, **Space** to open it, the arrow keys to move and **Enter** to choose. **Esc** closes the list without changing the selection.

Choose **Next launch** if you have unsaved work. **Restart now** ends the current session and applies your choice immediately. It is unavailable during audio playback, recording or analysis. Praatica remembers your choice. The exercise language in **Pronounce** is independent of the interface language.

## Your recordings and settings

**Compare** can save the selected reference audio, filename, acoustic profile and voice embedding if calculated. Use **Remove** on the target card to remove the saved copy. The original file and score history are kept separately. Settings may contain a microphone name, and diagnostic logs may contain local paths.

Praatica stores this information unencrypted in the following locations unless you set `PRAATICA_DATOS`.

| System | Data folder |
| --- | --- |
| Windows | `%APPDATA%\Praatica` |
| macOS | `~/Library/Application Support/Praatica` |
| Linux | `$XDG_DATA_HOME/praatica` or `~/.local/share/praatica` |

The launchers use `.venv` for the Python environment and `.herramientas` for local tools and downloads. Optional models and sounds can also use the data folder or a location set with `PRAATICA_HERRAMIENTAS`. Keep these folders, recordings, settings, logs and history private when sharing the app.

## License and credits

Praatica is free software under the [GNU General Public License, version 3 or later](LICENSE). It uses Praat by Paul Boersma and David Weenink through Parselmouth. Praatica is independent of the Praat project. The interface uses Qt for Python. NumPy, PortAudio through sounddevice, and FFmpeg through imageio-ffmpeg support analysis and audio handling.

The included fonts are [Instrument Sans](praatica/assets/fonts/OFL-InstrumentSans.txt) and [Charis SIL](praatica/assets/fonts/OFL-CharisSIL.txt), both under the SIL Open Font License. Praatica uses static, internally renamed builds of Instrument Sans.

Optional downloads include the phoneme model, eSpeak NG, WeSpeaker ResNet34, UVR-MDX-NET Voc FT, ONNX Runtime and animal sounds. See **About Praatica** for component credits. Downloaded animal sounds include source information in `animales/CREDITOS.json` under the tools folder.

### Phoneme tables

**[Phoneme vocabulary](praatica/core/fonemas.json).** [AI at Meta](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) publishes the [original `vocab.json`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft/blob/main/vocab.json) for its wav2vec2 XLSR-53 phoneme recognition model under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt). Praatica renamed the file to `fonemas.json` and kept its contents unchanged, including all 392 symbols and their indices.

**[Phoneme equivalences and split rules](praatica/core/equivalentes.json).** Praatica used [Google’s FLEURS dataset](https://huggingface.co/datasets/google/fleurs), licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Praatica aligned the phonemes predicted by eSpeak NG from the transcripts with the model’s predictions from the recordings. It combined patterns across utterances with manually defined rules to identify acceptable variants and split compound sounds. The table contains no FLEURS recordings, transcripts or individual utterance identifiers.

For details on the dataset, see Conneau et al. (2022), [FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech](https://arxiv.org/abs/2205.12446).
