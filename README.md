# Stem Extractor

An experimental music separation and transcription engine trained from scratch. It extracts **drum kit, keys, and bass** from a stereo mix as WAV stems and editable MIDI.

[Read the specification](SPEC.md)

## Run the CPU demo on Windows

From the repository root, use Python 3.12 and PowerShell. Install CPU PyTorch first, then the notebook dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Choose a notebook and select **Restart Kernel and Run All Cells**. Each demo generates small synthetic sessions locally. Use real recordings to assess musical quality.

| Notebook | Workflow |
|---|---|
| [Combined pipeline](stem_extractor_pipeline.ipynb) | Train both models, compare results on held-out sessions, and export WAV and MIDI. |
| [WAV separation](wav_separation.ipynb) | Train on mixes and isolated audio, export three WAV stems, and save `separator.pt`. |
| [MIDI transcription](midi_transcription.ipynb) | Train on isolated audio with verified MIDI. Set `INPUT_STEMS` to transcribe your own isolated audio. For full mixes, set `SEPARATOR_CHECKPOINT` to the WAV run's `separator.pt` and set `INPUT_MIX`. |

The notebooks save generated data, settings, checkpoints, loss history, evaluation metrics, CPU timings, and exports under `runs/`. MIDI export writes a combined multitrack file and one file per requested instrument.

## Train on your own sessions

Set `DEMO = False` and place your exported sessions under `data/sessions/`, or change `DATA_ROOT` in the settings cell. Use the configured sample rate, which defaults to 44.1 kHz for real sessions. Export stereo FLAC files with matching sample counts and a common start point. Pair MIDI and audio by stem ID.

```text
data/sessions/Track00001/
  mix.flac
  metadata.yaml
  stems/
    S01.flac
    S02.flac
    S03.flac
  MIDI/
    S01.mid
    S02.mid
```

Here is a metadata example. The instrument names are the training labels.

```yaml
composition_id: song-001
genre: soul
split: train
sample_rate: 44100
stems:
  S01:
    label: drum_kit
    midi_status: verified
    midi_source: performance
  S02:
    label: keys
    midi_status: verified
    midi_source: performance
  S03:
    label: bass
    midi_status: missing
    midi_source: none
```

- Use `train`, `validation`, and `test` splits. Keep every take and render of a composition in the same split.
- Use `drum_kit`, `keys`, and `bass` for the target stems. For mixes with other sounds, include a `remainder` stem to account for them during mix validation. Earlier `percussion`, `lead_guitar`, and `rhythm_guitar` labels are read as background. Give any isolated bass in an older session the explicit `bass` label.
- Use `verified` for aligned reference MIDI, `draft` for unchecked annotations, and `missing` when audio is the only reference. The separator can use all stems. For transcription, an unverified stem masks supervision for its instrument in that session. An instrument absent from a session supplies silence targets.
- Set `CHECK_WAVEFORMS = True` to check newly exported mixes for clipping and agreement with the sum of the stems. An optional `all_src.mid` can hold the combined MIDI for DAW use.

The WAV notebook uses `mix.flac` and the reference audio stems. The MIDI notebook needs aligned mixes only when you supply a separator checkpoint. Use the same audio sample rate and composition split for both workflows when evaluating them together.

In the WAV or combined notebook, set `INFERENCE_AUDIO` to a WAV or FLAC path to process another clip. The combined notebook also accepts `("wav",)`, `("midi",)`, or `("wav", "midi")` in `EXPORT_FORMATS`. The notebooks measure the PyTorch prototype on CPU. ONNX Runtime and the Rust engine are subsequent milestones.
