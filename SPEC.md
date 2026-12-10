# Stem Extractor specification

## Goal

Train our own models to extract **drum kit, keys, and bass** from a mixed recording as synchronized WAV stems, editable MIDI tracks, or both.

The first release target is local, offline file processing on Windows. A finished mix can obscure notes or combine sounds through shared processing. Success means reusable audio with low bleed and MIDI that preserves the audible performance closely enough to edit in a DAW.

## Training data

Start with ten original or permissioned multitrack arrangements, two per genre. Expand toward 20 arrangements in each of five genres, for up to 100 mixes and 300 labeled target stems. At 90 seconds each, the mixes and three stereo stems per session use about 6.4 GB before FLAC compression at 44.1 kHz and 16 bits. Optional background audio and the original DAW projects require additional storage.

- Export each stem at the same sample rate and from the same start time. Preserve mix levels and sum the exports with enough headroom. Use an optional `remainder` reference to account for backing sounds and shared effects during mix validation.
- Record MIDI from the same performance where possible. Time-align and verify manual transcriptions for live parts. A stem with draft or missing MIDI can train the separator using its audio. Only verified MIDI supplies positive transcription labels. An absent instrument supplies known silence.
- Label the full drum kit together, retain chord voicings in the keys MIDI, and use a dedicated bass label for bass guitar and synth bass.
- Follow the Slakh folder layout with stereo FLAC, per-stem MIDI, and a project-specific YAML schema. Record the composition, genre, split, instrument label, and MIDI provenance. Assign whole compositions and alternate takes to a single split before taking excerpts or rendering variants. [Slakh file layout](https://github.com/ethman/slakh-utils#at-a-glance)

## Modeling

1. **Ingest.** Read lossless audio with SoundFile, MIDI with Mido, and metadata with PyYAML. Validate the split, channel count, sample rate, duration, and MIDI coverage. Sample time-aligned chunks on demand.
2. **Separate.** Train a compact spectrogram U-Net from random initialization in PyTorch. A shared encoder predicts three complex masks, with room for background in the mix residual. Inverse STFT reconstructs stereo waveforms. Train with per-stem waveform and multi-resolution spectral losses, plus a reconstruction loss on the sum of the three target parts.
3. **Transcribe.** Train a small temporal convolutional network from random initialization using verified MIDI paired with both clean stems and the frozen separator's estimates. Condition it on the requested instrument. Predict drum hit classes and timing, plus note pitches, onsets, activity, and releases for keys and bass. Retain overlapping notes and the original timing.
4. **Export.** Stitch overlapping separator chunks and write one WAV per target part through SoundFile. For MIDI, transcribe the estimated stems and write a combined file plus one file per target part with Mido. The prototype uses a fixed MIDI tempo map to preserve seconds-based timing.

## Evaluation

Use held-out compositions and report the results by instrument.

| Measure | Method |
|---|---|
| WAV separation | SI-SDR improvement over the input mix for active reference stems. Audition for bleed, damaged transients, and artifacts. [SI-SDR](https://arxiv.org/abs/1811.02508) |
| Drum kit MIDI | Per-hit-class precision, recall, and F1 with a ±50 ms onset tolerance. |
| Keys and bass MIDI | Note F1 for pitch and onset, and note F1 with the offset criterion added. Evaluate on clean and estimated stems to measure the effect of separation. [mir_eval transcription metrics](https://mir-eval.readthedocs.io/latest/api/transcription.html) |
| CPU performance | End-to-end seconds per minute of input and peak process RAM, measured independently for WAV and MIDI export. |

Use the Dell Latitude 9420 with the i7-1185G7 and 32 GB of RAM as the initial reference machine. Aim to export a 60-second stereo clip in at most 60 seconds and use under 1 GB peak process RAM in a fresh inference process. These are targets for a trained engine. The notebook reports sampled memory for its live kernel.

## Milestones

1. Run the notebook on its generated demo, then repeat the drum MIDI and drum separation checks on the ten-session pilot.
2. Add keys and bass to the pilot evaluation, then measure all three parts on new performances before collecting more material.
3. Export the trained networks to ONNX, verify parity with PyTorch, and profile ONNX Runtime on the reference laptop. Use Rust for the desktop audio engine once the CPU model meets the quality and speed targets.
