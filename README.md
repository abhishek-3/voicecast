# voicecast

Give it one voice and a script. It speaks every line in that voice, in the mood you ask for.

It is a dialogue layer for animated characters and explainer videos, built on the open-source speech engine
[Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI, MIT). Chatterbox clones a voice from a short clip; voicecast adds what
character dialogue needs on top of that.

## What voicecast adds

| Problem with plain voice cloning | What voicecast does |
|---|---|
| Every line copies the mood of the one reference clip | **Mood by reference**: you give one short clip per mood; each line is cloned from the clip in its mood |
| "Wait, wait, wait" is spoken as three separate words with a stop after each | **Filler joining**: repeated fillers are rewritten so they run together |
| Long silences after commas | **Pause limits** per mood (short for excited, longer for sleepy) |
| Takes vary; some drift in pitch | **Take picking** (`--takes N`): keeps the take whose pitch is closest to your reference clip |
| Lines come out at different volumes | Loudness matched to the reference clip |

## Install

Python 3.11, about 3 GB of model download on first run. Works on CPU (about 1-2 minutes per line); a CUDA GPU is used if present.

```
pip install -r requirements.txt
python voicecast.py --selftest
```

## Add a voice

```
voices/
  luna/
    neutral.wav     required
    excited.wav     optional, one file per mood you want
    sleepy.wav
```

Each clip: 6-10 seconds of clean speech in that mood, same speaker. A mood with no clip falls back to `neutral.wav`
(the voice still matches, but the delivery will be neutral). Known moods with tuned settings: neutral, happy, excited, surprised, annoyed,
angry, sad, sleepy, thinking, shy, curious. Any other mood name works if you add a clip for it.

## Write a script

```
# name (mood): text
luna (excited): Wait, wait, wait. Did you see that shooting star?
pip (sleepy): Mmm, I was dreaming about pancakes.
```

```
python voicecast.py example_script.txt --voices voices --out out --takes 3
python voicecast.py --voice luna --mood excited --text "No, no, no. Look at the moon!" --out line.wav
```

Output: `out/001_luna_excited.wav`, `out/002_pip_sleepy.wav`, ...

## Limits (version 0.1)

- English only so far.
- Only the excited mood was tuned by ear; the other mood settings are first guesses.
- Excitement is weaker than in a real excited recording. Raising Chatterbox's emotion setting above 0.8 raised the pitch, not the feeling.
- Take picking compares pitch only. It does not check that the words are right: listen before you publish.
- Laughs, sighs and other sounds are not generated.
- Chatterbox adds an inaudible watermark to its output.

## Use it responsibly

Only clone a voice you own or have clear permission to use. Do not use it to imitate real people without their consent.

## Licence

MIT. Chatterbox is a separate project under its own MIT licence and is installed as a dependency, not copied here.

## Third-party software and models

- voicecast contains no code or model files from other projects. It installs [chatterbox-tts](https://pypi.org/project/chatterbox-tts/)
  (MIT, Copyright (c) 2025 Resemble AI) as a dependency.
- On first run Chatterbox downloads its model weights from Hugging Face (`ResembleAI/chatterbox`). Those files are Resemble AI's and are
  covered by their licence, not this one. Check their current terms before commercial use.
- No voice clips are included. You supply your own.

## Disclaimer

Provided as is, with no warranty. You are responsible for the voices you clone, the audio you publish, and for following the law and the
rules of the platforms you publish on.
