# Test recordings

## classroom_en.wav

13.2 s of English speech, 16 kHz mono 16-bit: 0.6 s of faint room noise, then three sentences with 0.7 s pauses
between them.

| Spoken (s) | Text |
|---|---|
| 0.60 - 3.12 | Good morning everyone, and welcome back. |
| 3.82 - 7.86 | Today we will look at how plants turn sunlight into energy. |
| 8.56 - 12.46 | Please open your notebook and write down the three main steps. |

The voice is synthetic. The clip was generated with the VITS LJSpeech text-to-speech model that the sherpa-onnx
project distributes (`vits-ljs`, Apache-2.0; trained on the public-domain LJ Speech dataset), resampled to 16 kHz,
with Gaussian noise at -62 dBFS added so that the pauses are not digital silence. The sentences were written for
this test. No recording of a real person or a real class is in this repository.

It is a clean, close, single voice: useful for checking that the pipeline works end to end and for comparing two
versions of the code, not for judging accuracy on a lecture hall recording.

Used by `tests/test_recording.py` (voice detection and the bench, with a scripted recognizer) and by the
`real-model` job in `.github/workflows/ci.yml` (the same clip through a real Whisper model).
