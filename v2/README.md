# Training Downbeat v2

Run the commands from the repository root in a fresh checkout. The training runs used Python 3.13 and CUDA PyTorch 2.14.1 on an NVIDIA L4 for beats and an RTX 3060 for vocals. Use a matching CUDA build of PyTorch and install the remaining dependencies with `pip install -r requirements.txt`. GPU kernels and quantization can differ across devices.

## Beat inputs

Both trainers start with the original [Metrolist detector](https://github.com/MetrolistGroup/Downbeat/releases/download/v2/baseline.mbm). The preparation script downloads public log-mel spectrograms and annotations from Zenodo, verifies archive digests and packs the selected variants into memory maps. Reserve space for the source archives, one uncompressed collection and the converted files.

```sh
curl -fLO https://github.com/MetrolistGroup/Downbeat/releases/download/v2/baseline.mbm
grep ' baseline.mbm$' v2/SHA256SUMS | sha256sum -c -
python -m v2.obtain
sha256sum -c v2/data.sha256
```

## Song openings and endings

The trainer uses 2,312 tracks and evaluates on 409 held-out tracks. It learns beat and downbeat labels, predicts the beat within a bar and matches the original detector on overlapping excerpts. The auxiliary output stays out of the export. We selected step 5,000 from the validation results.

```sh
python -m v2.retrain ballroom jaah hainsworth guitarset groove_midi filosax rwc harmonix --size 32 --lr .00004 --phase .05 --anchor .28 --steps 6000 --every 1000 --cross --run edge
cp edge/5000.mbm edges.mbm
```

## Full songs

The split script searches for repeated spectrogram excerpts. It excludes suspected overlaps between collections or partitions and keeps one copy of repeats within a partition. This screen can miss related recordings. GTZAN stays out of training. The original run packed 6,618 excerpts from 3,366 tracks.

```sh
python -m v2.split
python -m v2.windows
sha256sum -c v2/payload.sha256
curl -fsSL -o single_final0.ckpt https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/single_final0.ckpt
python -m v2.teacher 0 1 2
python -m v2.trainer
cp qat-4200.mbm beats.mbm
```

The teacher script checks the checkpoint digest. The trainer combines teacher predictions with human labels, simulates the rounding in the exported weights and ranks downbeats against other beats in each bar.

## Vocals

Use FFmpeg and your own authorized audio. Place a tar archive of WebM files at `private/cache.tar` and the [Open-Unmix HQ 1.0.1](https://zenodo.org/records/3370489) checkpoint `vocals-b62c91ce.pth` in the repository root. The script accepts files up to 40 MB with at least 65 seconds and less than 10 minutes of decoded stereo audio.

```sh
python -m vocals.teacher
python -m vocals.train 6600 vocals
```

The teacher estimates vocal activity from the average vocal mask between about 200 Hz and 4 kHz. Sustained instruments can also score highly. A seeded split reserves 24 tracks each for validation and evaluation. The original run trained on the remaining 284 tracks and selected step 1,200 by validation error. The trainer writes the best checkpoint and `vocals.mbm`. The private training library and its derived features are excluded, so another library will produce different weights.

## Sources

Jan Schlüter and Francesco Foscarin published the [Beat This! spectrograms](https://zenodo.org/records/13922116) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scripts round the values to bytes, crop them to 30 seconds and vary timing, gain and frequency balance.

Francesco Foscarin, Jan Schlüter and Gerhard Widmer published [Beat This!](https://github.com/CPJKU/beat_this/tree/b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c) and the [beat annotations](https://github.com/CPJKU/beat_this_annotations/tree/v1.0). See the [MIT notice](../beat-this-MIT.txt). The evaluation follows the window and peak rules in [BeatWeave 0.10.0](https://github.com/adrielGGmotion/BeatWeave/tree/v0.10.0). Fabian-Robert Stöter and Antoine Liutkus published the MIT-licensed Open-Unmix HQ weights. The release excludes third-party checkpoints.
