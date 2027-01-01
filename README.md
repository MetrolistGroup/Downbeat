# Downbeat

Downbeat trains the models that [Metrolist](https://github.com/MetrolistGroup/Metrolist) uses to line up beats and bars and avoid overlapping vocals in playlist transitions.

## Models

The [v2 release](https://github.com/MetrolistGroup/Downbeat/releases/tag/v2) includes four files. Verify downloaded files against [SHA256SUMS](v2/SHA256SUMS).

| File | Bytes | Use |
| --- | ---: | --- |
| `beats.mbm` | 1,403,140 | Full scans, short songs and inconclusive first passes |
| `edges.mbm` | 1,403,140 | First and last 30 seconds of songs longer than a minute |
| `vocals.mbm` | 129,360 | Vocal activity every 100 ms on the same spectrograms |
| `baseline.mbm` | 1,403,140 | Original beat detector used to initialize both beat trainers |

[Training instructions](v2/README.md) cover the inputs, splits and export commands for all three production models. [Metrolist's model guide](https://github.com/MetrolistGroup/Metrolist/blob/main/docs/mix-model.md) describes the Kotlin inference code.

## Original detector

The model learns from human annotations and from the answers of the Beat This! `final0` model on the same songs. The songs come as spectrograms from the [Beat This! dataset](https://zenodo.org/records/13922116), so no audio is involved. GTZAN is only used for the final score. Metrolist's [notices](https://github.com/MetrolistGroup/Metrolist/blob/main/shared/src/commonMain/composeResources/files/licenses/beatweave/NOTICE.md) list the sources and licenses.

### Train from scratch

You need an NVIDIA GPU, about 120 GB of free disk space for the downloads and a Python environment.

```sh
pip install -r requirements.txt
python3 prepare.py ~/mix-data
python3 train.py ~/mix-data model.pt
python3 export.py model.pt baseline.mbm
```

`prepare.py` downloads the dataset and stores the teacher's answers, `train.py` trains the model and scores it, and `export.py` writes the file the app reads.

To use a new model in the app, follow [Replacing the model](https://github.com/MetrolistGroup/Metrolist/blob/main/docs/mix-model.md#replacing-the-model).

## License

[GPL-3.0](LICENSE)
