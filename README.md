# Mix model

These scripts train the beat model behind Mix, the feature in [Metrolist](https://github.com/MetrolistGroup/Metrolist) that blends the songs of a playlist into each other. The model finds the beats and bars of a song. It has 1.4 million parameters.

The trained model ships in the app as `beats.bin`. [Metrolist's documentation](https://github.com/MetrolistGroup/Metrolist/blob/main/docs/mix-model.md) describes the layers, the accuracy and the file format.

## Training data

The model learns from human annotations and from the answers of the Beat This! `final0` model on the same songs. The songs come as spectrograms from the [Beat This! dataset](https://zenodo.org/records/13922116), so no audio is involved. GTZAN is only used for the final score. Metrolist's [notices](https://github.com/MetrolistGroup/Metrolist/blob/main/shared/src/commonMain/composeResources/files/licenses/beatweave/NOTICE.md) list the sources and licenses.

## Train it

You need an NVIDIA GPU, about 120 GB of free disk space for the downloads and a Python environment.

```sh
pip install -r requirements.txt
python3 prepare.py ~/mix-data
python3 train.py ~/mix-data model.pt
python3 export.py model.pt beats.bin
```

`prepare.py` downloads the dataset and stores the teacher's answers, `train.py` trains the model and scores it, and `export.py` writes the file the app reads.

To use a new model in the app, follow [Replacing the model](https://github.com/MetrolistGroup/Metrolist/blob/main/docs/mix-model.md#replacing-the-model).

## License

[GPL-3.0](LICENSE)
